"""
X3: oracle gap of one Stage 1 MoE checkpoint (does a better equal-k route exist?).

    PYTHONPATH=<worktree of the run's commit> python misroute.py \
        --checkpoint <step dir> --data heldout.npz --out out/<name>.npz

Tokens: --rows packed rows of 4096 (src.recipe_loader.TokenPacker, as eval_heldout.py packs the
held-out set), spread evenly over the set (row i * total // rows), and --targets token positions
sampled uniformly from their predictable positions with a fixed seed. Same data and seed, so
every checkpoint is scored on exactly the same target tokens.

Per target token t and MoE layer l, the candidates are
    0                   the router's own route (identity)
    1 .. m_rand         random equal-k routes: k_t distinct experts drawn uniformly from all E
    m_rand+1 .. end     one-expert swaps: one of the token's k_t experts replaced by a uniformly
                        drawn expert it did not pick
k_t is the number of non-empty slots the token's route has at layer l (top-k: always k; A1, A2,
C1, D2: the token's own count). Every candidate keeps the slot weights of the router's route and
changes only which experts the slots go to, so "a better route" means a better choice of experts
at the router's own mixing weights. Tokens with k_t = 0 get identity candidates only.

Loss of a candidate: the next-token loss of token t with layer l's route of token t swapped and
everything else left to the model: from layer l on, token t's hidden state is recomputed (its
later layers route with their own routers) while it attends to the unchanged keys and values of
the earlier tokens of its document, which a swap at t cannot change (causal). This is the exact
full-model loss of token t under that swap, computed as a single-token decode per candidate.
The identity candidate goes through the same decode, so gaps compare like with like; its
difference from the packed forward's loss is recorded as a numerical check.

Writes <out>.npz: loss [L, N, C] (fp32), k [L, N], and per target the packed forward's loss,
max prob, entropy and p(target); and <out>.json with the settings and checks.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy
import torch
import torch.nn.functional as F  # noqa: N812

from src.eval_checkpoint import load_checkpoint_model
from src.loss import IGNORE_INDEX
from src.moe import MoEFeedForward
from src.recipe_loader import TokenPacker
from src.trainer import forward_batch

SEQ_LEN = 4096


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [n, heads, hd], cos/sin [n, hd]"""
    cos, sin = cos[:, None], sin[:, None]
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def alternatives(index: torch.Tensor, m_rand: int, m_swap: int, num_experts: int, gen: torch.Generator) -> torch.Tensor:
    """[n, S] router route (-1 empty) -> [n, C, S] candidates, candidate 0 the route itself"""
    n, slots = index.shape
    dev = index.device
    valid = index >= 0
    rank = valid.long().cumsum(-1) - 1  # slot -> its position among the valid slots
    out = [index[:, None, :]]
    if m_rand:
        perm = torch.rand(n, m_rand, num_experts, device=dev, generator=gen).argsort(-1)
        picked = perm.gather(2, rank.clamp(min=0)[:, None, :].expand(n, m_rand, slots))
        out.append(torch.where(valid[:, None, :], picked, -1))
    if m_swap:
        k = valid.sum(-1)  # [n]
        # which valid slot to swap: uniform among the k_t valid slots
        which = (torch.rand(n, m_swap, device=dev, generator=gen) * k.clamp(min=1)[:, None]).long()
        slot_hit = (rank[:, None, :] == which[:, :, None]) & valid[:, None, :]  # [n, m, S]
        # empty slots write to a spare column E, so they never clear a picked expert
        used = torch.zeros(n, num_experts + 1, dtype=torch.bool, device=dev)
        used.scatter_(1, torch.where(valid, index, num_experts), True)
        used = used[:, :num_experts]
        r = torch.rand(n, m_swap, num_experts, device=dev, generator=gen).masked_fill(used[:, None, :], -1.0)
        new = r.argmax(-1)  # [n, m], an expert the token did not pick
        swapped = torch.where(slot_hit, new[:, :, None], index[:, None, :])
        out.append(swapped)
    return torch.cat(out, dim=1)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--targets", type=int, default=8192)
    p.add_argument("--m-rand", type=int, default=16)
    p.add_argument("--m-swap", type=int, default=16)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layers", default="", help="debug: comma list of layers")
    args = p.parse_args()
    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    model = load_checkpoint_model(Path(args.checkpoint), device)
    major, _ = torch.cuda.get_device_capability(device)
    from src.attention import VARLEN_ATTENTION

    attn = "flash_attention_3" if major == 9 else VARLEN_ATTENTION
    model.set_attn_implementation(attn)
    cfg = model.config
    layers = list(model.model.layers)
    num_layers = len(layers)
    blocks = [layer.mlp for layer in layers]
    assert all(isinstance(b, MoEFeedForward) for b in blocks)
    num_experts = cfg.num_experts
    hq, hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // hq
    groups = hq // hkv
    scale = hd**-0.5

    # ---- the rows: spread evenly over the held-out set
    z = numpy.load(args.data)
    packer = TokenPacker(SEQ_LEN)
    packer.add(z["tokens"], z["lengths"])
    total = packer.rows_available()
    want = {i * total // args.rows for i in range(args.rows)}
    kept = []
    for i in range(max(want) + 1):
        b = packer.take(1)
        if i in want:
            kept.append(b)
    batch = {k: torch.cat([b[k] for b in kept]) for k in kept[0]}
    input_ids = batch["input_ids"].reshape(-1).to(device)
    pos = batch["position_ids"].reshape(-1).to(device)
    T = input_ids.numel()

    # ---- the packed forward, capturing K/V, the post-attention residual and the routes
    cos_all, sin_all = model.model.rotary_emb(torch.empty((), device=device), pos[None])
    cos_all, sin_all = cos_all[0].float(), sin_all[0].float()
    kcache, vcache, mid, routes = {}, {}, {}, {}

    def layer_pre(layer):
        def hook(module, a, kw):
            h = (a[0] if a else kw["hidden_states"]).reshape(T, -1)
            xn = module.input_layernorm(h)
            k = module.self_attn.k_proj(xn).float().view(T, hkv, hd)
            v = module.self_attn.v_proj(xn).view(T, hkv, hd)
            kcache[layer] = rope(k, cos_all, sin_all).to(torch.bfloat16)
            vcache[layer] = v.to(torch.bfloat16)

        return hook

    def mid_pre(layer):
        def hook(module, a):
            mid[layer] = a[0].reshape(T, -1).float().clone()

        return hook

    handles = []
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(layer_pre(i), with_kwargs=True))
        handles.append(layer.post_attention_layernorm.register_forward_pre_hook(mid_pre(i)))

    def capture(block, routing):
        routes[block.layer_idx] = (routing.expert_index.clone(), routing.weight.float().clone())
        return routing

    for b in blocks:
        b.routing_hook = capture
    hidden, labels = forward_batch(model, batch, device, True, attn == "varlen")
    for b in blocks:
        b.routing_hook = None
    for h in handles:
        h.remove()
    hidden = hidden.reshape(T, -1)
    labels2 = labels.reshape(-1, SEQ_LEN)
    shifted = F.pad(labels2[:, 1:], (0, 1), value=IGNORE_INDEX).reshape(-1)
    weight_c = model.get_output_embeddings().weight.to(torch.bfloat16)

    # ---- the targets
    gen = torch.Generator(device=device).manual_seed(args.seed)
    cand = torch.nonzero(shifted != IGNORE_INDEX).squeeze(1)
    pick = torch.randperm(cand.numel(), device=device, generator=gen)[: args.targets]
    tgt = cand[pick].sort().values
    N = tgt.numel()
    y = shifted[tgt]
    logits = (hidden[tgt].to(torch.bfloat16) @ weight_c.T).float()
    logp = logits.log_softmax(-1)
    base_loss = -logp.gather(1, y[:, None]).squeeze(1)
    base_maxprob = logp.max(-1).values.exp()
    base_entropy = -(logp.exp() * logp).sum(-1)
    base_correct = logp.argmax(-1) == y
    del logits, logp

    C = 1 + args.m_rand + args.m_swap
    run_layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(num_layers))
    loss = torch.full((num_layers, N, C), float("nan"), device=device)
    kcount = torch.zeros(num_layers, N, dtype=torch.int64, device=device)
    final_norm = model.model.norm
    wm = model.width_multiplier

    def block_with(layer_idx, forced_index, forced_weight):
        def hook(block, routing):
            if block.layer_idx != layer_idx:
                return routing
            from dataclasses import replace

            return replace(routing, expert_index=forced_index, weight=forced_weight.to(routing.weight.dtype))

        return hook

    t_fwd = time.time()
    for layer_idx in run_layers:
        for s in range(0, N, args.chunk):
            g = tgt[s : s + args.chunk]
            n = g.numel()
            idx, w = routes[layer_idx]
            idx, w = idx[g], w[g]
            kcount[layer_idx, s : s + n] = (idx >= 0).sum(-1)
            alt = alternatives(idx, args.m_rand, args.m_swap, num_experts, gen)  # [n, C, S]
            ids = input_ids[g].repeat_interleave(C)
            gp = pos[g]
            cos = cos_all[g].repeat_interleave(C, 0)
            sin = sin_all[g].repeat_interleave(C, 0)
            W = int(gp.max().item())
            if W > 0:
                ctx = g[:, None] - W + torch.arange(W, device=device)[None, :]  # [n, W]
                ctx_ok = ctx >= (g - gp)[:, None]
                ctx = ctx.clamp(min=0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = mid[layer_idx][g].repeat_interleave(C, 0)
                x = layers[layer_idx].post_attention_layernorm(h)
                fi = alt.reshape(n * C, -1)
                fw = w.repeat_interleave(C, 0)
                for b in blocks:
                    b.routing_hook = block_with(layer_idx, fi, fw)
                try:
                    h = h + blocks[layer_idx](x[None], ids[None])[0].float()
                finally:
                    for b in blocks:
                        b.routing_hook = None
                for j in range(layer_idx + 1, num_layers):
                    L = layers[j]
                    xn = L.input_layernorm(h)
                    q = rope(L.self_attn.q_proj(xn).float().view(n * C, hq, hd), cos, sin)
                    k = rope(L.self_attn.k_proj(xn).float().view(n * C, hkv, hd), cos, sin)
                    v = L.self_attn.v_proj(xn).float().view(n * C, hkv, hd)
                    q5 = q.view(n, C, hkv, groups, hd)
                    own = (q5 * k.view(n, C, hkv, 1, hd)).sum(-1, keepdim=True) * scale  # [n,C,g,r,1]
                    if W > 0:
                        Kc = kcache[j][ctx].float()  # [n, W, hkv, hd]
                        Vc = vcache[j][ctx].float()
                        sc = torch.einsum("ncgrd,nwgd->ncgrw", q5, Kc) * scale
                        sc = sc.masked_fill(~ctx_ok[:, None, None, None, :], -torch.inf)
                        sc = torch.cat([sc, own], dim=-1)
                        pr = sc.softmax(-1)
                        o = torch.einsum("ncgrw,nwgd->ncgrd", pr[..., :-1], Vc)
                        o = o + pr[..., -1:] * v.view(n, C, hkv, 1, hd)
                    else:
                        o = v.view(n, C, hkv, 1, hd).expand(n, C, hkv, groups, hd)
                    o = o.reshape(n * C, hq * hd)
                    h = h + L.self_attn.o_proj(o).float()
                    h = h + L.mlp(L.post_attention_layernorm(h)[None], ids[None])[0].float()
                ro = final_norm(h) / wm
            lg = (ro.to(torch.bfloat16) @ weight_c.T).float()
            yy = y[s : s + n].repeat_interleave(C)
            ls = lg.logsumexp(-1) - lg.gather(1, yy[:, None]).squeeze(1)
            loss[layer_idx, s : s + n] = ls.view(n, C)
            del lg
        print(f"layer {layer_idx} done {time.time() - t0:.0f}s", flush=True)

    torch.cuda.synchronize()
    ident = loss[run_layers, :, 0]
    check = (ident - base_loss[None]).abs()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    numpy.savez(
        out.with_suffix(".npz"),
        loss=loss.cpu().numpy(),
        k=kcount.cpu().numpy(),
        target=tgt.cpu().numpy(),
        label=y.cpu().numpy(),
        base_loss=base_loss.cpu().numpy(),
        base_maxprob=base_maxprob.cpu().numpy(),
        base_entropy=base_entropy.cpu().numpy(),
        base_correct=base_correct.cpu().numpy(),
    )
    result = {
        "name": args.name,
        "checkpoint": args.checkpoint,
        "attention": attn,
        "gpu": torch.cuda.get_device_name(device),
        "rows": len(kept),
        "row_index": sorted(want),
        "targets": N,
        "m_rand": args.m_rand,
        "m_swap": args.m_swap,
        "seed": args.seed,
        "layers": run_layers,
        "base_loss_mean": float(base_loss.mean()),
        "identity_vs_packed_abs_diff_mean": float(check.mean()),
        "identity_vs_packed_abs_diff_max": float(check.max()),
        "identity_minus_packed_mean": float((ident - base_loss[None]).mean()),
        "seconds_forward": t_fwd - t0,
        "seconds_total": time.time() - t0,
    }
    out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
