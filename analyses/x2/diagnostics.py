"""
X2: routing diagnostics of one Stage 1 MoE checkpoint, on a fixed subset of the held-out
LM-loss set, so they can be rank-correlated with held-out loss across the Stage 1 arms.

    PYTHONPATH=<worktree of the run's commit> python diagnostics.py \
        --checkpoint <run>/step-19073 --previous <run>/step-18050 --data heldout.npz \
        --out out/<name>.json [--rows 512 --coupling-rows 64 --oracle-rows 32 --oracle-alts 4]

Model, packing and forward as analyses/heldout/eval_heldout.py (load_checkpoint_model in eval
mode, so every router runs its own inference path, C1 its causal predictor; TokenPacker(4096);
src.trainer.forward_batch; bf16 autocast). Tokens: the first --rows packed rows of the held-out
set (its documents are in the recipe's permutation order, so the front is an iid sample of the
training mix). Every checkpoint sees exactly the same tokens. "Real" slots are expert_index >= 0
(empty slots and A2's null experts are -1). All diagnostics cover all 12 MoE layers, averaged
over layers with equal weight.

Diagnostics (on the first --rows rows unless stated):

max_vio         per layer, (max_e load_e - mean load) / mean load over the subset, load_e =
                real slots routed to expert e. Mean over layers.
ept_mean/cv     real experts per token and layer: mean, and coefficient of variation over all
                (token, layer) pairs (per-token compute allocation).
mi_source       per layer, mutual information (nats) between the routed expert and the token's
                data source (12 sources), each real slot one sample with weight 1/k_t so every
                token counts once. Mean over layers. mi_source_norm divides by H(source).
mi_token        the same against the token id (the 4096 most frequent ids in the subset, the
                rest pooled in one bucket). Hash routing (F1) is a function of the token id,
                so it is maximal there by construction.
flip_rate       routed set of the final checkpoint A vs the previous saved one B, same tokens:
                1 - |A & B| / max(|A|, |B|) per (token, layer), pairs where both are empty
                skipped. Both models are run end to end, so it includes drift of the hidden
                states as well as of the router.
coupling_*      (first --coupling-rows rows) every expert's output u_e(x) = ||expert_e(x)||_2
                on every token (unweighted, shared expert excluded). relative norm
                r_e(x) = u_e(x) / mean_tokens u_e (removes per-expert scale). With k_t the
                token's real expert count, overlap = |chosen & top-k_t by r| / k_t, and
                coupling = (overlap - k_t/E) / (1 - k_t/E): 0 = chance, 1 = the router picks
                exactly the experts that respond most strongly. coupling_raw uses u instead of
                r. score_spearman: per-token Spearman between the router's scores (Routing.
                scores, else logits) and r over the E experts, where a router exposes them.
oracle_*        (first --oracle-rows rows) one layer at a time, --oracle-alts alternative
                routes: every token's lowest-weight real expert is swapped for a uniformly
                random unchosen expert, same weight, every other layer untouched. Per-token
                next-token loss under the router (l0) and each alternative (l_m).
                oracle_gap = mean(l0 - min(l0, l_1..l_M)), the loss a per-token oracle over
                these few routes would save; oracle_win = fraction of tokens where some
                alternative beats the router; swap_cost = mean(l_m - l0), what a random
                misroute costs. Means over layers. A cheap version of X3's measurement.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy
import torch

from src.eval_checkpoint import load_checkpoint_model
from src.loss import IGNORE_INDEX
from src.moe import Routing, moe_blocks, routing_hook
from src.recipe_loader import TokenPacker
from src.trainer import forward_batch

SEQ_LEN = 4096
TOKEN_BUCKETS = 4096


def default_attn(device: torch.device) -> str:
    from src.attention import VARLEN_ATTENTION

    major, _ = torch.cuda.get_device_capability(device)
    return "flash_attention_3" if major == 9 else VARLEN_ATTENTION


def load(path: str, device: torch.device, routing: str | None):
    model = load_checkpoint_model(Path(path), device)
    attn = default_attn(device)
    model.set_attn_implementation(attn)
    if routing:
        from src.moe import set_eval_routing

        set_eval_routing(model, routing)
    from src.attention import uses_varlen_attention

    assert uses_varlen_attention(model.config), attn
    return model, attn


def bitmask(expert_index: torch.Tensor) -> torch.Tensor:
    """[N, S] expert ids (-1 empty) -> [N] int64 bitmask of the real experts (E <= 63)"""
    valid = expert_index >= 0
    bits = torch.where(valid, torch.ones_like(expert_index) << expert_index.clamp(min=0), 0)
    # distinct experts per token, so a sum is an or
    return bits.sum(-1)


POP8 = None


def popcount(x: torch.Tensor) -> torch.Tensor:
    global POP8
    if POP8 is None or POP8.device != x.device:
        POP8 = torch.tensor([bin(i).count("1") for i in range(256)], device=x.device)
    b = x.contiguous().view(torch.uint8).reshape(*x.shape, 8).long()
    return POP8[b].sum(-1)


def token_loss(model, hidden: torch.Tensor, labels: torch.Tensor, rows: int) -> torch.Tensor:
    """per-position next-token loss, NaN where there is no target: [rows * SEQ_LEN]"""
    weight_c = model.get_output_embeddings().weight.to(torch.bfloat16)
    hidden = hidden.reshape(-1, hidden.size(-1)).to(torch.bfloat16)
    shifted = torch.nn.functional.pad(
        labels.reshape(rows, SEQ_LEN)[:, 1:], (0, 1), value=IGNORE_INDEX
    ).reshape(-1)
    out = torch.full((shifted.numel(),), float("nan"), device=hidden.device)
    for a in range(0, shifted.numel(), 8192):
        logits = (hidden[a : a + 8192] @ weight_c.T).float()
        lab = shifted[a : a + 8192]
        valid = lab != IGNORE_INDEX
        lse = torch.logsumexp(logits, dim=-1)
        tl = logits.gather(1, torch.where(valid, lab, 0)[:, None]).squeeze(1)
        out[a : a + 8192] = torch.where(valid, lse - tl, float("nan"))
        del logits
    return out


def mutual_information(joint: numpy.ndarray) -> tuple[float, float]:
    """joint [E, C] weights -> (I(E; C), H(C)) in nats"""
    p = joint / joint.sum()
    pe = p.sum(1, keepdims=True)
    pc = p.sum(0, keepdims=True)
    nz = p > 0
    mi = float((p[nz] * numpy.log(p[nz] / (pe @ pc)[nz])).sum())
    pcn = pc[pc > 0]
    return mi, float(-(pcn * numpy.log(pcn)).sum())


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--previous", default="")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--routing", default=None)
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--batch-rows", type=int, default=16)
    p.add_argument("--coupling-rows", type=int, default=64)
    p.add_argument("--oracle-rows", type=int, default=32)
    p.add_argument("--oracle-alts", type=int, default=4)
    args = p.parse_args()
    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    z = numpy.load(args.data)
    tokens, lengths, sources = z["tokens"], z["lengths"], z["sources"]
    n_src = len(z["source_names"])
    total_rows = args.rows
    T = total_rows * SEQ_LEN
    doc_of_token = numpy.repeat(numpy.arange(lengths.size), lengths)[:T]
    src_of_token = torch.from_numpy(sources[doc_of_token].astype(numpy.int64)).to(device)
    ids = tokens[:T].astype(numpy.int64)
    vals, cnt = numpy.unique(ids, return_counts=True)
    top = vals[numpy.argsort(-cnt)[:TOKEN_BUCKETS]]
    bucket_np = numpy.full(int(ids.max()) + 1, TOKEN_BUCKETS, dtype=numpy.int64)
    bucket_np[top] = numpy.arange(top.size)
    bucket_of_token = torch.from_numpy(bucket_np[ids]).to(device)

    def batches(rows_total: int):
        packer = TokenPacker(SEQ_LEN)
        packer.add(tokens, lengths)
        row = 0
        while row < rows_total:
            rows = min(args.batch_rows, rows_total - row)
            yield row, rows, packer.take(rows)
            row += rows

    # ---------------- final checkpoint: routing statistics over --rows rows
    model, attn = load(args.checkpoint, device, args.routing)
    blocks = moe_blocks(model)
    L = len(blocks)
    E = blocks[0].num_experts
    layer_pos = {b.layer_idx: i for i, b in enumerate(blocks)}
    load_counts = torch.zeros(L, E, dtype=torch.float64, device=device)
    joint_src = torch.zeros(L, E, n_src, dtype=torch.float64, device=device)
    joint_tok = torch.zeros(L, E * (TOKEN_BUCKETS + 1), dtype=torch.float64, device=device)
    ept_sum = torch.zeros((), dtype=torch.float64, device=device)
    ept_sq = torch.zeros((), dtype=torch.float64, device=device)
    masks = torch.zeros(T, L, dtype=torch.int64, device=device)
    loss_sum, loss_n = 0.0, 0
    state = {}

    def stats_hook(block, routing: Routing) -> Routing:
        li = layer_pos[block.layer_idx]
        s, n = state["start"], state["n"]
        idx = routing.expert_index
        assert idx.shape[0] == n, (idx.shape, n)
        valid = idx >= 0
        k = valid.sum(-1)
        ex = idx.clamp(min=0)
        load_counts[li].index_add_(0, ex[valid], torch.ones_like(ex[valid], dtype=torch.float64))
        w = torch.where(k > 0, 1.0 / k.clamp(min=1).double(), 0.0)[:, None].expand_as(idx)[valid]
        srcs = src_of_token[s : s + n][:, None].expand_as(idx)[valid]
        joint_src[li].view(-1).index_add_(0, ex[valid] * n_src + srcs, w)
        bk = bucket_of_token[s : s + n][:, None].expand_as(idx)[valid]
        joint_tok[li].index_add_(0, ex[valid] * (TOKEN_BUCKETS + 1) + bk, w)
        nonlocal_sums = state
        nonlocal_sums["ept_sum"] += k.double().sum()
        nonlocal_sums["ept_sq"] += k.double().square().sum()
        masks[s : s + n, li] = bitmask(idx)
        return routing

    state["ept_sum"], state["ept_sq"] = ept_sum, ept_sq
    with routing_hook(model, stats_hook):
        for row, rows, batch in batches(total_rows):
            state["start"], state["n"] = row * SEQ_LEN, rows * SEQ_LEN
            hidden, labels = forward_batch(model, batch, device, True, attn == "varlen")
            tl = token_loss(model, hidden, labels, rows)
            ok = ~torch.isnan(tl)
            loss_sum += float(tl[ok].double().sum())
            loss_n += int(ok.sum())
    ept_sum, ept_sq = state["ept_sum"], state["ept_sq"]
    n_pairs = T * L
    ept_mean = float(ept_sum) / n_pairs
    ept_std = math.sqrt(max(float(ept_sq) / n_pairs - ept_mean**2, 0.0))
    lc = load_counts.cpu().numpy()
    max_vio_layers = [float((l.max() - l.mean()) / l.mean()) for l in lc]
    mi_src, mi_src_norm, mi_tok = [], [], []
    for li in range(L):
        mi, h = mutual_information(joint_src[li].cpu().numpy())
        mi_src.append(mi)
        mi_src_norm.append(mi / h)
        mt, _ = mutual_information(joint_tok[li].view(E, TOKEN_BUCKETS + 1).cpu().numpy())
        mi_tok.append(mt)

    # ---------------- coupling over --coupling-rows rows
    stash = {}
    handles = [
        b.register_forward_pre_hook(lambda mod, a, kw=None, li=layer_pos[b.layer_idx]: stash.__setitem__(li, a[0]))
        for b in blocks
    ]
    acc = {k: torch.zeros((), dtype=torch.float64, device=device) for k in ("cov", "covraw", "ntok", "sp", "nsp")}
    had_scores = {"any": False}

    def coupling_hook(block, routing: Routing) -> Routing:
        li = layer_pos[block.layer_idx]
        x = stash[li].reshape(-1, stash[li].shape[-1])
        u = torch.stack([block.experts[e](x).float().norm(dim=-1) for e in range(E)], dim=-1)  # [N, E]
        r = u / u.mean(0, keepdim=True)
        idx = routing.expert_index
        valid = idx >= 0
        k = valid.sum(-1)
        chosen = torch.zeros_like(u, dtype=torch.bool)
        chosen.scatter_(1, idx.clamp(min=0), valid)
        has = k > 0
        for key, util in (("cov", r), ("covraw", u)):
            rank = util.argsort(dim=-1, descending=True).argsort(dim=-1)
            intop = rank < k[:, None]
            overlap = (chosen & intop).sum(-1).double() / k.clamp(min=1)
            chance = k.double() / E
            c = (overlap - chance) / (1 - chance).clamp(min=1e-9)
            acc[key] += c[has].sum()
        acc["ntok"] += has.sum()
        score = routing.scores if routing.scores is not None else routing.logits
        if score is not None and score.dim() == 2 and score.shape[1] > E:
            score = score[:, :E]  # A2: drop the null experts' columns
        if score is not None and score.shape == u.shape:
            had_scores["any"] = True
            rs = score.float().argsort(-1).argsort(-1).float()
            ru = r.argsort(-1).argsort(-1).float()
            rs = rs - rs.mean(-1, keepdim=True)
            ru = ru - ru.mean(-1, keepdim=True)
            rho = (rs * ru).sum(-1) / (rs.norm(dim=-1) * ru.norm(dim=-1)).clamp(min=1e-9)
            acc["sp"] += rho.double().sum()
            acc["nsp"] += rho.numel()
        return routing

    with routing_hook(model, coupling_hook):
        for row, rows, batch in batches(args.coupling_rows):
            forward_batch(model, batch, device, True, attn == "varlen")
    for h in handles:
        h.remove()
    coupling = float(acc["cov"] / acc["ntok"])
    coupling_raw = float(acc["covraw"] / acc["ntok"])
    score_spearman = float(acc["sp"] / acc["nsp"]) if had_scores["any"] else None

    # ---------------- oracle gap over --oracle-rows rows, one layer at a time
    gen = torch.Generator(device=device)
    o_gap, o_win, o_cost = [], [], []
    ob = list(batches(args.oracle_rows))
    base = []
    for row, rows, batch in ob:
        hidden, labels = forward_batch(model, batch, device, True, attn == "varlen")
        base.append(token_loss(model, hidden, labels, rows))
    base = torch.cat(base)
    okb = ~torch.isnan(base)
    for target in range(L):
        alts = []
        for m in range(args.oracle_alts):
            gen.manual_seed(1000 * target + m)

            def swap_hook(block, routing: Routing, target=target) -> Routing:
                if layer_pos[block.layer_idx] != target:
                    return routing
                idx = routing.expert_index.clone()
                w = routing.weight
                valid = idx >= 0
                has = valid.any(-1)
                wv = torch.where(valid, w.float(), torch.inf)
                slot = wv.argmin(-1)
                chosen = torch.zeros(idx.shape[0], E, dtype=torch.bool, device=idx.device)
                chosen.scatter_(1, idx.clamp(min=0), valid)
                noise = torch.rand(idx.shape[0], E, generator=gen, device=idx.device)
                noise = noise.masked_fill(chosen, -1.0)
                new = noise.argmax(-1)
                rows_ = torch.arange(idx.shape[0], device=idx.device)
                cur = idx[rows_, slot]
                idx[rows_, slot] = torch.where(has, new, cur)
                return Routing(idx, w)

            parts = []
            with routing_hook(model, swap_hook):
                for row, rows, batch in ob:
                    hidden, labels = forward_batch(model, batch, device, True, attn == "varlen")
                    parts.append(token_loss(model, hidden, labels, rows))
            alts.append(torch.cat(parts))
        A = torch.stack(alts)  # [M, T']
        best = torch.minimum(base, A.min(0).values)
        o_gap.append(float((base - best)[okb].double().mean()))
        o_win.append(float((A.min(0).values < base)[okb].double().mean()))
        o_cost.append(float((A - base[None])[:, okb].double().mean()))

    del model
    torch.cuda.empty_cache()

    # ---------------- previous checkpoint: route flip rate on the same --rows rows
    flip = None
    flip_layers = None
    if args.previous:
        prev, attn_p = load(args.previous, device, args.routing)
        pblocks = moe_blocks(prev)
        ppos = {b.layer_idx: i for i, b in enumerate(pblocks)}
        fsum = torch.zeros(L, dtype=torch.float64, device=device)
        fn = torch.zeros(L, dtype=torch.float64, device=device)

        def flip_hook(block, routing: Routing) -> Routing:
            li = ppos[block.layer_idx]
            s, n = state["start"], state["n"]
            b_ = bitmask(routing.expert_index)
            a_ = masks[s : s + n, li]
            inter = popcount(a_ & b_)
            denom = torch.maximum(popcount(a_), popcount(b_))
            ok = denom > 0
            fsum[li] += (1 - inter[ok].double() / denom[ok]).sum()
            fn[li] += ok.sum()
            return routing

        with routing_hook(prev, flip_hook):
            for row, rows, batch in batches(total_rows):
                state["start"], state["n"] = row * SEQ_LEN, rows * SEQ_LEN
                forward_batch(prev, batch, device, True, attn_p == "varlen")
        flip_layers = (fsum / fn).cpu().tolist()
        flip = float(numpy.mean(flip_layers))

    result = {
        "name": args.name,
        "checkpoint": args.checkpoint,
        "previous": args.previous,
        "routing": args.routing or "default",
        "gpu": torch.cuda.get_device_name(device),
        "rows": total_rows,
        "tokens": T,
        "num_layers": L,
        "num_experts": E,
        "subset_loss": loss_sum / loss_n,
        "max_vio": float(numpy.mean(max_vio_layers)),
        "max_vio_layers": max_vio_layers,
        "ept_mean": ept_mean,
        "ept_cv": ept_std / ept_mean if ept_mean > 0 else None,
        "mi_source": float(numpy.mean(mi_src)),
        "mi_source_norm": float(numpy.mean(mi_src_norm)),
        "mi_source_layers": mi_src,
        "mi_token": float(numpy.mean(mi_tok)),
        "mi_token_layers": mi_tok,
        "flip_rate": flip,
        "flip_rate_layers": flip_layers,
        "coupling": coupling,
        "coupling_raw": coupling_raw,
        "score_spearman": score_spearman,
        "coupling_tokens": args.coupling_rows * SEQ_LEN,
        "oracle_gap": float(numpy.mean(o_gap)),
        "oracle_win": float(numpy.mean(o_win)),
        "swap_cost": float(numpy.mean(o_cost)),
        "oracle_gap_layers": o_gap,
        "oracle_win_layers": o_win,
        "swap_cost_layers": o_cost,
        "oracle_tokens": args.oracle_rows * SEQ_LEN,
        "oracle_alts": args.oracle_alts,
        "seconds": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(out)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_layers")}), flush=True)


if __name__ == "__main__":
    main()
