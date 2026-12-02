"""
Checks of R3's KMeansRouter (src/moe.py, --router kmeans) that a training run's metrics
can't show. Run them on a compute node, on one GPU or, for the cross-rank check, on
several with torchrun, e.g. on GB200:

    sbatch --account=ACD115198 --partition=gb200_72gpu --gpus-per-node=GB200:2 \
        --cpus-per-task=32 --mem=128G --time=00:30:00 --output=logs/%x-%j.out \
        --job-name=check-kmeans --wrap \
        'UV_PROJECT_ENVIRONMENT=$PWD/.venv-aarch64 uv run --frozen torchrun \
            --standalone --nproc_per_node=2 -m src.check_kmeans'

    python -m src.check_kmeans [--checkpoint RUN_DIR/step-N]

1. The router has no parameters, routing gets no gradient, and the weights are the
   selected cosines clamped at 0 (+ 1e-6), renormalized.
2. Only training forwards gather statistics; the per-expert sums equal a brute-force
   sum of the routed unit vectors.
3. The centroid update is normalize(decay * c + (1 - decay) * mean) for experts with
   tokens, and leaves the others; a dead expert is reseeded next to the busiest.
4. Across ranks (torchrun): after an update from different data per rank, every rank
   holds the same centroids, equal to an update from the all-gathered data.
5. capture_routing / override_routing work with this router (replay reproduces loss).
6. With --checkpoint: the checkpoint's centroids are trained (not the init), the same
   in resume.pt and moe_model.safetensors, and load back into a fresh model.

Each check prints PASS or raises.
"""

import argparse
import json
import os
from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist
import torch.nn.functional as F  # noqa: N812

from .check_moe import check_capture_override, lm_loss, small_config
from .checkpoint import MOE_WEIGHTS_FILE, load_unique_state_dict
from .model import LlamaCausalLM, ScalingLlamaConfig
from .moe import KMeansRouter, moe_blocks


def kmeans_config(decay: float = 0.9) -> ScalingLlamaConfig:
    config = small_config()
    config.router = "kmeans"
    config.router_options = {"decay": decay, "dead_steps": 3}
    return config


def routers(model: LlamaCausalLM) -> list[KMeansRouter]:
    return [cast(KMeansRouter, block.router) for block in moe_blocks(model)]


def check_routing(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    router = routers(model)[0]
    assert not list(router.parameters()), "the router has parameters"
    print("PASS router has no parameters (buffers: centroids, idle_steps, reseeds)")

    hidden = torch.randn(256, router.hidden_size, device=input_ids.device)
    hidden.requires_grad_(True)
    model.eval()
    routing = router(hidden, None)
    assert not routing.weight.requires_grad, "routing weights carry a gradient"
    assert routing.scores is not None
    cosine = F.normalize(hidden.detach(), dim=-1) @ F.normalize(
        router.centroids, dim=-1
    ).T
    torch.testing.assert_close(routing.scores, cosine)
    expected_index = cosine.topk(router.num_experts_per_tok, dim=-1).indices
    assert bool((routing.expert_index == expected_index).all()), "not top-k by cosine"
    selected = cosine.gather(1, expected_index).clamp(min=0) + 1e-6
    torch.testing.assert_close(routing.weight, selected / selected.sum(-1, True))
    assert bool((routing.weight > 0).all())
    torch.testing.assert_close(
        routing.weight.sum(-1), torch.ones(256, device=hidden.device)
    )
    print(
        "PASS top-k by cosine, no gradient through routing, weights = "
        f"clamp(cos, 0) + 1e-6 renormalized (min weight {float(routing.weight.min()):.2e})"
    )


def check_statistics(model: LlamaCausalLM, input_ids: torch.Tensor) -> None:
    rs = routers(model)
    model.eval()
    with torch.no_grad():
        lm_loss(model, input_ids)
    assert all(float(r.step_sum.abs().sum()) == 0 for r in rs), "eval gathered sums"
    assert all(float(r.step_load.sum()) == 0 for r in rs), "eval counted load"
    print("PASS eval-mode forward gathers no centroid statistics")

    model.train()
    with capture_hidden(rs[0]) as seen:
        loss = lm_loss(model, input_ids)
    loss.backward()
    model.zero_grad(set_to_none=True)
    hidden, index = seen
    k = rs[0].num_experts_per_tok
    for r in rs:
        assert float(r.step_load.sum()) == input_ids.numel() * k
    unit = F.normalize(hidden.float(), dim=-1)
    brute = torch.zeros_like(rs[0].step_sum)
    for slot in range(k):
        brute.index_add_(0, index[:, slot], unit)
    torch.testing.assert_close(rs[0].step_sum, brute, rtol=1e-4, atol=1e-4)
    print(f"PASS training forward: load {input_ids.numel()} x k={k}, sums match")
    for r in rs:
        r.step_sum.zero_()
        r.step_load.zero_()


class capture_hidden:  # noqa: N801
    """Record a router's input and chosen experts for one forward"""

    def __init__(self, router: KMeansRouter) -> None:
        self.router = router
        self.seen: list[torch.Tensor] = []

    def __enter__(self) -> list[torch.Tensor]:
        def hook(module, args, output) -> None:  # noqa: ANN001
            self.seen[:] = [args[0].detach(), output.expert_index.detach()]

        self.handle = self.router.register_forward_hook(hook)
        return self.seen

    def __exit__(self, *exc: object) -> None:
        self.handle.remove()


def check_update(model: LlamaCausalLM) -> None:
    router = routers(model)[0]
    num_experts, d = router.centroids.shape
    device = router.centroids.device
    before = router.centroids.clone()
    sums = torch.randn(num_experts, d, device=device)
    load = torch.randint(1, 50, (num_experts,), device=device).float()
    load[3] = 0
    router.update_centroids(sums, load)
    mean = sums / load.clamp(min=1).unsqueeze(-1)
    expected = F.normalize(router.decay * before + (1 - router.decay) * mean, dim=-1)
    expected[3] = before[3]
    torch.testing.assert_close(router.centroids, expected)
    assert float(router.idle_steps[3]) == 1 and float(router.idle_steps.sum()) == 1
    print("PASS centroid EMA + renormalize; an expert without tokens keeps its centroid")

    # dead_steps = 3: two more idle steps reseed expert 3 next to the busiest
    for _ in range(router.dead_steps - 1):
        router.update_centroids(torch.zeros_like(sums), load)
    busiest = router.centroids[int(load.argmax())]
    cos = float(F.cosine_similarity(router.centroids[3], busiest, dim=0))
    assert cos > 0.99 and cos < 1.0, cos
    assert float(router.reseeds) == 1 and float(router.idle_steps[3]) == 0
    print(f"PASS dead expert reseeded next to the busiest (cos {cos:.4f})")


def check_distributed(device: torch.device) -> None:
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)
    model = LlamaCausalLM(kmeans_config()).to(device)
    model.set_attn_implementation("sdpa")
    model.train()
    generator = torch.Generator(device="cpu").manual_seed(100 + rank)
    input_ids = torch.randint(0, 1024, (2, 128), generator=generator).to(device)
    router = routers(model)[0]
    before = router.centroids.clone()
    with capture_hidden(router) as seen:
        lm_loss(model, input_ids)
    hidden, index = seen
    model.after_optimizer_step()

    # Everyone's centroids are the same...
    gathered = [torch.empty_like(router.centroids) for _ in range(world)]
    dist.all_gather(gathered, router.centroids)
    for other in gathered:
        torch.testing.assert_close(other, gathered[0], rtol=0, atol=0)
    # ...and equal to an update from all ranks' tokens
    hiddens = [torch.empty_like(hidden) for _ in range(world)]
    indices = [torch.empty_like(index) for _ in range(world)]
    dist.all_gather(hiddens, hidden.contiguous())
    dist.all_gather(indices, index.contiguous())
    unit = F.normalize(torch.cat(hiddens).float(), dim=-1)
    index = torch.cat(indices)
    sums = torch.zeros_like(before)
    load = torch.zeros(before.shape[0], device=device)
    for slot in range(index.shape[1]):
        sums.index_add_(0, index[:, slot], unit)
        load.index_add_(0, index[:, slot], torch.ones(len(unit), device=device))
    mean = sums / load.clamp(min=1).unsqueeze(-1)
    expected = F.normalize(router.decay * before + (1 - router.decay) * mean, dim=-1)
    expected = torch.where((load > 0).unsqueeze(-1), expected, before)
    torch.testing.assert_close(router.centroids, expected, rtol=1e-4, atol=1e-5)
    if rank == 0:
        print(f"PASS {world} ranks: identical centroids = update from all ranks' tokens")


def check_checkpoint(path: Path, device: torch.device) -> None:
    from safetensors.torch import load_file

    resume = torch.load(path / "resume.pt", map_location="cpu")["model"]
    weights = load_file(str(path / MOE_WEIGHTS_FILE))
    keys = sorted(key for key in resume if key.endswith("router.centroids"))
    assert keys, "no centroids in resume.pt"
    config = ScalingLlamaConfig.from_dict(
        json.loads((path / "config.json").read_text())
    )
    torch.manual_seed(0)
    fresh = LlamaCausalLM(config)
    init = dict(fresh.named_buffers())
    for key in keys:
        torch.testing.assert_close(weights[key], resume[key], rtol=0, atol=0)
        drift = float(F.cosine_similarity(resume[key], init[key], dim=-1).mean())
        assert drift < 0.9, f"{key} looks untrained (mean cos to a fresh init {drift})"
    print(f"PASS {len(keys)} centroid buffers in resume.pt match {MOE_WEIGHTS_FILE}")
    fresh = fresh.to(device)
    load_unique_state_dict(fresh, path / MOE_WEIGHTS_FILE, device)
    buffers = dict(fresh.named_buffers())
    for key in keys:
        torch.testing.assert_close(buffers[key].cpu(), resume[key], rtol=0, atol=0)
    print("PASS a model built from config.json loads the same centroids")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="an R3 run's step-N directory")
    arguments = parser.parse_args()

    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        check_distributed(device)
        if dist.get_rank() != 0:
            dist.destroy_process_group()
            return
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(0)
    model = LlamaCausalLM(kmeans_config()).to(device)
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("down_proj.weight", "o_proj.weight")):
                parameter.normal_(std=0.02)
    input_ids = torch.randint(0, 1024, (4, 128), device=device)

    check_routing(model, input_ids)
    check_statistics(model, input_ids)
    check_update(model)
    check_capture_override(model, input_ids)
    if arguments.checkpoint is not None:
        check_checkpoint(arguments.checkpoint, device)
    print("all checks passed")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
