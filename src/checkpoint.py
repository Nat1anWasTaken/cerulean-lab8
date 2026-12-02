import dataclasses
import json
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from .model import LlamaCausalLM
from .trainer import TrainerState

STEP_DIR_PATTERN = re.compile(r"step-(\d+)")

# A MoE checkpoint's weights, as LlamaCausalLM holds them (multipliers unfolded), for
# src/eval_checkpoint.py. Not model.safetensors, the name a stock HF loader looks for:
# it would read them as a Llama and silently drop the experts
MOE_WEIGHTS_FILE = "moe_model.safetensors"


def unique_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """
    model's state dict with each shared parameter once, under its first name (the tied
    embedding as model.embed_tokens.weight, without lm_head.weight), every tensor copied
    to its own CPU storage. safetensors stores only whole, unshared storages: under
    --shard-optimizer every parameter is a view into one flat buffer, which
    safetensors' save_model refuses. load_unique_state_dict reads it back
    """
    state = model.state_dict()
    # named_parameters gives each shared parameter once, under its first name
    unique = {name for name, _ in model.named_parameters()}
    aliases = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    return {
        name: torch.empty_like(tensor, device="cpu").copy_(tensor)
        for name, tensor in state.items()
        if name in unique or name not in aliases
    }


def load_unique_state_dict(model: nn.Module, path: Path, device: torch.device) -> None:
    """
    Load unique_state_dict's file into model, strictly: every persistent buffer and
    parameter must be there, except a second name of a shared parameter
    """
    missing, unexpected = model.load_state_dict(
        load_file(str(path), device=str(device)), strict=False
    )
    unique = {name for name, _ in model.named_parameters()}
    aliases = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    missing = [name for name in missing if name in unique or name not in aliases]
    if missing or unexpected:
        raise RuntimeError(
            f"{path} does not match the model: missing {missing}, unexpected {unexpected}"
        )


class PretrainedCheckpointer:
    def __init__(self, output_dir: Path, tokenizer: PreTrainedTokenizerFast) -> None:
        self.output_dir = output_dir
        self.tokenizer = tokenizer

    def save(
        self,
        trainer_state: TrainerState,
        model: PreTrainedModel,
        resume_state: dict[str, Any],
    ) -> None:
        step_dir = self.output_dir / f"step-{trainer_state.step}"
        partial_dir = step_dir.with_name(step_dir.name + ".partial")
        shutil.rmtree(partial_dir, ignore_errors=True)
        partial_dir.mkdir(parents=True)

        # HF format for uploading and Flock eval, resume.pt for continuing the run.
        # The HF dir gets the muP/CompleteP multipliers folded into a plain Llama, since a
        # stock loader never runs our forward. resume.pt keeps the unfolded weights.
        # A MoE model has no plain Llama to fold into, and no stock HF class runs every
        # router. It saves its config and its own weights file, which only our code
        # loads (src/eval_checkpoint.py scores it with our forward)
        if isinstance(model, LlamaCausalLM) and model.config.is_moe:
            model.config.save_pretrained(partial_dir)
            save_file(
                unique_state_dict(model),
                str(partial_dir / MOE_WEIGHTS_FILE),
                metadata={"format": "pt"},
            )
        else:
            hf_model = (
                model.export_plain_llama()
                if isinstance(model, LlamaCausalLM)
                else model
            )
            hf_model.save_pretrained(partial_dir)
            del hf_model
        self.tokenizer.save_pretrained(partial_dir)
        torch.save(resume_state, partial_dir / "resume.pt")
        (partial_dir / "trainer_state.json").write_text(
            json.dumps(dataclasses.asdict(trainer_state), indent=2)
        )

        # Commit point: only a complete checkpoint ever gets the step-N name
        partial_dir.rename(step_dir)

    def latest(self) -> Path | None:
        """
        The newest complete checkpoint, skipping .partial directories from a crashed save
        """
        if not self.output_dir.is_dir():
            return None

        steps = [
            (int(match.group(1)), path)
            for path in self.output_dir.iterdir()
            if (match := STEP_DIR_PATTERN.fullmatch(path.name)) and path.is_dir()
        ]

        return max(steps)[1] if steps else None
