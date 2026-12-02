"""
Per-parameter optimizer overrides: a module marks some of its parameters to be trained
differently from the default rule in build_muon_adamw (Muon for every matrix in the
decoder layers, AdamW for the embedding and the RMSNorm gains).

A module calls use_adamw on its parameters when it builds them, e.g. a router:

    self.gate = nn.Linear(d, num_experts, bias=False)
    use_adamw(self.gate.weight, group="router", lr=3e-3, weight_decay=0.0)

build_muon_adamw then puts every parameter marked with the same group into one AdamW
param group named adamw_<group> (its lr is logged as train/learning_rate/adamw_<group>
and follows the same schedule). The mark is an attribute of the parameter itself, so it
lives in this leaf module: model code can import it without importing the optimizer.
"""

from dataclasses import dataclass

from torch import nn

ATTRIBUTE = "optimizer_override"


@dataclass(frozen=True)
class AdamWOverride:
    """
    group: the param group's name suffix; parameters of one group share lr and decay.
    lr, weight_decay: None takes the run's --adamw-lr / --adamw-weight-decay. The lr is
    used as given, with no muP width scaling
    """

    group: str
    lr: float | None = None
    weight_decay: float | None = None


def use_adamw(
    parameter: nn.Parameter,
    group: str,
    lr: float | None = None,
    weight_decay: float | None = None,
) -> None:
    """Train parameter with AdamW in the param group adamw_<group>"""
    setattr(parameter, ATTRIBUTE, AdamWOverride(group, lr, weight_decay))


def optimizer_override(parameter: nn.Parameter) -> AdamWOverride | None:
    return getattr(parameter, ATTRIBUTE, None)
