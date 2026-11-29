"""
Types shared by the training data pipeline (src/recipe_loader.py) and Trainer.
"""

from typing import Any, Protocol, TypedDict

import numpy
from torch import Tensor

# a 1d ndarray with int32
type TokenArray = numpy.ndarray[tuple[int], numpy.dtype[numpy.int32]]


class Stateful(Protocol):
    """
    A pipeline stage whose position can be saved and restored, for resuming a run
    """

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class Batch(TypedDict):
    input_ids: Tensor
    labels: Tensor
    position_ids: Tensor
