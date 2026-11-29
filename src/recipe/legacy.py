"""
Version 1 and 2 recipes, over shard stores from prepare.py. Kept so src.recipe.convert
can turn them into version 3 recipes (src/recipe/recipe.py), which select documents of
the Lance sources directly. What follows describes these old recipes.

The compiled recipe: what RecipeTokenStream trained on (only reading is kept).

A recipe directory holds recipe.json plus one selection per (phase, cursor, shard):

    <recipe>/recipe.json
    <recipe>/compiler.py                                the compiler that wrote it
    <recipe>/selections/<phase>/<cursor>/<shard>.npy    sorted unique uint32 doc indices

A recipe is a list of phases, trained in order. A phase is a set of cursors mixed
uniformly at random; a cursor is a selection of documents from one source store. A
document index is its position in the shard's stored order, the same order meta/
columns and row_ids.npy use. recipe.json only names things, every per-document array
lives in a selection file, so the JSON stays small at any scale.

A cursor marked repeat holds extra copies of documents some non-repeat cursor already
selects. Their tokens are the ones LAB.md lets us repeat for free, up to 10% of the rest.

A recipe's rules live in its compiler's code (src/recipe/compilers/, run through
src/recipe/compile.py), so version 2 keeps that code: a copy in compiler.py, and in
recipe.json's "compiler" the module, git commit and arguments it ran with. Version 1
recipes have no compiler record and still load.
"""

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy

from ..tokenizer import ShardStore

RECIPE_VERSION = 2
# Versions load_recipe reads; 1 is 2 without the compiler record
READABLE_VERSIONS = (1, 2)
RECIPE_FILE = "recipe.json"
COMPILER_FILE = "compiler.py"
MAX_REPEAT_FRACTION = 0.1

# Names become path components of the selection files
NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

type Selection = numpy.ndarray[tuple[int], numpy.dtype[numpy.uint32]]
type Lengths = numpy.ndarray[tuple[int], numpy.dtype[numpy.int64]]


@dataclass(frozen=True)
class ShardSelection:
    name: str
    # Path of the selection file, relative to the recipe directory
    selection: str
    tokens: int
    documents: int


@dataclass(frozen=True)
class Cursor:
    name: str
    source: str
    store: str
    repeat: bool
    tokens: int
    documents: int
    shards: list[ShardSelection]


@dataclass(frozen=True)
class Phase:
    name: str
    tokens: int
    documents: int
    cursors: list[Cursor]


@dataclass(frozen=True)
class Recipe:
    version: int
    seed: int
    tokenizer: str
    total_tokens: int
    repeated_tokens: int
    phases: list[Phase]
    # What wrote the recipe: module, path, git commit, arguments. None in version 1
    compiler: dict[str, Any] | None = None
    # Where the recipe was loaded from; not part of recipe.json
    uri: str = ""

    def sources(self) -> list[str]:
        return sorted(
            {cursor.source for phase in self.phases for cursor in phase.cursors}
        )

    def to_dict(self) -> dict[str, Any]:
        content = dataclasses.asdict(self)
        del content["uri"]
        return content

    @staticmethod
    def from_dict(content: Mapping[str, Any], uri: str = "") -> Recipe:
        if content["version"] not in READABLE_VERSIONS:
            raise ValueError(
                f"recipe version {content['version']}, expected one of "
                f"{READABLE_VERSIONS}"
            )

        return Recipe(
            version=content["version"],
            seed=content["seed"],
            tokenizer=content["tokenizer"],
            total_tokens=content["total_tokens"],
            repeated_tokens=content["repeated_tokens"],
            phases=[
                Phase(
                    name=phase["name"],
                    tokens=phase["tokens"],
                    documents=phase["documents"],
                    cursors=[
                        Cursor(
                            name=cursor["name"],
                            source=cursor["source"],
                            store=cursor["store"],
                            repeat=cursor["repeat"],
                            tokens=cursor["tokens"],
                            documents=cursor["documents"],
                            shards=[
                                ShardSelection(**shard) for shard in cursor["shards"]
                            ],
                        )
                        for cursor in phase["cursors"]
                    ],
                )
                for phase in content["phases"]
            ],
            compiler=content.get("compiler"),
            uri=uri,
        )


def load_recipe(uri: str) -> Recipe:
    store = ShardStore(uri)
    content = store.read_json(RECIPE_FILE)

    if content is None:
        raise FileNotFoundError(f"no {RECIPE_FILE} in {store.uri}")

    return Recipe.from_dict(content, uri=store.uri)


def read_shard_names(store: ShardStore) -> list[str]:
    manifest = store.read_json("manifest.json")

    if manifest is None:
        raise FileNotFoundError(f"no manifest.json in {store.uri}, run prepare.py")

    shards = manifest["shards"]

    if not isinstance(shards, list) or not shards:
        raise ValueError(f"manifest.json in {store.uri} lists no shards")

    return [shard["name"] for shard in shards]
