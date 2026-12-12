#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Crop the published DeepSeek-V4.1-Flash checkpoint to its first layers for
single-node validation.

The release has 40 layers and 748 billion parameters; one node cannot train it. This writes a
directory that holds the first ``--layers`` layers, the embedding, the final norm and the head,
with a filtered ``model.safetensors.index.json`` and a ``config.json`` with that many layers, so
that XTuner loads it as an N-layer model, strictly. The weights are taken as they are published
(FP8 and FP4 with their scales); nothing is dequantized.

``--mode copy`` writes a directory of its own. A shard whose every tensor is kept is copied byte
for byte (each Engram table of the release has a shard of its own, 94.6 GiB); the kept tensors of
a shard that mixes them with dropped ones are written into new shards. ``--mode symlink`` only
links the files of the release and writes the two small files: it takes no space and needs the
release to stay where it is. The first four layers hold one Engram table, the one of layer 1;
the second is in layer 14.

``--vision`` also keeps the vision side, for training with images
(``examples/v1/config/sft_deepseek_v41_vl.py``): the vision tower, the aligner and the image
delimiters, 0.9 GiB more in the release. The router bias of the image tokens of a layer is kept
with its layer either way.

Usage::

    python xtuner/tools/model_converters/make_deepseek_v41_crop.py \\
        --source /path/to/DeepSeek-V4.1-Flash --save /path/to/DeepSeek-V4.1-Flash-4layer --layers 4
"""

import argparse
import json
import os
import re
import shutil
from collections import OrderedDict, defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


INDEX_NAME = "model.safetensors.index.json"
LAYER_KEY = re.compile(r"^layers\.(\d+)\.")
TOP_LEVEL_KEYS = ("embed.weight", "norm.weight", "head.weight")
VISION_KEY = re.compile(r"^(?:vision\.|aligner\.|image_(?:start|end|newline)$)")
SHARD_BYTES = 5 * 2**30


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="The released checkpoint, read only")
    parser.add_argument("--save", type=Path, required=True, help="Directory to write the cropped checkpoint")
    parser.add_argument("--layers", type=int, default=4, help="How many layers to keep, from layer 0")
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Also keep the vision tower, the aligner and the image delimiters, for training with images",
    )
    parser.add_argument(
        "--mode", choices=("copy", "symlink"), default="copy", help="copy writes a directory of its own"
    )
    parser.add_argument(
        "--shard-bytes", type=int, default=SHARD_BYTES, help="Size of the shards that hold extracted tensors"
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output directory if it exists")
    parser.add_argument("--dry-run", action="store_true", help="Only print what would be written")
    return parser.parse_args()


def kept(key: str, layers: int, vision: bool = False) -> bool:
    """Whether a released key is one of the first ``layers`` layers, the
    embedding, the norm or the head; with ``vision``, of the vision side
    too."""
    if VISION_KEY.match(key):
        return vision
    match = LAYER_KEY.match(key)
    if match is None:
        return key in TOP_LEVEL_KEYS
    return int(match.group(1)) < layers


def tensor_bytes(path: Path) -> dict[str, int]:
    """The bytes of every tensor of a safetensors file, read from its header
    alone."""
    with path.open("rb") as source:
        length = int.from_bytes(source.read(8), "little")
        header = json.loads(source.read(length))
    return {
        name: item["data_offsets"][1] - item["data_offsets"][0]
        for name, item in header.items()
        if name != "__metadata__"
    }


class Crop:
    """What the first ``layers`` layers of a release take from it."""

    def __init__(self, source: Path, layers: int, vision: bool = False):
        self.source, self.layers, self.vision = source, layers, vision
        self.index = json.loads((source / INDEX_NAME).read_text())
        self.weight_map: "OrderedDict[str, str]" = OrderedDict()
        self.sizes: dict[str, dict[str, int]] = {}
        self.whole: list[str] = []
        self.partial: list[str] = []
        keys_of_shard = defaultdict(list)
        for key, shard in self.index["weight_map"].items():
            keys_of_shard[shard].append(key)
        selected_of_shard = defaultdict(list)
        for key, shard in self.index["weight_map"].items():
            if kept(key, layers, vision):
                selected_of_shard[shard].append(key)
        for shard, keys in selected_of_shard.items():
            self.sizes[shard] = tensor_bytes(source / shard)
            (self.whole if len(keys) == len(keys_of_shard[shard]) else self.partial).append(shard)
        self.total = sum(self.sizes[shard][key] for shard in selected_of_shard for key in selected_of_shard[shard])
        self.selected_of_shard = selected_of_shard

    def describe(self) -> str:
        lines = [
            f"{sum(len(k) for k in self.selected_of_shard.values())} keys of the first {self.layers} layers"
            + (", vision side included" if self.vision else "")
            + f", {self.total / 2**30:.2f} GiB; {len(self.whole)} shards copied whole, "
            f"{len(self.partial)} with tensors extracted:"
        ]
        for shard in self.partial:
            lines.append(
                f"  {shard}: "
                + ", ".join(
                    f"{key} ({self.sizes[shard][key] / 2**20:.0f} MiB)" for key in self.selected_of_shard[shard]
                )
            )
        return "\n".join(lines)

    def copy_small_files(self, target: Path):
        """The tokenizer and the other small files; not the weights, the index,
        the configuration (both are written anew), not the reports and not
        directories."""
        for path in sorted(self.source.iterdir()):
            if (
                not path.is_file()
                or path.suffix in (".safetensors", ".pdf")
                or path.name in (INDEX_NAME, "config.json")
            ):
                continue
            shutil.copy2(path, target / path.name)

    def write_index_and_config(self, target: Path):
        (target / INDEX_NAME).write_text(
            json.dumps({"metadata": {"total_size": self.total}, "weight_map": self.weight_map})
        )
        config = json.loads((self.source / "config.json").read_text())
        # The text fields sit under ``text_config`` in the release; a text-only checkpoint keeps them
        # at the top level, where the model's ``from_hf`` reads them too.
        text = config.get("text_config", config)
        text["num_hidden_layers"] = self.layers
        # A table past the crop would leave the config naming a layer the checkpoint does not hold:
        # the layer ids and their row counts describe the same tables, so they are cut together.
        engram_layer_ids = text.get("engram_layer_ids")
        if engram_layer_ids:
            kept = [layer_idx < self.layers for layer_idx in engram_layer_ids]
            text["engram_layer_ids"] = [layer_idx for layer_idx, keep in zip(engram_layer_ids, kept) if keep]
            if "engram_num_embeddings" in text:
                text["engram_num_embeddings"] = [rows for rows, keep in zip(text["engram_num_embeddings"], kept) if keep]
        (target / "config.json").write_text(json.dumps(config, indent=2))

    def link(self, target: Path):
        """symlink mode: the files of the release stay where they are."""
        for path in sorted(self.source.iterdir()):
            if path.name not in (INDEX_NAME, "config.json"):
                # A link holds the path it is given, read from the directory of the links, not from the
                # working directory: a relative --source would leave links to files inside the crop.
                (target / path.name).symlink_to(path.resolve())
        self.weight_map = OrderedDict(
            (key, shard) for shard in self.selected_of_shard for key in self.selected_of_shard[shard]
        )

    def copy(self, target: Path, shard_bytes: int):
        """copy mode: whole shards byte for byte, the extracted tensors into new shards."""
        extracted = [(key, shard) for shard in self.partial for key in self.selected_of_shard[shard]]
        pending: dict[str, str] = {}  # key -> shard, for the index
        buffers, buffered, written = {}, 0, 0

        def flush():
            nonlocal buffered, written
            written += 1
            name = f"model-crop-{written:05d}.safetensors"
            save_file(buffers, target / name, metadata={"format": "pt"})
            self.weight_map.update((key, name) for key in pending)
            buffers.clear()
            pending.clear()
            buffered = 0

        for shard in self.whole:
            shutil.copyfile(self.source / shard, target / shard)
            self.weight_map.update((key, shard) for key in self.selected_of_shard[shard])
        for key, shard in extracted:
            if buffered and buffered + self.sizes[shard][key] > shard_bytes:
                flush()
            with safe_open(self.source / shard, framework="pt") as handle:
                buffers[key] = handle.get_tensor(key)
            pending[key] = shard
            buffered += self.sizes[shard][key]
        if buffers:
            flush()


def main():
    args = parse_args()
    config = json.loads((args.source / "config.json").read_text())
    available = config.get("text_config", config)["num_hidden_layers"]
    if not 1 <= args.layers <= available:
        raise SystemExit(f"--layers must be between 1 and the checkpoint's {available} layers, got {args.layers}")
    if args.shard_bytes <= 0:
        raise SystemExit(f"--shard-bytes must be positive, got {args.shard_bytes}")
    crop = Crop(args.source, args.layers, args.vision)
    if args.dry_run:
        print(crop.describe())
        return
    if args.save.exists() and not args.overwrite:
        raise SystemExit(f"{args.save} exists; give --overwrite or another directory")
    # Everything is built in a staging sibling and renamed into place at the end, so an
    # interrupted crop never leaves a half-written <save> that would load as a checkpoint; a
    # failed --overwrite keeps the previous crop, because the old directory is only removed
    # once the new one is complete.
    staging = args.save.with_name(f".{args.save.name}.staging-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        staging.mkdir(parents=True)
        if args.mode == "symlink":
            # Every file of the release is linked, the tokenizer and the rest included: a small file
            # copied here first would be in the way of its own link.
            crop.link(staging)
        else:
            crop.copy_small_files(staging)
            crop.copy(staging, args.shard_bytes)
        crop.write_index_and_config(staging)
        if args.save.exists():
            shutil.rmtree(args.save)
        staging.rename(args.save)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(crop.describe())
    print(f"{args.save}: {len(crop.weight_map)} keys of the first {args.layers} layers")


if __name__ == "__main__":
    main()
