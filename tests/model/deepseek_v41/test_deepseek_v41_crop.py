# Copyright (c) OpenMMLab. All rights reserved.
"""The crop tool of the DeepSeek-V4.1 release, ``make_deepseek_v41_crop.py``, on a release of
three layers in miniature: a directory of links or one of its own, with and without the vision
side.

TestDSparkCrop:
    test_keep_draft: Native stages, their scales and schedule in a copy or symlink crop.
    test_invalid_draft: Incompatible stage metadata or feature mapping stops before writing.
    test_target_only: Omit stale draft metadata when dropping the draft weights.
    test_read_only_source: Protect the source even with an explicit overwrite.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.model.deepseek_v41._helpers.deepseek_v41_checkpoint import RELEASED_TEXT
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config


SCRIPT = Path("xtuner/tools/model_converters/make_deepseek_v41_crop.py")
INDEX = "model.safetensors.index.json"
LAYERS, KEPT = 3, 2
SMALL_FILES = ("tokenizer.json", "tokenizer_config.json", "README.md", "DeepSeek_V41_Tech_Report.pdf")
# Three shards, as the release mixes them: one whose every tensor is kept, one that mixes kept
# and dropped tensors of the text backbone, one that holds the vision side and the DSpark draft.
SHARDS = {
    "model-00001-of-00003.safetensors": (
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.0.attn.weight",
        "layers.1.attn.weight",
    ),
    "model-00002-of-00003.safetensors": (
        "layers.0.ffn.gate.bias",
        "layers.1.ffn.gate.bias",
        "layers.1.ffn.gate.bias_vl",
        "layers.2.attn.weight",
        "layers.2.ffn.gate.bias_vl",
    ),
    "model-00003-of-00003.safetensors": (
        "vision.patch_embed.proj.weight",
        "vision.norm.weight",
        "aligner.w1.weight",
        "image_start",
        "image_end",
        "image_newline",
        "mtp.0.main_proj.weight",
        "mtp.0.main_proj.scale",
        "mtp.1.ffn.gate.bias_vl",
    ),
}
TEXT_KEYS = {
    key
    for tensors in SHARDS.values()
    for key in tensors
    if not key.startswith(("vision.", "aligner.", "image_", "mtp."))
}
VISION_KEYS = {
    key for tensors in SHARDS.values() for key in tensors if key.startswith(("vision.", "aligner.", "image_"))
}


def write_release(path: Path) -> None:
    path.mkdir()
    for name, keys in SHARDS.items():
        generator = torch.Generator().manual_seed(sum(map(ord, name)))
        # The two router biases are float32 in the release; the image delimiters are a vector.
        tensors = {}
        for key in keys:
            shape = (8,) if key.startswith("image_") else (2, 4)
            tensors[key] = torch.randn(*shape, generator=generator).to(
                torch.bfloat16 if key.endswith("weight") else torch.float32
            )
        save_file(tensors, path / name)
    weight_map = {key: name for name, keys in SHARDS.items() for key in keys}
    (path / INDEX).write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}))
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "image_token_id": 129264,
                "text_config": {
                    "num_hidden_layers": LAYERS,
                    "hidden_size": 4,
                    "engram_layer_ids": [1, 2],
                    "engram_num_embeddings": [30, 40],
                },
                "vision_config": {"num_hidden_layers": 2, "hidden_size": 4},
            }
        )
    )
    for name in SMALL_FILES:
        (path / name).write_bytes(name.encode())


def run(source: Path, save: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--source", str(source), "--save", str(save), "--layers", str(KEPT), *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def expected_keys(vision: bool) -> set[str]:
    keys = {key for key in TEXT_KEYS if not key.startswith(f"layers.{LAYERS - 1}.")}
    return keys | VISION_KEYS if vision else keys


def tensors_of(directory: Path) -> dict[str, torch.Tensor]:
    weight_map = json.loads((directory / INDEX).read_text())["weight_map"]
    loaded = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(directory / shard, framework="pt", device="cpu") as file:
            for key in file.keys():
                loaded[key] = file.get_tensor(key)
    return loaded


def truncate_after_header(shard: Path) -> None:
    """Cut a shard's data short but keep its header: the tool reads the tensor
    sizes from the header alone, so the failure lands in the middle of the copy
    instead of at startup."""
    raw = shard.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    shard.write_bytes(raw[: 8 + length + 8])


@pytest.fixture
def release(tmp_path: Path) -> Path:
    source = tmp_path / "release"
    write_release(source)
    return source


def check_index_and_config(save: Path, vision: bool):
    weight_map = json.loads((save / INDEX).read_text())["weight_map"]
    assert set(weight_map) == expected_keys(vision)
    # The bias of the image tokens goes with its layer, whether or not the vision side does.
    assert "layers.1.ffn.gate.bias_vl" in weight_map and "layers.2.ffn.gate.bias_vl" not in weight_map
    assert not any(key.startswith("mtp.") for key in weight_map)
    config = json.loads((save / "config.json").read_text())
    assert config["text_config"]["num_hidden_layers"] == KEPT
    assert {name: value for name, value in config["text_config"].items() if name != "num_hidden_layers"} == {
        "hidden_size": 4,
        # Layer 2 is past the crop: its Engram table would be named but never held.
        "engram_layer_ids": [1],
        "engram_num_embeddings": [30],
    }
    assert config["vision_config"] == {"num_hidden_layers": 2, "hidden_size": 4}
    assert config["image_token_id"] == 129264


class TestCrop:
    def test_the_layer_count_and_the_shard_size_are_checked_before_anything_runs(self, release: Path, tmp_path: Path):
        for extra, message in (
            ("--layers 0", "between 1"),
            (f"--layers {LAYERS + 1}", "between 1"),
            ("--shard-bytes 0", "positive"),
        ):
            layers = extra.split()[-1] if extra.startswith("--layers") else str(KEPT)
            shards = extra.split()[-1] if extra.startswith("--shard-bytes") else str(5 * 2**30)
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--source",
                    str(release),
                    "--save",
                    str(tmp_path / "never"),
                    "--layers",
                    layers,
                    "--shard-bytes",
                    shards,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert result.returncode != 0 and message in result.stderr, (extra, result.stderr)
        assert not (tmp_path / "never").exists()

    @pytest.mark.parametrize("vision", [False, True])
    def test_a_directory_of_links_keeps_every_file_and_filters_the_index(
        self, release: Path, tmp_path: Path, vision: bool
    ):
        save = tmp_path / "links"
        result = run(release, save, "--mode", "symlink", *(["--vision"] if vision else []))
        assert result.returncode == 0, result.stderr
        check_index_and_config(save, vision)
        # Every file of the release is a link to it, but the two that are written anew.
        entries = {path.name: path for path in save.iterdir()}
        assert set(entries) == {path.name for path in release.iterdir()}
        for name, path in entries.items():
            if name in (INDEX, "config.json"):
                assert not path.is_symlink(), name
            else:
                assert path.is_symlink() and path.resolve() == (release / name).resolve(), name

    @pytest.mark.parametrize("vision", [False, True])
    def test_a_directory_of_its_own_holds_the_kept_tensors_bit_for_bit(
        self, release: Path, tmp_path: Path, vision: bool
    ):
        save = tmp_path / "copy"
        result = run(release, save, "--mode", "copy", *(["--vision"] if vision else []))
        assert result.returncode == 0, result.stderr
        check_index_and_config(save, vision)
        assert not any(path.is_symlink() for path in save.iterdir())
        assert not any(path.name.endswith(".pdf") for path in save.iterdir())
        assert (save / "tokenizer.json").read_bytes() == (release / "tokenizer.json").read_bytes()
        written, original = tensors_of(save), tensors_of(release)
        assert set(written) == expected_keys(vision)
        for key, tensor in written.items():
            assert torch.equal(tensor, original[key]) and tensor.dtype == original[key].dtype, key

    @pytest.mark.parametrize("vision", [False, True])
    def test_a_dry_run_writes_nothing(self, release: Path, tmp_path: Path, vision: bool):
        save = tmp_path / "dry"
        result = run(release, save, *(["--vision"] if vision else []), "--dry-run")
        assert result.returncode == 0, result.stderr
        assert not save.exists()
        # How many keys would be kept, and whether the vision side is among them.
        suffix = ", vision side included" if vision else ""
        assert f"{len(expected_keys(vision))} keys of the first {KEPT} layers{suffix}," in result.stdout
        if not vision:
            assert "vision side" not in result.stdout

    @pytest.mark.parametrize("vision", [False, True])
    def test_the_links_hold_an_absolute_path_when_the_source_is_named_relative(
        self, release: Path, tmp_path: Path, vision: bool
    ):
        save = tmp_path / "relative"
        # The release is named by its name alone, from its parent directory. A link holds the path it
        # is given, read from the directory of the links: given a relative one, it would point into
        # the crop.
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT.resolve()),
                "--source",
                release.name,
                "--save",
                str(save),
                "--layers",
                str(KEPT),
                "--mode",
                "symlink",
                *(["--vision"] if vision else []),
            ],
            cwd=release.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        links = [path for path in save.iterdir() if path.is_symlink()]
        assert links and all(link.resolve() == (release / link.name).resolve() for link in links)

    def test_an_existing_directory_is_not_written_over_unless_asked(self, release: Path, tmp_path: Path):
        save = tmp_path / "existing"
        save.mkdir()
        (save / "mine").write_text("keep")
        result = run(release, save, "--mode", "symlink")
        assert result.returncode != 0 and "exists" in result.stderr
        assert [path.name for path in save.iterdir()] == ["mine"]
        assert run(release, save, "--mode", "symlink", "--overwrite").returncode == 0
        assert not (save / "mine").exists()

    def test_an_interrupted_crop_leaves_no_half_written_save(self, release: Path, tmp_path: Path):
        # The mixed shard's data is cut short, as an interrupted download would leave it: the
        # header still names every tensor, so the tool only fails once it reads the data.
        truncate_after_header(release / "model-00002-of-00003.safetensors")
        save = tmp_path / "save"
        result = run(release, save)
        assert result.returncode != 0, (result.stdout, result.stderr)
        # Neither a half-written save nor the staging directory survives the failure.
        assert [path.name for path in tmp_path.iterdir()] == ["release"]

    def test_a_failed_overwrite_keeps_the_previous_crop(self, release: Path, tmp_path: Path):
        save = tmp_path / "save"
        assert run(release, save).returncode == 0
        tensors_before = tensors_of(save)
        truncate_after_header(release / "model-00002-of-00003.safetensors")
        result = run(release, save, "--overwrite")
        assert result.returncode != 0, (result.stdout, result.stderr)
        # The previous crop is still there, whole: the old directory is only removed once the
        # new one is complete.
        after = tensors_of(save)
        assert set(after) == set(tensors_before)
        for key, tensor in after.items():
            assert torch.equal(tensor, tensors_before[key]) and tensor.dtype == tensors_before[key].dtype, key

    def test_the_cropped_config_loads_with_its_engram_tables_paired(self, tmp_path: Path):
        # 裁掉的层带走的表要从 engram_num_embeddings 里一起去掉：层号和行数描述的是同一组表，原来只裁
        # 层号，裁出来的配置一对不上，模型配置一构建就报"每个层号要有一个行数"。
        source = tmp_path / "release"
        write_release(source)
        text = RELEASED_TEXT | {
            "vocab_size": 11,
            "num_hidden_layers": LAYERS,
            "engram_layer_ids": [1, 2],
            "engram_num_embeddings": [30, 40],
        }
        (source / "config.json").write_text(
            json.dumps({"model_type": "deepseek_v41", "pad_token_id": 2, "eos_token_id": 1, "text_config": text})
        )
        save = tmp_path / "crop"

        result = run(source, save)

        assert result.returncode == 0, result.stderr
        engram = DeepseekV41Config.from_hf(save).engram
        assert engram is not None
        assert engram.layer_ids == [1] and engram.num_embeddings == [30]

    def test_a_config_with_its_text_fields_at_the_top_level_is_cropped_too(self, release: Path, tmp_path: Path):
        # 只有文本主干的检查点把字段放在 config.json 的顶层：和模型的 from_hf 一样读得到。
        config = json.loads((release / "config.json").read_text())
        flat = {name: value for name, value in config.items() if name != "text_config"} | config["text_config"]
        (release / "config.json").write_text(json.dumps(flat))
        save = tmp_path / "flat"

        result = run(release, save)

        assert result.returncode == 0, result.stderr
        config = json.loads((save / "config.json").read_text())
        assert config["num_hidden_layers"] == KEPT
        assert config["engram_layer_ids"] == [1] and config["engram_num_embeddings"] == [30]


class TestDSparkCrop:
    """The optional draft stages of a cropped checkpoint need an explicit
    feature mapping."""

    @pytest.fixture
    def draft(self, release: Path) -> Path:
        path = release / "config.json"
        config = json.loads(path.read_text())
        config["text_config"].update(
            num_nextn_predict_layers=2,
            dspark_target_layer_ids=[1, 2],
            dspark_block_size=5,
            compress_ratios=[0, 0, 2, 0, 0],
            kv_source_layer_ids=[2],
            index_source_layer_ids=[2],
            candidate_source_layer_id=2,
            engram_layer_ids=[1, 2],
            engram_num_embeddings=[11, 17],
        )
        path.write_text(json.dumps(config))
        return release

    @pytest.mark.parametrize(("mode", "vision"), [("copy", False), ("symlink", True)])
    def test_keep_draft(self, draft: Path, tmp_path: Path, mode: str, vision: bool) -> None:
        # 裁剪保留原生草稿和缩放张量，特征映射与压缩计划匹配新的主干层数。
        source = (draft / "config.json").read_bytes()
        save = tmp_path / "cropped"
        args = ["--mode", mode, "--mtp-target-layers", "0", "1"]
        if vision:
            args.append("--vision")
        result = run(draft, save, *args)
        assert result.returncode == 0, result.stderr
        original = tensors_of(draft)
        stage_keys = {key for key in original if key.startswith("mtp.")}
        assert set(json.loads((save / INDEX).read_text())["weight_map"]) == expected_keys(vision) | stage_keys
        stored = tensors_of(save)
        assert all(torch.equal(stored[key], original[key]) for key in stage_keys)
        text = json.loads((save / "config.json").read_text())["text_config"]
        assert text["num_hidden_layers"] == 2 and text["num_nextn_predict_layers"] == 2
        assert text["dspark_target_layer_ids"] == [0, 1] and text["dspark_block_size"] == 5
        assert text["compress_ratios"] == [0, 0, 0, 0]
        assert text["kv_source_layer_ids"] == text["index_source_layer_ids"] == []
        assert text["candidate_source_layer_id"] == -1
        assert text["engram_layer_ids"] == [1] and text["engram_num_embeddings"] == [11]
        assert (draft / "config.json").read_bytes() == source

    @pytest.mark.parametrize("targets", [["0"], ["0", "2"], ["1", "1"], ["0", "1"]])
    def test_invalid_draft(self, draft: Path, tmp_path: Path, targets: list[str]) -> None:
        # 目标层数、顺序、范围或草稿分片不合法时，不写入输出目录。
        if targets == ["0", "1"]:
            index = json.loads((draft / INDEX).read_text())
            del index["weight_map"]["mtp.1.ffn.gate.bias_vl"]
            (draft / INDEX).write_text(json.dumps(index))
        save = tmp_path / "invalid"
        result = run(draft, save, "--mtp-target-layers", *targets)
        assert result.returncode and "DSpark" in result.stderr
        assert not save.exists()

    def test_target_only(self, draft: Path, tmp_path: Path) -> None:
        # 默认裁剪丢弃草稿权重时也清除对应的配置项。
        save = tmp_path / "target"
        result = run(draft, save, "--mode", "symlink")
        assert result.returncode == 0, result.stderr
        text = json.loads((save / "config.json").read_text())["text_config"]
        assert text["num_nextn_predict_layers"] == 0
        assert text["compress_ratios"] == [0, 0]
        assert text["kv_source_layer_ids"] == text["index_source_layer_ids"] == []
        assert text["candidate_source_layer_id"] == -1
        assert text["engram_layer_ids"] == [1] and text["engram_num_embeddings"] == [11]
        assert not any(key.startswith("dspark_") for key in text)
        assert not any(k.startswith("mtp.") for k in json.loads((save / INDEX).read_text())["weight_map"])

    def test_read_only_source(self, draft: Path) -> None:
        # 显式覆盖也不能改写源模型或删除包含它的目录。
        source = (draft / "config.json").read_bytes()
        for output in (draft, draft.parent):
            result = run(draft, output, "--overwrite", "--mtp-target-layers", "0", "1")
            assert result.returncode and "source" in result.stderr
            assert (draft / "config.json").read_bytes() == source
