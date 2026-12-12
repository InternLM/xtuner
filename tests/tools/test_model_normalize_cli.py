import json

import pytest

from xtuner.tools.model_normalize.cli import _reference_predicate


def test_reference_policy_selects_scale_companions(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.mlp.up_proj.weight": "model-00001-of-00001.safetensors",
                    "model.layers.0.mlp.up_proj.weight_scale_inv": "model-00001-of-00001.safetensors",
                    "model.layers.0.mtp.fc.weight": "model-00001-of-00001.safetensors",
                }
            }
        )
    )
    predicate = _reference_predicate(reference)
    assert predicate("model.layers.0.mlp.up_proj.weight")
    assert not predicate("model.layers.0.mtp.fc.weight")


def test_mtp_keys_are_not_filtered_by_reference_policy(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.mtp.fc.weight": "model-00001-of-00001.safetensors",
                    "model.layers.0.mtp.fc.weight_scale_inv": "model-00001-of-00001.safetensors",
                }
            }
        )
    )
    predicate = _reference_predicate(reference)
    assert predicate("model.layers.0.mtp.fc.weight")


def test_repack_preserves_mtp_keys(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    import torch

    from xtuner.tools.model_normalize.repack import repack

    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    tensors = {
        "model.layers.0.mlp.up_proj.weight": torch.ones((2, 2), dtype=torch.bfloat16),
        "model.layers.0.mtp.fc.weight": torch.zeros((2, 2), dtype=torch.bfloat16),
    }
    save_file(tensors, source / "engine-rank0.safetensors")
    (source / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": dict.fromkeys(tensors, "engine-rank0.safetensors"),
            }
        )
    )
    repack(source, output, shard_size_bytes=1024)
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(tensors)
    assert (output / "model-00001-of-00001.safetensors").is_file()


MIT_LICENSE = """\
MIT License

Copyright (c) 2026 Example Author

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def test_rewrite_license_holder_replaces_copyright_line():
    from xtuner.tools.model_normalize.cli import _rewrite_license_holder

    rewritten, replaced = _rewrite_license_holder(MIT_LICENSE)
    assert replaced
    assert "Copyright 2025-2026 Shanghai AI Laboratory" in rewritten
    # The original holder is gone.
    assert "Example Author" not in rewritten
    # The MIT permission body is preserved verbatim.
    assert "Permission is hereby granted, free of charge" in rewritten
    assert "THE SOFTWARE IS PROVIDED" in rewritten


def test_rewrite_license_holder_no_copyright_line():
    from xtuner.tools.model_normalize.cli import _rewrite_license_holder

    text = "Some license body\nwithout a copyright line\n"
    rewritten, replaced = _rewrite_license_holder(text)
    assert not replaced
    assert rewritten == text


def test_rewrite_license_holder_only_first_copyright_line():
    from xtuner.tools.model_normalize.cli import _rewrite_license_holder

    text = "Copyright (c) 2026 Example Author\nsome line\nCopyright (c) 2030 Other\n"
    rewritten, replaced = _rewrite_license_holder(text)
    assert replaced
    # Only the first Copyright line is rewritten; the second is left as-is.
    assert rewritten == "Copyright 2025-2026 Shanghai AI Laboratory\nsome line\nCopyright (c) 2030 Other\n"


def test_apply_base_model_assets_copies_generation_config(tmp_path):
    from xtuner.tools.model_normalize.cli import _apply_base_model_assets

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "generation_config.json").write_text(json.dumps({"a": 1}))
    output = tmp_path / "output"
    output.mkdir()
    # A pre-existing generation_config is overwritten.
    (output / "generation_config.json").write_text(json.dumps({"old": True}))

    _apply_base_model_assets(base_dir, output)

    assert json.loads((output / "generation_config.json").read_text()) == {"a": 1}


def test_apply_base_model_assets_rewrites_license(tmp_path):
    from xtuner.tools.model_normalize.cli import _apply_base_model_assets

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "LICENSE").write_text(MIT_LICENSE)
    output = tmp_path / "output"
    output.mkdir()

    _apply_base_model_assets(base_dir, output)

    license_text = (output / "LICENSE").read_text()
    assert "Copyright 2025-2026 Shanghai AI Laboratory" in license_text
    assert "Example Author" not in license_text
    assert "Permission is hereby granted" in license_text


def test_apply_base_model_assets_none_is_noop(tmp_path):
    from xtuner.tools.model_normalize.cli import _apply_base_model_assets

    output = tmp_path / "output"
    output.mkdir()
    (output / "generation_config.json").write_text(json.dumps({"keep": True}))

    # No exception, no change to output.
    _apply_base_model_assets(None, output)
    assert json.loads((output / "generation_config.json").read_text()) == {"keep": True}
    assert not (output / "LICENSE").exists()


def test_apply_base_model_assets_missing_files_is_noop(tmp_path):
    from xtuner.tools.model_normalize.cli import _apply_base_model_assets

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    output = tmp_path / "output"
    output.mkdir()

    _apply_base_model_assets(base_dir, output)
    assert not (output / "generation_config.json").exists()
    assert not (output / "LICENSE").exists()


def test_apply_base_model_assets_missing_dir_raises(tmp_path):
    from xtuner.tools.model_normalize.cli import _apply_base_model_assets

    with pytest.raises(FileNotFoundError):
        _apply_base_model_assets(tmp_path / "does-not-exist", tmp_path / "output")


def test_load_dtype_map_accepts_string_and_pair_values(tmp_path):
    from xtuner.tools.model_normalize.dtypes import load_dtype_map

    path = tmp_path / "map.json"
    path.write_text(json.dumps({"a.weight": "BF16", "b.weight": ["F32", [2, 2]]}))
    assert load_dtype_map(path) == {"a.weight": "BF16", "b.weight": "F32"}
    assert load_dtype_map(None) == {}


def test_alignable_dtype_ignores_fp8_and_integer_targets():
    from xtuner.tools.model_normalize.dtypes import alignable_dtype

    dtype_map = {"a.weight": "BF16", "b.weight": "F8_E4M3", "c.weight": "I64"}
    assert alignable_dtype(dtype_map, "a.weight") == "BF16"
    assert alignable_dtype(dtype_map, "b.weight") is None
    assert alignable_dtype(dtype_map, "c.weight") is None
    assert alignable_dtype(dtype_map, "missing.weight") is None


def test_align_tensor_casts_f32_to_bf16_and_skips_matching_dtype():
    torch = pytest.importorskip("torch")
    from xtuner.tools.model_normalize.dtypes import align_tensor

    tensor = torch.zeros(2, 2, dtype=torch.float32)
    casted, changed = align_tensor(tensor, "BF16")
    assert changed
    assert casted.dtype == torch.bfloat16
    same, changed_again = align_tensor(casted, "BF16")
    assert not changed_again
    assert same.dtype == torch.bfloat16


def test_repack_applies_dtype_map(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file, save_file

    from xtuner.tools.model_normalize.repack import repack

    source = tmp_path / "source"
    source.mkdir()
    key = "model.language_model.layers.0.linear_attn.norm.weight"
    save_file(
        {
            key: torch.zeros(128, dtype=torch.float32),
            "model.language_model.layers.0.linear_attn.A_log": torch.zeros(48, dtype=torch.float32),
        },
        source / "model-00001-of-00001.safetensors",
    )

    target = tmp_path / "target"
    repack(
        source,
        target,
        shard_size_bytes=1024**3,
        dtype_map={key: "BF16", "model.language_model.layers.0.linear_attn.A_log": "F32"},
    )

    written = load_file(target / "model-00001-of-00001.safetensors")
    assert written[key].dtype == torch.bfloat16
    assert written["model.language_model.layers.0.linear_attn.A_log"].dtype == torch.float32

    index = json.loads((target / "model.safetensors.index.json").read_text())
    # 128 norm elements in bf16 + 48 A_log elements kept in fp32
    assert index["metadata"]["total_size"] == 128 * 2 + 48 * 4


def test_scale_compute_precision_is_opt_in():
    from xtuner.tools.model_normalize.cli import build_parser

    parser = build_parser()
    argv = ["to-fp8", "--source", "source", "--output", "output", "--reference", "reference"]
    assert parser.parse_args(argv).scale_compute_dtype == "float64"
    assert parser.parse_args(argv + ["--scale-compute-dtype", "float32"]).scale_compute_dtype == "float32"


def test_qwen_fp8_rounding_and_scale_storage(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    if not torch.cuda.is_available():
        pytest.skip("Qwen FP32 scale rounding is validated on CUDA")
    from safetensors.torch import load_file, save_file

    from xtuner.tools.model_normalize.fp8 import convert, per_block_quant_torch

    # Exactly representable BF16 values at an FP8 rounding boundary. Computing
    # scale in FP64 yields 48; Qwen's FP32 division yields 44. Rounding the scale
    # to BF16 BEFORE dividing would incorrectly restore the FP64-path result.
    tensor = torch.full((128, 128), 0.0084228515625, dtype=torch.bfloat16)
    tensor[0, 0] = 0.08203125
    legacy, _ = per_block_quant_torch(tensor.cuda())
    qwen, scale = per_block_quant_torch(tensor.cuda(), scale_compute_dtype=torch.float32)
    assert legacy[0, 1].float().item() == 48.0
    assert qwen[0, 1].float().item() == 44.0
    assert scale.dtype == torch.float32
    assert scale.bfloat16().float().item() == 0.00018310546875

    source = tmp_path / "source"
    source.mkdir()
    key = "model.language_model.layers.0.mlp.up_proj.weight"
    norm_key = "model.language_model.layers.0.linear_attn.norm.weight"
    tensors = {key: tensor, norm_key: torch.ones(128, dtype=torch.float32)}
    save_file(tensors, source / "engine.safetensors")
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "engine.safetensors")})
    )
    (source / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    output = tmp_path / "output"
    convert(
        source,
        output,
        should_quantize=lambda name: name == key,
        max_workers=1,
        scale_compute_dtype=torch.float32,
        dtype_map={key: "F8_E4M3", key + "_scale_inv": "BF16", norm_key: "BF16"},
    )
    written = load_file(output / "engine.safetensors")
    assert torch.equal(written[key].view(torch.uint8), qwen.cpu().view(torch.uint8))
    assert written[key + "_scale_inv"].dtype == torch.bfloat16
    assert torch.equal(written[key + "_scale_inv"], scale.bfloat16().cpu())
    assert written[norm_key].dtype == torch.bfloat16


def test_fp8_rounding_options_default_to_rtn():
    from xtuner.tools.model_normalize.cli import build_parser

    parser = build_parser()
    argv = ["to-fp8", "--source", "source", "--output", "output", "--reference", "reference"]
    defaults = parser.parse_args(argv)
    assert defaults.rounding == "rtn"
    assert defaults.sr_seed == 0

    sr_args = parser.parse_args(argv + ["--rounding", "sr", "--sr-seed", "42"])
    assert sr_args.rounding == "sr"
    assert sr_args.sr_seed == 42


@pytest.mark.parametrize("float8_dtype_name", ["float8_e4m3fn", "float8_e4m3fnuz"])
def test_fp8_sr_picks_adjacent_grid_values_and_preserves_exact_grid(float8_dtype_name):
    torch = pytest.importorskip("torch")
    from xtuner.tools.model_normalize.fp8 import _fp8_neighbor_luts_cpu, _to_fp8_stochastic

    float8_dtype = getattr(torch, float8_dtype_name)
    max_val = torch.finfo(float8_dtype).max
    # Mix exact grid points (0, -0, +/-max, subnormal, normal) and off-grid values.
    exact = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 2.5, -16.0, max_val, -max_val],
        dtype=torch.float32,
    ).to(float8_dtype)
    exact_f32 = exact.float()
    gen = torch.Generator(device="cpu").manual_seed(123)
    exact_out = _to_fp8_stochastic(exact_f32.repeat(128), float8_dtype, generator=gen)
    assert torch.equal(exact_out.float(), exact_f32.repeat(128))
    assert torch.isfinite(exact_out.float()).all()

    # Off-grid values across subnormal, normal, negative, and clamped regions.
    vals = torch.linspace(-max_val * 1.1, max_val * 1.1, 4096, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(456)
    sr_out = _to_fp8_stochastic(vals, float8_dtype, generator=gen)
    assert torch.isfinite(sr_out.float()).all()

    v_clamped = vals.clamp(min=-max_val, max=max_val)
    q_rtn = v_clamped.to(float8_dtype)
    q_val = q_rtn.float()
    next_up, next_down = _fp8_neighbor_luts_cpu(float8_dtype)
    u_rtn = q_rtn.view(torch.uint8).to(torch.int32)
    u_alt = torch.where(
        v_clamped > q_val,
        next_up[u_rtn],
        torch.where(v_clamped < q_val, next_down[u_rtn], q_rtn.view(torch.uint8)),
    )
    u_out = sr_out.view(torch.uint8)
    assert ((u_out == q_rtn.view(torch.uint8)) | (u_out == u_alt)).all()


def test_fp8_sr_preserves_small_delta_in_expectation():
    torch = pytest.importorskip("torch")
    from xtuner.tools.model_normalize.fp8 import per_block_quant_torch

    # Construct a 128x128 block where all weights start on an exact FP8 grid
    # point (1.0 when scale=1/448 -> 448.0 at [0,0], 16.0 elsewhere) and receive
    # a tiny perturbation (0.1% of weight, far below the 6.25-12.5% e4m3 step).
    base = torch.full((128, 128), 16.0, dtype=torch.float32)
    base[0, 0] = 448.0
    delta = torch.full((128, 128), 0.05, dtype=torch.float32)
    delta[0, 0] = 0.0
    perturbed = base + delta

    rtn_q, rtn_s = per_block_quant_torch(perturbed, block_size=128, rounding="rtn")
    # RTN snaps the entire interior back to 16.0, erasing the delta.
    rtn_interior_mean = (rtn_q.float() * rtn_s)[1:, :].mean().item()
    assert rtn_interior_mean == pytest.approx(16.0, abs=1e-6)

    # SR preserves the small delta in expectation across the matrix.
    sr_q, sr_s = per_block_quant_torch(perturbed, block_size=128, rounding="sr", seed=2026)
    assert torch.equal(sr_s, rtn_s)
    sr_interior_mean = (sr_q.float() * sr_s)[1:, :].mean().item()
    # Expected value is 16.05; over 127*128=16,256 elements std is ~0.0025.
    assert abs(sr_interior_mean - 16.05) < 0.015


def test_fp8_sr_reproducibility_and_3d_support():
    torch = pytest.importorskip("torch")
    from xtuner.tools.model_normalize.fp8 import _sr_tensor_seed, per_block_quant_torch

    assert _sr_tensor_seed("model.layers.0.mlp.up_proj.weight", 0) == _sr_tensor_seed(
        "model.layers.0.mlp.up_proj.weight", 0
    )
    assert _sr_tensor_seed("model.layers.0.mlp.up_proj.weight", 0) != _sr_tensor_seed(
        "model.layers.0.mlp.up_proj.weight", 1
    )

    gen = torch.Generator(device="cpu").manual_seed(7)
    w3d = torch.randn((2, 64, 64), generator=gen, dtype=torch.bfloat16)
    q1, s1 = per_block_quant_torch(w3d, block_size=64, rounding="sr", seed=99)
    q2, s2 = per_block_quant_torch(w3d, block_size=64, rounding="sr", seed=99)
    q3, s3 = per_block_quant_torch(w3d, block_size=64, rounding="sr", seed=100)
    assert torch.equal(q1.view(torch.uint8), q2.view(torch.uint8))
    assert torch.equal(s1, s2)
    assert torch.equal(s1, s3)
    assert not torch.equal(q1.view(torch.uint8), q3.view(torch.uint8))

    with pytest.raises(ValueError, match="Unsupported rounding mode"):
        per_block_quant_torch(w3d, block_size=64, rounding="invalid")


def test_fp8_sr_convert_end_to_end_cuda(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    if not torch.cuda.is_available():
        pytest.skip("FP8 SR convert end-to-end test requires CUDA")
    from safetensors.torch import load_file, save_file

    from xtuner.tools.model_normalize.fp8 import convert

    # Weights starting on an FP8 grid with a small perturbation so RTN snaps
    # them back while SR flips a subset and preserves the delta in expectation.
    base = torch.full((128, 128), 16.0, dtype=torch.bfloat16)
    base[0, 0] = 448.0
    # 0.125 is exact in BF16 at 16.0 (ULP=0.125), while E4M3FN ULP at 16.0 is 2.0.
    delta = torch.full((128, 128), 0.125, dtype=torch.bfloat16)
    delta[0, 0] = 0.0
    weight = base + delta

    source = tmp_path / "source"
    source.mkdir()
    key = "model.language_model.layers.0.mlp.up_proj.weight"
    norm_key = "model.language_model.layers.0.linear_attn.norm.weight"
    tensors = {key: weight, norm_key: torch.ones(128, dtype=torch.float32)}
    save_file(tensors, source / "engine.safetensors")
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "engine.safetensors")})
    )
    (source / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    dtype_map = {key: "F8_E4M3", key + "_scale_inv": "BF16", norm_key: "BF16"}

    out_rtn = tmp_path / "out_rtn"
    out_sr_a = tmp_path / "out_sr_a"
    out_sr_b = tmp_path / "out_sr_b"
    out_sr_c = tmp_path / "out_sr_c"
    for dst, mode, seed in [
        (out_rtn, "rtn", 0),
        (out_sr_a, "sr", 0),
        (out_sr_b, "sr", 0),
        (out_sr_c, "sr", 1),
    ]:
        convert(
            source,
            dst,
            should_quantize=lambda name: name == key,
            max_workers=1,
            scale_compute_dtype=torch.float32,
            dtype_map=dtype_map,
            rounding=mode,
            sr_seed=seed,
        )

    rtn = load_file(out_rtn / "engine.safetensors")
    sr_a = load_file(out_sr_a / "engine.safetensors")
    sr_b = load_file(out_sr_b / "engine.safetensors")
    sr_c = load_file(out_sr_c / "engine.safetensors")

    # Scales and unquantized tensors are identical between RTN and SR.
    assert torch.equal(sr_a[key + "_scale_inv"], rtn[key + "_scale_inv"])
    assert torch.equal(sr_a[norm_key], rtn[norm_key])
    # Same sr_seed reproduces bit-for-bit; different sr_seed differs.
    assert torch.equal(sr_a[key].view(torch.uint8), sr_b[key].view(torch.uint8))
    assert not torch.equal(sr_a[key].view(torch.uint8), sr_c[key].view(torch.uint8))
    # RTN snaps the interior to 16.0; SR preserves the +0.125 delta in expectation.
    scale_f32 = rtn[key + "_scale_inv"].float()
    rtn_mean = (rtn[key].float() * scale_f32)[1:, :].mean().item()
    sr_mean = (sr_a[key].float() * scale_f32)[1:, :].mean().item()
    assert rtn_mean == pytest.approx(16.0, abs=1e-4)
    assert abs(sr_mean - 16.125) < 0.03
