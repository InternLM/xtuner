"""三座视觉塔构造期反锁死与实时 XTUNER_HF_IMPL 切换单元测试（纯 CPU 可运行）。

- TestVisionLiveHFOracle
  - test_init_under_hf_oracle_preserves_production_attn_op
  - test_deepseek_v41_vision_dispatches_live_hf_oracle
  - test_qwen3_vl_vision_dispatches_live_hf_oracle
  - test_glm53_vision_dispatches_live_hf_oracle
- TestDeepseekV41VisionSdpaAndHostMaxSeqlen
  - test_sdpa_uses_per_image_path_and_switches_live_to_oracle
  - test_forward_passes_python_int_max_seqlen_to_attention
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Literal, cast
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.model.deepseek_v41.config import DeepseekV41VisionConfig
from xtuner.v1.model.deepseek_v41.vision import DeepseekV41VisionAttention, _sdpa_per_image
from xtuner.v1.model.glm53.config import Glm53VisionConfig
from xtuner.v1.model.glm53.vision import Glm53VisionAttention
from xtuner.v1.model.qwen3_vl.config import Qwen3VLVisionConfig
from xtuner.v1.model.qwen3_vl.vision import Qwen3VLVisionAttention
from xtuner.v1.ops.attn import TORCH_EAGER_ATTN, AttnOp, AttnOpOutputs, resolve_attn_op


VisionAttention = DeepseekV41VisionAttention | Qwen3VLVisionAttention | Glm53VisionAttention


class _RecordingAttnOp(AttnOp):
    """纯 CPU 内存 AttnOp 替身：区分生产算子与 oracle_op() 的实时分发并记录每次调用。"""

    def __init__(
        self,
        name: str,
        calls: list[str],
        *,
        oracle: _RecordingAttnOp | None = None,
        scale_factor: float = 1.0,
    ) -> None:
        self.name = name
        self._calls = calls
        self._oracle = oracle
        self._scale_factor = scale_factor

    def oracle_op(self) -> AttnOp:
        return self._oracle if self._oracle is not None else self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int | torch.Tensor,
        max_seqlen_k: int | torch.Tensor,
        softmax_scale: float | None = None,
        window_size: tuple[int, int] = (-1, -1),
        dropout_p: float = 0.0,
        causal: bool = True,
        deterministic: bool = False,
        s_aux: torch.Tensor | None = None,
        cu_seqlens_q_cpu: torch.Tensor | None = None,
    ) -> AttnOpOutputs:
        self._calls.append(self.name)
        out = TORCH_EAGER_ATTN(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            window_size=window_size,
            dropout_p=dropout_p,
            causal=causal,
            deterministic=deterministic,
            s_aux=s_aux,
        )
        if self._scale_factor != 1.0:
            out = {**out, "raw_output": out["raw_output"] * self._scale_factor}
        return out


def _tiny_dsv41_cfg(
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention", "sdpa"] = "eager_attention",
) -> DeepseekV41VisionConfig:
    return DeepseekV41VisionConfig(
        num_hidden_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        patch_size=4,
        attn_impl=attn_impl,
        fully_shard=False,
    )


def _tiny_qwen3_vl_cfg(
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention"] = "eager_attention",
) -> Qwen3VLVisionConfig:
    return Qwen3VLVisionConfig(
        in_channels=3,
        depth=1,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
        attn_impl=attn_impl,
        fully_shard=False,
    )


def _tiny_glm53_cfg(
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention"] = "eager_attention",
) -> Glm53VisionConfig:
    return Glm53VisionConfig(
        in_channels=3,
        depth=1,
        hidden_size=32,
        num_heads=4,
        intermediate_size=64,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=2,
        attn_impl=attn_impl,
        fully_shard=False,
    )


def _build_qwen3_vl_cpu(cfg: Qwen3VLVisionConfig):
    stream_ctx = nullcontext() if torch.cuda.is_available() else patch("torch.cuda.Stream", return_value=None)
    with stream_ctx:
        return cfg.build()


class TestVisionLiveHFOracle:
    """三座视觉塔构造期反锁死与前向实时响应 XTUNER_HF_IMPL 的公开行为测试。"""

    @pytest.mark.parametrize("family", ["deepseek_v41", "qwen3_vl", "glm53"])
    def test_init_under_hf_oracle_preserves_production_attn_op(
        self, monkeypatch: pytest.MonkeyPatch, family: str
    ) -> None:
        # 在 XTUNER_HF_IMPL=true 下构造三座视觉塔，构造期仍缓存真实生产 attn_op 而非永久锁死到 eager。
        # 示例:
        #   XTUNER_HF_IMPL=true 时构造 attn_impl="flex_attention" / "flash_attention"
        #   改前: self.attn_impl_func 被烘死为 eager_attention
        #   改后: block.attn.attn_op 分别等于 resolve_attn_op("flex"/"auto", respect_hf_oracle=False)
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        expected_auto = resolve_attn_op("auto", respect_hf_oracle=False)

        expected_flash_flex = False
        if family == "deepseek_v41":
            flex_attn: VisionAttention = cast(
                DeepseekV41VisionAttention, _tiny_dsv41_cfg("flex_attention").build().blocks[0].attn
            )
            flash_attn: VisionAttention = cast(
                DeepseekV41VisionAttention, _tiny_dsv41_cfg("flash_attention").build().blocks[0].attn
            )
        elif family == "qwen3_vl":
            flex_attn = cast(
                Qwen3VLVisionAttention, _build_qwen3_vl_cpu(_tiny_qwen3_vl_cfg("flex_attention")).blocks[0].attn
            )
            flash_cfg = _tiny_qwen3_vl_cfg("flash_attention")
            expected_flash_flex = flash_cfg.attn_impl == "flex_attention"
            flash_attn = cast(Qwen3VLVisionAttention, _build_qwen3_vl_cpu(flash_cfg).blocks[0].attn)
        else:
            flex_attn = cast(Glm53VisionAttention, _tiny_glm53_cfg("flex_attention").build().blocks[0].attn)
            flash_attn = cast(Glm53VisionAttention, _tiny_glm53_cfg("flash_attention").build().blocks[0].attn)

        assert flex_attn.attn_op.name == "flex"
        if expected_flash_flex:
            assert flash_attn.attn_op.name == "flex"
        else:
            assert flash_attn.attn_op is expected_auto

    def test_deepseek_v41_vision_dispatches_live_hf_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # DeepseekV41VisionModel 在构造后动态切换 XTUNER_HF_IMPL=true/false，前向实时切到 oracle_op() 并切回生产后端。
        # 示例:
        #   构造时 XTUNER_HF_IMPL=true -> forward(false) 走 prod -> forward(true) 走 oracle -> forward(false) 回到 prod
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        torch.manual_seed(0)
        tower = _tiny_dsv41_cfg("flex_attention").build().eval()
        calls: list[str] = []
        oracle_op = _RecordingAttnOp("oracle", calls, scale_factor=0.5)
        prod_op = _RecordingAttnOp("prod", calls, oracle=oracle_op, scale_factor=1.0)
        attn = cast(DeepseekV41VisionAttention, tower.blocks[0].attn)
        attn.attn_op = prod_op

        pixel_values = torch.randn(10, 3, 4, 4)
        grid_thw = torch.tensor([[1, 2, 3], [1, 2, 2]], dtype=torch.long)

        with torch.no_grad():
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_prod_1 = tower(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "true")
            out_oracle = tower(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_prod_2 = tower(pixel_values, grid_thw)

        assert calls == ["prod", "oracle", "prod"]
        assert torch.equal(out_prod_1, out_prod_2)
        assert not torch.equal(out_prod_1, out_oracle)

    def test_qwen3_vl_vision_dispatches_live_hf_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Qwen3VLVisionModel 在构造后动态切换 XTUNER_HF_IMPL=true/false，前向实时切到 oracle_op() 并切回生产后端。
        # 示例:
        #   构造时 XTUNER_HF_IMPL=true -> forward(false) 走 prod -> forward(true) 走 oracle -> forward(false) 回到 prod
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        torch.manual_seed(0)
        tower = _build_qwen3_vl_cpu(_tiny_qwen3_vl_cfg("flex_attention")).eval()
        calls: list[str] = []
        oracle_op = _RecordingAttnOp("oracle", calls, scale_factor=0.5)
        prod_op = _RecordingAttnOp("prod", calls, oracle=oracle_op, scale_factor=1.0)
        attn = cast(Qwen3VLVisionAttention, tower.blocks[0].attn)
        attn.attn_op = prod_op

        patch_dim = 3 * 2 * 4 * 4
        pixel_values = torch.randn(16, patch_dim)
        grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)

        with torch.no_grad():
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_prod_1, _ = cast(Any, tower)(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "true")
            out_oracle, _ = cast(Any, tower)(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_prod_2, _ = cast(Any, tower)(pixel_values, grid_thw)

        assert calls == ["prod", "oracle", "prod"]
        assert torch.equal(out_prod_1, out_prod_2)
        assert not torch.equal(out_prod_1, out_oracle)

    def test_glm53_vision_dispatches_live_hf_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Glm53VisionModel 在构造后动态切换 XTUNER_HF_IMPL=true/false，前向实时切到 oracle_op() 并切回生产后端。
        # 示例:
        #   构造时 XTUNER_HF_IMPL=true -> forward(false) 走 prod -> forward(true) 走 oracle -> forward(false) 回到 prod
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        torch.manual_seed(0)
        tower = _tiny_glm53_cfg("flex_attention").build().eval()
        calls: list[str] = []
        oracle_op = _RecordingAttnOp("oracle", calls, scale_factor=0.5)
        prod_op = _RecordingAttnOp("prod", calls, oracle=oracle_op, scale_factor=1.0)
        attn = cast(Glm53VisionAttention, tower.blocks[0].attn)
        attn.attn_op = prod_op

        patch_dim = 3 * 2 * 4 * 4
        pixel_values = torch.randn(16, patch_dim)
        grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)

        with torch.no_grad():
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_prod_1 = cast(Any, tower)(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "true")
            out_oracle = cast(Any, tower)(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_prod_2 = cast(Any, tower)(pixel_values, grid_thw)

        assert calls == ["prod", "oracle", "prod"]
        assert torch.equal(out_prod_1, out_prod_2)
        assert not torch.equal(out_prod_1, out_oracle)


class TestDeepseekV41VisionSdpaAndHostMaxSeqlen:
    """DeepSeek-V4.1 视觉塔 sdpa 逐图路径保留与纯 Python int max_seqlen 契约测试。"""

    def test_sdpa_uses_per_image_path_and_switches_live_to_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # DeepseekV41VisionModel(attn_impl="sdpa") 默认走 _sdpa_per_image，XTUNER_HF_IMPL=true 实时切回 TORCH_EAGER_ATTN 且数值一致。
        # 示例:
        #   XTUNER_HF_IMPL=true 下构造 sdpa 塔 -> false 时走 _sdpa_per_image -> true 时走 oracle(TORCH_EAGER_ATTN) -> false 回到 _sdpa_per_image
        import xtuner.v1.model.deepseek_v41.vision as dsv41_vision_mod

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        torch.manual_seed(0)
        sdpa_tower = _tiny_dsv41_cfg("sdpa").build().eval()
        eager_tower = _tiny_dsv41_cfg("eager_attention").build().eval()
        eager_tower.load_state_dict(sdpa_tower.state_dict())

        sdpa_attn = cast(DeepseekV41VisionAttention, sdpa_tower.blocks[0].attn)
        assert sdpa_attn.attn_impl_func is _sdpa_per_image
        assert sdpa_attn.attn_op is TORCH_EAGER_ATTN
        assert sdpa_attn.attn_op.oracle_op() is TORCH_EAGER_ATTN

        events: list[str] = []
        orig_sdpa = dsv41_vision_mod._sdpa_per_image

        def spy_sdpa(*args, **kwargs):
            events.append("sdpa")
            return orig_sdpa(*args, **kwargs)

        monkeypatch.setattr(dsv41_vision_mod, "_sdpa_per_image", spy_sdpa)
        oracle_spy = _RecordingAttnOp("oracle", events)
        sdpa_attn.attn_op = oracle_spy

        pixel_values = torch.randn(10, 3, 4, 4)
        grid_thw = torch.tensor([[1, 2, 3], [1, 2, 2]], dtype=torch.long)

        with torch.no_grad():
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_sdpa_1 = sdpa_tower(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "true")
            out_oracle = sdpa_tower(pixel_values, grid_thw)
            monkeypatch.setenv("XTUNER_HF_IMPL", "false")
            out_sdpa_2 = sdpa_tower(pixel_values, grid_thw)
            ref_eager = eager_tower(pixel_values, grid_thw)

        assert events == ["sdpa", "oracle", "sdpa"]
        assert torch.equal(out_sdpa_1, out_sdpa_2)
        torch.testing.assert_close(out_sdpa_1, ref_eager, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out_oracle, ref_eager, rtol=0, atol=0)

    @pytest.mark.parametrize("attn_impl", ["eager_attention", "sdpa"])
    def test_forward_passes_python_int_max_seqlen_to_attention(
        self, monkeypatch: pytest.MonkeyPatch, attn_impl: Literal["eager_attention", "sdpa"]
    ) -> None:
        # DeepseekV41VisionModel.forward 传给注意力模块的 max_seqlen 为纯 Python int（非 Tensor），消除主机同步隐患。
        # 示例:
        #   grid_thw=[[1, 2, 3], [1, 4, 4]] -> max_seqlen=16 (type is int，改前为 0-d torch.Tensor)
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        torch.manual_seed(0)
        tower = _tiny_dsv41_cfg(attn_impl).build().eval()
        seen_max_seqlens: list[object] = []

        orig_forward = tower.blocks[0].attn.forward

        def spy_forward(*args, **kwargs):
            seen_max_seqlens.append(args[-1])
            return orig_forward(*args, **kwargs)

        monkeypatch.setattr(tower.blocks[0].attn, "forward", spy_forward)

        pixel_values = torch.randn(22, 3, 4, 4)
        grid_thw = torch.tensor([[1, 2, 3], [1, 4, 4]], dtype=torch.long)
        with torch.no_grad():
            tower(pixel_values, grid_thw)

        assert len(seen_max_seqlens) == 1
        assert type(seen_max_seqlens[0]) is int
        assert seen_max_seqlens[0] == 16
