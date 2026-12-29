import re
from ast import literal_eval
from unittest.mock import patch

import pytest
import torch

from xtuner._testing.utils import LogCapture
from xtuner.v1.model import (
    DeepSeekV3Config,
    GptOss21BA3P6Config,
    InternVL3P5Dense1BConfig,
    Qwen3Dense8BConfig,
    Qwen3MoE30BA3Config,
    Qwen3VLMoE30BA3Config,
)
from xtuner.v1.model.qwen3_5.text_moe import Qwen3_5_VLTextMoE, Qwen3_5_VLTextMoE35BA3BConfig
from xtuner.v1.model_core.compile_resolver import CompileResolver
from xtuner.v1.model_core.moe import MOE_BLOCK_FORWARD, MoE
from xtuner.v1.module_core.decoder_layer.moe_ffn import MoEFFN
from xtuner.v1.module_core.decoder_layer.standard_decoder_layer import StandardDecoderLayer
from xtuner.v1.module_core.dispatcher.agrs import MoEAGRSPostDispatchResult
from xtuner.v1.module_core.dispatcher.base import (
    NaiveCombineResult,
    NaiveDispatchResult,
    NaivePostDispatchResult,
    NaivePreCombineResult,
    NaivePreDispatchResult,
    PostDispatchResult,
)
from xtuner.v1.module_core.dispatcher.torch_all2all import TorchAll2AllPostDispatchResult
from xtuner.v1.module_core.grouped_linear.moe_block import MoEBlock
from xtuner.v1.utils import get_logger


logger = get_logger()

STD_PREFIX = "xtuner.v1.module_core.decoder_layer.standard_decoder_layer.StandardDecoderLayer"
MOE_FFN_PREFIX = "xtuner.v1.module_core.decoder_layer.moe_ffn.MoEFFN"


@pytest.mark.parametrize(
    "model_cfg",
    [
        Qwen3Dense8BConfig,
        Qwen3MoE30BA3Config,
        Qwen3VLMoE30BA3Config,
        GptOss21BA3P6Config,
        InternVL3P5Dense1BConfig,
        DeepSeekV3Config,
    ],
)
@pytest.mark.parametrize("compile", [None, False])
def test_compile_model(model_cfg, compile):
    # 验证模型构建期编译配置日志与 model.compile_cfg 一致（meta 构建下屏蔽 CUDA Stream 分配以支持纯 CPU 运行）
    with LogCapture(logger) as cap:
        with patch("torch.cuda.Stream"), torch.device("meta"):
            model = model_cfg(compile_cfg=compile).build()
        out = cap.get_output()

    matched = re.findall(r"\s([0-9a-zA-Z_\.]+) with options: (.*)", out)

    if compile == {} or compile is False:
        assert not matched, f"Expected no compile cfg in log, but got: {out}"
        assert model.compile_cfg == {}, f"Expected empty compile cfg, but got: {model.compile_cfg}"
        return

    if not matched:
        raise RuntimeError(f"Cannot find compile cfg in log: {out}")

    matched_compile_cfg = {}

    for key, val in matched:
        matched_compile_cfg[key] = literal_eval(val)

    compile_cfg = model.compile_cfg
    assert matched_compile_cfg == compile_cfg


def test_compile_model_exception():
    # 验证不存在目标、未标 maybe_compile 的顶层函数以及已删除子模块属性在构建时显式抛错
    with pytest.raises(Exception):
        with torch.device("meta"):
            Qwen3Dense8BConfig(compile_cfg={"a.b.c": {}}).build()

    with pytest.raises(Exception):
        with torch.device("meta"):
            Qwen3Dense8BConfig(compile_cfg={"xtuner.v1.loss.utils.sp_split": {}}).build()

    with pytest.raises(Exception):
        with torch.device("meta"):
            Qwen3Dense8BConfig(
                compile_cfg={"xtuner.v1.module_core.decoder_layer.moe_components.MoEBlock.fuck": {}}
            ).build()


@pytest.mark.parametrize("ep_size,expert_tp_size", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_moe_default_compile_cfg_unified_across_ep(ep_size, expert_tp_size):
    # 验证 MoE 默认编译配置键为 canonical module_core 目标（F4 callable 规范化结果），与 EP/ETP 规模无关
    model = object.__new__(MoE)
    model.config = Qwen3MoE30BA3Config(ep_size=ep_size, expert_tp_size=expert_tp_size)
    cfg = model.default_compile_cfg
    for target in (
        f"{STD_PREFIX}._forward_non_moe",
        f"{STD_PREFIX}._before_mlp",
        f"{STD_PREFIX}._after_mlp",
        f"{MOE_FFN_PREFIX}.route",
        f"{MOE_FFN_PREFIX}.shared_experts_forward",
        f"{MOE_FFN_PREFIX}._combine_epilogue",
        MOE_BLOCK_FORWARD,
    ):
        assert cfg.get(target) == {"fullgraph": True}, target

    # 验证直接方法符号（F4 callable）规范化后与字符串键完全一致
    symbol_cfg = CompileResolver.normalize_compile_cfg(
        {
            StandardDecoderLayer._before_mlp: {"fullgraph": True},
            MoEFFN.route: {"fullgraph": True},
            MoEBlock.forward: {"fullgraph": True},
        }
    )
    assert symbol_cfg[f"{STD_PREFIX}._before_mlp"] == {"fullgraph": True}
    assert symbol_cfg[f"{MOE_FFN_PREFIX}.route"] == {"fullgraph": True}
    assert symbol_cfg[MOE_BLOCK_FORWARD] == {"fullgraph": True}


@pytest.mark.parametrize("ep_size,expert_tp_size", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_qwen35_moe_default_compile_cfg_handles_gdn_via_resolver(ep_size, expert_tp_size):
    # 验证 Qwen3.5 MoE 默认编译配置使用 canonical module_core 目标且不含 GDN 专属项（GDN 由 resolver 自动降级）
    model = object.__new__(Qwen3_5_VLTextMoE)
    model.config = Qwen3_5_VLTextMoE35BA3BConfig(ep_size=ep_size, expert_tp_size=expert_tp_size)
    cfg = model.default_compile_cfg
    assert cfg == MoE.default_compile_cfg.fget(model)
    assert f"{STD_PREFIX}._before_mlp" in cfg
    assert not any("gated_deltanet" in k.lower() for k in cfg)


def test_pre_8a_compile_alias_and_canonical_module_core_paths():
    # 验证仅保留 pre-8A 的 moe_decoder_layer.MoEBlock.forward 别名，其余路径统一走 module_core 规范 FQN
    assert list(CompileResolver.LEGACY_COMPILE_TARGET_ALIASES) == [
        "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward"
    ]
    targets = {
        "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward": MOE_BLOCK_FORWARD,
        f"{STD_PREFIX}._before_mlp": f"{STD_PREFIX}._before_mlp",
        f"{MOE_FFN_PREFIX}.route": f"{MOE_FFN_PREFIX}.route",
    }
    normalized = CompileResolver.normalize_compile_cfg({k: {"fullgraph": True} for k in targets})
    for raw_key, canonical_key in targets.items():
        assert normalized[canonical_key] == {"fullgraph": True}, raw_key
        assert raw_key not in normalized or raw_key == canonical_key


def test_naive_dispatcher_compile_result_typeddicts_have_no_optional_keys():
    # 验证默认编译区域内的 Dispatcher 结果 TypedDict 均无 optional key（Dynamo 不支持 optional-key TypedDict）
    assert NaivePreDispatchResult.__optional_keys__ == frozenset()
    assert NaiveDispatchResult.__optional_keys__ == frozenset()
    assert NaivePreCombineResult.__optional_keys__ == frozenset()
    assert NaiveCombineResult.__optional_keys__ == frozenset()
    for result in (
        PostDispatchResult,
        NaivePostDispatchResult,
        TorchAll2AllPostDispatchResult,
        MoEAGRSPostDispatchResult,
    ):
        assert result.__optional_keys__ == frozenset()
