"""``torch.compile`` 配置构建日志、默认编译目标规范化与 Dispatcher TypedDict 编译契约测试。

TestModelDefaultCompileConfig
    test_compile_model  meta 构建下编译配置日志与 model.compile_cfg 一致，compile=False 时不输出编译日志
    test_compile_model_exception  不存在目标、非 maybe_compile 顶层函数及已删除子模块属性在构建时显式抛错
    test_moe_default_compile_cfg_unified_across_ep  MoE 默认编译目标与 EP/ETP 规模无关且 callable 规范化一致
    test_qwen35_moe_default_compile_cfg_handles_gdn_via_resolver  Qwen3.5 MoE 默认编译配置不含 GDN 专属键
    test_pre_8a_compile_alias_and_canonical_module_core_paths  仅保留 moe_decoder_layer.MoEBlock.forward 历史别名
TestDispatcherCompileTypedDicts
    test_naive_dispatcher_compile_result_typeddicts_have_no_optional_keys  默认编译区域内 Dispatcher 结果 TypedDict 无 optional key
"""

from __future__ import annotations

import re
from ast import literal_eval
from unittest.mock import patch

import pytest
import torch

from xtuner._testing.utils import LogCapture
from xtuner.v1.model.core.backbone import MOE_BLOCK_FORWARD, MoE
from xtuner.v1.model.core.runtime_compile import ModuleCompiler
from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config
from xtuner.v1.model.gpt_oss import GptOss21BA3P6Config
from xtuner.v1.model.internvl import InternVL3P5Dense1BConfig
from xtuner.v1.model.qwen3 import Qwen3Dense8BConfig, Qwen3MoE30BA3Config
from xtuner.v1.model.qwen3_5.text_moe import Qwen3_5_VLTextMoE35BA3BConfig
from xtuner.v1.model.qwen3_vl import Qwen3VLMoE30BA3Config
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN
from xtuner.v1.module.decoder_layer.standard_decoder_layer import StandardDecoderLayer
from xtuner.v1.module.dispatcher.agrs import MoEAGRSPostDispatchResult
from xtuner.v1.module.dispatcher.base import (
    NaiveCombineResult,
    NaiveDispatchResult,
    NaivePostDispatchResult,
    NaivePreCombineResult,
    NaivePreDispatchResult,
    PostDispatchResult,
)
from xtuner.v1.module.dispatcher.torch_all2all import TorchAll2AllPostDispatchResult
from xtuner.v1.module.grouped_linear.moe_block import MoEBlock
from xtuner.v1.utils import get_logger


logger = get_logger()

STD_PREFIX = "xtuner.v1.module.decoder_layer.standard_decoder_layer.StandardDecoderLayer"
MOE_FFN_PREFIX = "xtuner.v1.module.decoder_layer.moe_ffn.MoEFFN"


def _build_meta_model(cfg):
    # 外部 CUDA Stream 在纯 CPU 环境替换为空壳以允许 meta 设备构建真实模型。
    with patch("torch.cuda.Stream"), torch.device("meta"):
        return cfg.build()


class TestModelDefaultCompileConfig:
    """模型构建期编译配置与默认编译目标规范化公开行为测试。"""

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
    def test_compile_model(self, model_cfg, compile):
        # 验证模型构建期编译配置日志与 model.compile_cfg 一致，compile=False 时无编译配置日志
        with LogCapture(logger) as cap:
            model = _build_meta_model(model_cfg(compile_cfg=compile))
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
        assert matched_compile_cfg == model.compile_cfg

    def test_compile_model_exception(self):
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
                    compile_cfg={"xtuner.v1.module.decoder_layer.moe_components.MoEBlock.fuck": {}}
                ).build()

    @pytest.mark.parametrize("ep_size,expert_tp_size", [(1, 1), (2, 1), (1, 2), (2, 2)])
    def test_moe_default_compile_cfg_unified_across_ep(self, ep_size, expert_tp_size):
        # 验证 MoE 默认编译配置键为规范目标且在 EP/ETP 规模变化下保持一致，callable 符号规范化结果与字符串键一致
        model = _build_meta_model(Qwen3MoE30BA3Config(ep_size=1, expert_tp_size=1, compile_cfg=False))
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

        symbol_cfg = ModuleCompiler.normalize_compile_cfg(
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
    def test_qwen35_moe_default_compile_cfg_handles_gdn_via_resolver(self, ep_size, expert_tp_size):
        # 验证 Qwen3.5 MoE 默认编译配置不含 GDN 专属项且与基座 MoE 默认配置一致（GDN 由 resolver 自动降级 fullgraph）
        model = _build_meta_model(Qwen3_5_VLTextMoE35BA3BConfig(ep_size=1, expert_tp_size=1, compile_cfg=False))
        model.config = Qwen3_5_VLTextMoE35BA3BConfig(ep_size=ep_size, expert_tp_size=expert_tp_size)
        cfg = model.default_compile_cfg
        assert cfg == MoE.default_compile_cfg.fget(model)
        assert f"{STD_PREFIX}._before_mlp" in cfg
        assert not any("gated_deltanet" in k.lower() for k in cfg)

    def test_pre_8a_compile_alias_and_canonical_module_core_paths(self):
        # 验证仅保留 moe_decoder_layer.MoEBlock.forward 历史别名，其余路径统一走规范 FQN
        assert list(ModuleCompiler.LEGACY_COMPILE_TARGET_ALIASES) == [
            "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward"
        ]
        targets = {
            "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward": MOE_BLOCK_FORWARD,
            f"{STD_PREFIX}._before_mlp": f"{STD_PREFIX}._before_mlp",
            f"{MOE_FFN_PREFIX}.route": f"{MOE_FFN_PREFIX}.route",
        }
        normalized = ModuleCompiler.normalize_compile_cfg({k: {"fullgraph": True} for k in targets})
        for raw_key, canonical_key in targets.items():
            assert normalized[canonical_key] == {"fullgraph": True}, raw_key
            assert raw_key not in normalized or raw_key == canonical_key


class TestDispatcherCompileTypedDicts:
    """Dispatcher 编译边界 TypedDict 可选键契约测试。"""

    def test_naive_dispatcher_compile_result_typeddicts_have_no_optional_keys(self):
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
