# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 MoE compile regions ``dynamic=True`` behavior tests.

- TestCompileCfgContract
  - test_all_six_targets_are_fullgraph_and_dynamic
  - test_compile_cfg_json_round_trip_via_config
  - test_module_compiler_resolve_uses_dynamic_default
  - test_module_compiler_cache_isolates_dynamic_option
- TestMoERegionsCompileDynamic
  - test_moe_block_dynamic_eliminates_recompiles_and_matches_eager
  - test_moe_mlp_dynamic_eliminates_recompiles_and_matches_eager
  - test_combine_epilogue_dynamic_eliminates_recompiles_and_matches_eager
  - test_moe_block_mark_dynamic_edge_token_counts_match_eager
  - test_moe_ffn_public_forward_dynamic_matches_eager
- TestDeepseekV41EndToEndCompileDynamic
  - test_tiny_model_varying_packed_rows_recompile_and_parity
"""

import copy
import json
import logging

import pytest
import torch
from tokenizers import Tokenizer, models
from torch._dynamo.utils import counters
from torch.nn import functional as F

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.runtime_compile import (
    ModuleCompiler,
    apply_activation_checkpointing,
    clean_checkpoint_fqn,
    clear_compiled_method_cache,
    unwrap_checkpoint,
)
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, compressed_token_map
from xtuner.v1.model.deepseek_v41.text import DEEPSEEK_V41_COMPILE_CFG
from xtuner.v1.module.decoder_layer.moe_components import MoEActFnConfig, MoEMLP
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN, MoEFFNConfig
from xtuner.v1.module.grouped_linear.moe_block import MoEBlock


MOE_BLOCK_KEY = "xtuner.v1.module.grouped_linear.moe_block.MoEBlock.forward"
MOE_MLP_KEY = "xtuner.v1.module.decoder_layer.moe_components.MoEMLP.forward"
EPILOGUE_KEY = "xtuner.v1.module.decoder_layer.moe_ffn.MoEFFN._combine_epilogue"

EXPECTED_TARGETS = {
    MOE_BLOCK_KEY,
    MOE_MLP_KEY,
    EPILOGUE_KEY,
    "xtuner.v1.module.residual.hyper_connection.hc_collapse",
    "xtuner.v1.model.deepseek_v41.engram._engram_gate",
    "xtuner.v1.model.deepseek_v41.csa2.compressor.CSA2Compressor.pool",
}

MOE_TARGETS = {MOE_BLOCK_KEY, MOE_MLP_KEY, EPILOGUE_KEY}

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="production MoE kernels require CUDA")


def _reset_compile_state() -> None:
    torch._dynamo.reset()
    counters.clear()
    clear_compiled_method_cache()
    torch._logging.set_logs(recompiles=False)


@pytest.fixture(autouse=True)
def _clean_compile_state():
    _reset_compile_state()
    try:
        yield
    finally:
        _reset_compile_state()


class _RecompileLogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == "torch._dynamo.guards.__recompiles":
            self.messages.append(record.getMessage())


def _fill_params(module: torch.nn.Module, seed: int, scale: float = 0.05) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            sample = torch.randn(param.shape, generator=generator, dtype=torch.float32) * scale
            param.copy_(sample.to(device=param.device, dtype=param.dtype))
    return copy.deepcopy(module.state_dict())


def _total_grad_norm(grads: list[torch.Tensor | None]) -> float:
    return sum(float(g.detach().double().square().sum()) for g in grads if g is not None) ** 0.5


def _assert_tensors_close(actual: torch.Tensor, expected: torch.Tensor, *, exact: bool) -> None:
    assert actual.shape == expected.shape
    assert bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
    if exact:
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected)


def _assert_step_parity(
    run_a: dict, run_b: dict, i: int, *, exact: bool, require_pos_norm: bool = True
) -> None:
    # run_b 作为参考基准；比较前先断言参考梯度范数 > 0
    ref_grads_b = list(run_b["grads"][i]["params"].values()) + list(run_b["grads"][i]["inputs"].values())
    if require_pos_norm:
        assert _total_grad_norm(ref_grads_b) > 0, f"reference grad norm must be > 0 at step {i}"
    _assert_tensors_close(run_a["outs"][i], run_b["outs"][i], exact=exact)
    assert set(run_a["grads"][i]["params"]) == set(run_b["grads"][i]["params"])
    for name, gb in run_b["grads"][i]["params"].items():
        ga = run_a["grads"][i]["params"][name]
        if ga is None or gb is None:
            assert ga is gb, f"param grad None mismatch at step {i}, {name}"
        else:
            _assert_tensors_close(ga, gb, exact=exact)
    for key, gb in run_b["grads"][i]["inputs"].items():
        ga = run_a["grads"][i]["inputs"][key]
        if ga is None or gb is None:
            assert ga is gb, f"input grad None mismatch at step {i}, input {key}"
        else:
            _assert_tensors_close(ga, gb, exact=exact)


def _run_steps_with_metrics(module, steps_inputs, step_fn, pre_step=None) -> dict:
    outs, grads, ug_history, rlog_history = [], [], [], []
    capture = _RecompileLogCapture()
    logging.getLogger("torch._dynamo").addHandler(capture)
    torch._logging.set_logs(recompiles=True)
    try:
        for i, cpu_inputs in enumerate(steps_inputs):
            module.zero_grad(set_to_none=True)
            inputs = [
                (t.to("cuda").detach().clone().requires_grad_(t.is_floating_point()) if t is not None else None)
                for t in cpu_inputs
            ]
            if pre_step is not None:
                pre_step(inputs, i)
            cursor = len(capture.messages)
            out, loss = step_fn(module, inputs)
            loss.backward()
            torch.cuda.synchronize("cuda")
            ug_history.append(int(counters["stats"]["unique_graphs"]))
            rlog_history.append(capture.messages[cursor:])
            outs.append(out.detach().cpu().clone())
            grads.append(
                {
                    "params": {
                        n: (p.grad.detach().cpu().clone() if p.grad is not None else None)
                        for n, p in module.named_parameters()
                    },
                    "inputs": {
                        j: (t.grad.detach().cpu().clone() if t is not None and t.grad is not None else None)
                        for j, t in enumerate(inputs)
                    },
                }
            )
    finally:
        logging.getLogger("torch._dynamo").removeHandler(capture)
        torch._logging.set_logs(recompiles=False)
    return {"outs": outs, "grads": grads, "ug": ug_history, "rlogs": rlog_history}


def _moe_block_inputs() -> list[tuple[torch.Tensor, ...]]:
    tpe_rows = [
        [32, 28, 30, 34, 26, 31, 29, 33],
        [320, 15, 80, 7, 140, 25, 60, 30],
        [50, 0, 70, 0, 20, 15, 0, 45],
        [64, 64, 64, 64, 64, 64, 64, 64],
        [1, 1, 900, 1, 1, 1, 1, 1],
        [0, 512, 0, 256, 17, 0, 33, 9],
        [256, 256, 128, 128, 64, 64, 64, 65],
        [12, 400, 8, 96, 20, 4, 56, 14],
    ]
    generator = torch.Generator().manual_seed(2026)
    steps = []
    for row in tpe_rows:
        total = sum(row)
        x = (torch.randn(total, 128, generator=generator) * 0.5).to(torch.bfloat16)
        weights = (torch.rand(total, generator=generator) * 0.8 + 0.1).float()
        steps.append((x, torch.tensor(row, dtype=torch.int64), weights))
    return steps


class TestCompileCfgContract:
    """DEEPSEEK_V41_COMPILE_CFG 默认编译契约与配置序列化行为测试。"""

    def test_all_six_targets_are_fullgraph_and_dynamic(self):
        # 默认 6 个编译目标全部声明 fullgraph=True 且 dynamic=True，无 dynamic=None 的 MoE 残留
        # 示例:
        #   DEEPSEEK_V41_COMPILE_CFG[MoEBlock.forward] 改前为 {"fullgraph": True}
        #   改后为 {"fullgraph": True, "dynamic": True}，6 个目标一致
        assert set(DEEPSEEK_V41_COMPILE_CFG) == EXPECTED_TARGETS
        for target in EXPECTED_TARGETS:
            option = DEEPSEEK_V41_COMPILE_CFG[target]
            assert option.get("fullgraph") is True, target
            assert option.get("dynamic") is True, target

    def test_compile_cfg_json_round_trip_via_config(self):
        # compile_cfg 经 model_dump(mode="json")、json.dumps/loads 与 DeepseekV41Config 还原后契约不变
        # 示例:
        #   cfg = DeepseekV41Config(compile_cfg=DEEPSEEK_V41_COMPILE_CFG)
        #   restored.compile_cfg == cfg.compile_cfg 且 6 个目标 dynamic=True
        cfg = DeepseekV41Config(compile_cfg=DEEPSEEK_V41_COMPILE_CFG)
        payload = json.loads(json.dumps(cfg.model_dump(mode="json", include={"compile_cfg"})))
        restored = DeepseekV41Config(**payload)
        assert restored.compile_cfg == DEEPSEEK_V41_COMPILE_CFG
        assert all(option.get("dynamic") is True for option in restored.compile_cfg.values())

        cfg_true = DeepseekV41Config(compile_cfg=True)
        restored_true = DeepseekV41Config(
            **json.loads(json.dumps(cfg_true.model_dump(mode="json", include={"compile_cfg"})))
        )
        assert restored_true.compile_cfg is True

    def test_module_compiler_resolve_uses_dynamic_default(self):
        # ModuleCompiler.resolve 在 compile_cfg=True/None 时返回全 dynamic=True 默认表，False 时关闭
        default_cfg = DEEPSEEK_V41_COMPILE_CFG
        for flag in (True, None):
            resolved = ModuleCompiler.resolve(DeepseekV41Config(compile_cfg=flag), default_cfg)
            assert resolved == default_cfg
            assert all(option.get("dynamic") is True for option in resolved.values())
        assert ModuleCompiler.resolve(DeepseekV41Config(compile_cfg=False), default_cfg) == {}

    def test_module_compiler_cache_isolates_dynamic_option(self):
        # ModuleCompiler 对同一目标分别传 dynamic=None 与 dynamic=True 时绑定不同 compiled 方法对象（缓存键含 dynamic）
        # 示例:
        #   m_static 用 {"fullgraph": True}、m_dynamic 用 {"fullgraph": True, "dynamic": True} 编译 MoEBlock.forward
        #   两者均绑定可编译调用，但底层 compiled __func__ 对象互不相同
        def make_block():
            return MoEBlock(
                hidden_size=16,
                moe_intermediate_size=32,
                n_routed_experts=4,
                moe_act_fn_cfg=MoEActFnConfig(act_type="swiglu"),
                device="cpu",
            )

        m_static = make_block()
        m_dynamic = make_block()
        m_static_same = make_block()
        ModuleCompiler().apply(m_static, {MoEBlock.forward: {"fullgraph": True}})
        ModuleCompiler().apply(m_dynamic, {MoEBlock.forward: {"fullgraph": True, "dynamic": True}})
        ModuleCompiler().apply(m_static_same, {MoEBlock.forward: {"fullgraph": True}})

        assert hasattr(m_static.forward, "get_compiler_config")
        assert hasattr(m_dynamic.forward, "get_compiler_config")
        assert m_static.forward.__func__ is not m_dynamic.forward.__func__
        assert m_static.forward.__func__ is m_static_same.forward.__func__


@pytest.mark.gpu
@requires_cuda
class TestMoERegionsCompileDynamic:
    """3 个 MoE 编译区在真实 CUDA 路径下 dynamic=True 的重编译消除与前反向数值一致性。"""

    @pytest.mark.parametrize(
        ("act_cfg", "pass_weights"),
        [
            (MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0), True),
            (MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0), False),
            (MoEActFnConfig(act_type="swiglu"), True),
            (MoEActFnConfig(act_type="swiglu"), False),
        ],
    )
    def test_moe_block_dynamic_eliminates_recompiles_and_matches_eager(self, act_cfg, pass_weights):
        # MoEBlock 在 8 组变长、含零专家与极不均衡 tokens_per_expert 下零重编译，且数值与对照基准一致
        # 示例:
        #   tokens_per_expert 行和从 243 变到 677..1025（含零专家与 [1,1,900,...] 极不均衡）
        #   before(dynamic=None) 在第 2 步重编译；after(dynamic=True) 8 步保持 unique_graphs==[1]*8 且 0 重编译日志
        steps_inputs = _moe_block_inputs()

        def make_block():
            return MoEBlock(
                hidden_size=128,
                moe_intermediate_size=256,
                n_routed_experts=8,
                moe_act_fn_cfg=act_cfg,
                device="cuda",
            )

        def block_step(mod, inputs):
            x, tpe, w = inputs
            out = mod(x, tpe, decoding=False, permuted_weights=w if pass_weights else None)
            return out, (out.float() ** 2).sum() / out.shape[-1]

        _reset_compile_state()
        eager_block = make_block().to(device="cuda", dtype=torch.bfloat16)
        state = _fill_params(eager_block, seed=101)
        eager_res = _run_steps_with_metrics(eager_block, steps_inputs, block_step)

        _reset_compile_state()
        before_block = make_block().to(device="cuda", dtype=torch.bfloat16)
        before_block.load_state_dict(copy.deepcopy(state))
        ModuleCompiler().apply(before_block, {MoEBlock.forward: {"fullgraph": True}})
        assert hasattr(before_block.forward, "get_compiler_config")
        before_res = _run_steps_with_metrics(before_block, steps_inputs, block_step)

        _reset_compile_state()
        dyn_block = make_block().to(device="cuda", dtype=torch.bfloat16)
        dyn_block.load_state_dict(copy.deepcopy(state))
        ModuleCompiler().apply(dyn_block, {MoEBlock.forward: DEEPSEEK_V41_COMPILE_CFG[MOE_BLOCK_KEY]})
        assert hasattr(dyn_block.forward, "get_compiler_config")
        after_res = _run_steps_with_metrics(dyn_block, steps_inputs, block_step)

        # PyTorch 2.9.1 经 C++ ConvertFrameBox 编译不递增 counters["frames"]["total"]，故用 unique_graphs 与重编译日志实证
        assert before_res["ug"][-1] >= 2
        assert sum(len(r) for r in before_res["rlogs"][1:]) >= 1
        assert after_res["ug"] == [1] * len(steps_inputs), after_res["ug"]
        assert sum(len(r) for r in after_res["rlogs"]) == 0

        for i in range(len(steps_inputs)):
            if pass_weights:
                assert after_res["grads"][i]["inputs"][2] is not None
                assert before_res["grads"][i]["inputs"][2] is not None
                assert eager_res["grads"][i]["inputs"][2] is not None
            # after 与 before 前反向逐 bit 零容差一致
            _assert_step_parity(after_res, before_res, i, exact=True)
            # DeepSeek-V4.1 生产 clamped_swiglu_fp32 路径与 eager 也逐 bit 零容差一致
            if act_cfg.takes_router_weights:
                _assert_step_parity(after_res, eager_res, i, exact=True)

    @pytest.mark.parametrize(
        ("hidden_act", "swiglu_limit", "act_in_fp32"),
        [("silu", 10.0, True), ("swiglu", None, False)],
    )
    def test_moe_mlp_dynamic_eliminates_recompiles_and_matches_eager(
        self, hidden_act, swiglu_limit, act_in_fp32
    ):
        # MoEMLP 在变 S_aligned（含非 64 倍数序列长）下 dynamic=True 零重编译且数值与对照基准一致
        # 示例:
        #   x 形状 [1, S_aligned, 128]，S_aligned 取 256/389/208/517/320/645/128/773
        #   after 8 步 unique_graphs==[1]*8 且 0 重编译日志；clamped_swiglu_fp32 与 eager 逐 bit 一致
        s_vals = [256, 389, 208, 517, 320, 645, 128, 773]
        generator = torch.Generator().manual_seed(303)
        steps_inputs = [((torch.randn(1, s, 128, generator=generator) * 0.5).to(torch.bfloat16),) for s in s_vals]

        def make_mlp():
            return MoEMLP(
                hidden_size=128,
                n_shared_experts=1,
                moe_intermediate_size=256,
                hidden_act=hidden_act,
                swiglu_limit=swiglu_limit,
                act_in_fp32=act_in_fp32,
            )

        def mlp_step(mod, inputs):
            out = mod(inputs[0])
            return out, (out.float() ** 2).mean()

        _reset_compile_state()
        eager_mlp = make_mlp().to(device="cuda", dtype=torch.bfloat16)
        state = _fill_params(eager_mlp, seed=303)
        eager_res = _run_steps_with_metrics(eager_mlp, steps_inputs, mlp_step)

        _reset_compile_state()
        before_mlp = make_mlp().to(device="cuda", dtype=torch.bfloat16)
        before_mlp.load_state_dict(copy.deepcopy(state))
        ModuleCompiler().apply(before_mlp, {MoEMLP.forward: {"fullgraph": True}})
        assert hasattr(before_mlp.forward, "get_compiler_config")
        before_res = _run_steps_with_metrics(before_mlp, steps_inputs, mlp_step)

        _reset_compile_state()
        dyn_mlp = make_mlp().to(device="cuda", dtype=torch.bfloat16)
        dyn_mlp.load_state_dict(copy.deepcopy(state))
        ModuleCompiler().apply(dyn_mlp, {MoEMLP.forward: DEEPSEEK_V41_COMPILE_CFG[MOE_MLP_KEY]})
        assert hasattr(dyn_mlp.forward, "get_compiler_config")
        after_res = _run_steps_with_metrics(dyn_mlp, steps_inputs, mlp_step)

        assert before_res["ug"][-1] >= 2
        assert sum(len(r) for r in before_res["rlogs"][1:]) >= 1
        assert after_res["ug"] == [1] * len(steps_inputs), after_res["ug"]
        assert sum(len(r) for r in after_res["rlogs"]) == 0

        for i in range(len(steps_inputs)):
            _assert_step_parity(after_res, before_res, i, exact=True)
            if swiglu_limit is not None and act_in_fp32:
                _assert_step_parity(after_res, eager_res, i, exact=True)

    @pytest.mark.parametrize(
        ("use_shared", "hidden_factor", "dtype"),
        [
            (True, 1.5, torch.bfloat16),
            (True, 1.0, torch.bfloat16),
            (False, 2.0, torch.bfloat16),
            (True, 1.5, torch.float32),
        ],
    )
    def test_combine_epilogue_dynamic_eliminates_recompiles_and_matches_eager(
        self, use_shared, hidden_factor, dtype
    ):
        # MoEFFN._combine_epilogue 在变 S_aligned 下对 shared/无 shared 与不同 hidden_factor 均零重编译且数值一致
        # 示例:
        #   routed/shared 形状 [1, S, 128]，hidden_factor=1.5 时计算 (routed + shared) * 1.5
        #   after 8 步 unique_graphs==[1]*8 且 0 重编译日志，与 before 逐 bit 一致、默认 assert_close 对 eager 一致
        s_vals = [256, 389, 208, 517, 320, 645, 128, 773]
        generator = torch.Generator().manual_seed(404)
        steps_inputs = []
        for s in s_vals:
            r = (torch.randn(1, s, 128, generator=generator) * 0.5).to(dtype)
            sh = (torch.randn(1, s, 128, generator=generator) * 0.5).to(dtype) if use_shared else None
            steps_inputs.append((r, sh))

        def make_ffn():
            return MoEFFNConfig(
                hidden_size=128,
                moe_intermediate_size=256,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_shared_experts=1,
                hidden_factor=hidden_factor,
            ).build()

        def epi_step(mod, inputs):
            out = mod._combine_epilogue(inputs[0], inputs[1])
            return out, (out.float() ** 2).mean()

        _reset_compile_state()
        eager_ffn = make_ffn()
        eager_res = _run_steps_with_metrics(eager_ffn, steps_inputs, epi_step)

        _reset_compile_state()
        before_ffn = make_ffn()
        ModuleCompiler().apply(before_ffn, {MoEFFN._combine_epilogue: {"fullgraph": True}})
        assert hasattr(before_ffn._combine_epilogue, "get_compiler_config")
        before_res = _run_steps_with_metrics(before_ffn, steps_inputs, epi_step)

        _reset_compile_state()
        dyn_ffn = make_ffn()
        ModuleCompiler().apply(dyn_ffn, {MoEFFN._combine_epilogue: DEEPSEEK_V41_COMPILE_CFG[EPILOGUE_KEY]})
        assert hasattr(dyn_ffn._combine_epilogue, "get_compiler_config")
        after_res = _run_steps_with_metrics(dyn_ffn, steps_inputs, epi_step)

        assert before_res["ug"][-1] >= 2
        assert sum(len(r) for r in before_res["rlogs"][1:]) >= 1
        assert after_res["ug"] == [1] * len(steps_inputs), after_res["ug"]
        assert sum(len(r) for r in after_res["rlogs"]) == 0

        for i in range(len(steps_inputs)):
            _assert_step_parity(after_res, before_res, i, exact=True)
            _assert_step_parity(after_res, eager_res, i, exact=False)

    def test_moe_block_mark_dynamic_edge_token_counts_match_eager(self):
        # 输入已带 maybe_mark_dynamic 时 dynamic=True 与弱动态标记兼容，覆盖 M=0、M=1、重复 M 无冲突且图数有界
        # 示例:
        #   M 序列 [1, 0, 2, 63, 1, 513, 0, 17]：M=0 输出形状 (0, 128) 且反向成功，M>=2 各步共用动态图
        #   unique_graphs 终值 <= 3（M=0 / M=1 / M>=2 三类分支），m>0 步先验参考梯度范数 > 0 再逐 bit 比较
        m_values = [1, 0, 2, 63, 1, 513, 0, 17]
        generator = torch.Generator().manual_seed(505)
        steps_inputs = []
        for m in m_values:
            x = (torch.randn(m, 128, generator=generator) * 0.5).to(torch.bfloat16)
            w = (torch.rand(m, generator=generator) * 0.8 + 0.1).float()
            tpe = torch.zeros(8, dtype=torch.int64)
            if m > 0:
                base = m // 8
                tpe += base
                tpe[0] += m - base * 8
            steps_inputs.append((x, tpe, w))

        def pre_md(inputs, _i):
            torch._dynamo.maybe_mark_dynamic(inputs[0], 0)
            torch._dynamo.maybe_mark_dynamic(inputs[2], 0)

        def md_step(mod, inputs):
            out = mod(inputs[0], inputs[1], decoding=False, permuted_weights=inputs[2])
            return out, (out.float() ** 2).sum()

        def make_block():
            return MoEBlock(
                hidden_size=128,
                moe_intermediate_size=256,
                n_routed_experts=8,
                moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
                device="cuda",
            ).to(device="cuda", dtype=torch.bfloat16)

        _reset_compile_state()
        eager_block = make_block()
        state = _fill_params(eager_block, seed=505)
        eager_res = _run_steps_with_metrics(eager_block, steps_inputs, md_step, pre_step=pre_md)

        _reset_compile_state()
        dyn_block = make_block()
        dyn_block.load_state_dict(copy.deepcopy(state))
        ModuleCompiler().apply(dyn_block, {MoEBlock.forward: DEEPSEEK_V41_COMPILE_CFG[MOE_BLOCK_KEY]})
        assert hasattr(dyn_block.forward, "get_compiler_config")
        dyn_res = _run_steps_with_metrics(dyn_block, steps_inputs, md_step, pre_step=pre_md)

        assert 1 <= dyn_res["ug"][-1] <= 3, dyn_res["ug"]
        for i, m in enumerate(m_values):
            assert dyn_res["outs"][i].shape == (m, 128)
            _assert_step_parity(dyn_res, eager_res, i, exact=True, require_pos_norm=(m > 0))

    def test_moe_ffn_public_forward_dynamic_matches_eager(self):
        # 直接经公开 MoEFFN.forward 与 DEEPSEEK_V41_COMPILE_CFG 编译 3 区，变序列长与 S=1 下无冲突且与 eager 一致
        # 示例:
        #   ffn_input 形状 [1, S, 128]，前 2 步 S=[32, 1] 触发 0/1 特化后，后续 S=[57, 96, 2, 129]（均 >=2）零新增图
        #   首步后 unique_graphs >= 3（3 区真实编译），输出与全部可训练参数梯度默认 assert_close 对齐 eager
        s_vals = [32, 1, 57, 96, 2, 129]
        generator = torch.Generator().manual_seed(606)
        steps_inputs = [((torch.randn(1, s, 128, generator=generator) * 0.5).to(torch.bfloat16),) for s in s_vals]
        moe_cfg = {k: DEEPSEEK_V41_COMPILE_CFG[k] for k in MOE_TARGETS}

        def make_ffn():
            cfg = MoEFFNConfig(
                hidden_size=128,
                moe_intermediate_size=256,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_shared_experts=1,
                swiglu_limit=10.0,
                act_in_fp32=True,
                router_weight_in_activation=True,
                moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
                hidden_factor=1.5,
            )
            return cfg.build().to(device="cuda", dtype=torch.bfloat16)

        def ffn_step(mod, inputs):
            out, _rr = mod(inputs[0], None)
            return out, (out.float() ** 2).mean()

        _reset_compile_state()
        eager_ffn = make_ffn()
        state = _fill_params(eager_ffn, seed=606)
        eager_res = _run_steps_with_metrics(eager_ffn, steps_inputs, ffn_step)

        _reset_compile_state()
        dyn_ffn = make_ffn()
        dyn_ffn.load_state_dict(copy.deepcopy(state))
        ModuleCompiler().apply(dyn_ffn, moe_cfg)
        assert hasattr(dyn_ffn.experts.forward, "get_compiler_config")
        assert hasattr(dyn_ffn.shared_experts.forward, "get_compiler_config")
        assert hasattr(dyn_ffn._combine_epilogue, "get_compiler_config")
        dyn_res = _run_steps_with_metrics(dyn_ffn, steps_inputs, ffn_step)

        ug_after_01 = dyn_res["ug"][1]
        assert ug_after_01 >= 3, dyn_res["ug"]
        assert all(ug == ug_after_01 for ug in dyn_res["ug"][2:]), dyn_res["ug"]
        assert all(len(r) == 0 for r in dyn_res["rlogs"][2:])

        for i in range(len(steps_inputs)):
            _assert_step_parity(dyn_res, eager_res, i, exact=False)


TINY_ATTENTION = {
    "num_attention_heads": 2,
    "head_dim": 8,
    "qk_rope_head_dim": 4,
    "q_lora_rank": 8,
    "o_lora_rank": 8,
    "o_groups": 1,
    "sliding_window": 128,
    "rms_norm_eps": 1e-20,
    "rope_theta": 10000.0,
    "rope_scaling": DEFAULT_ROPE_SCALING,
    "compress_ratios": [0, 0, 2, 2, 1, 1],
    "compress_rope_theta": 160000.0,
    "kv_source_layer_ids": [2, 4],
    "index_source_layer_ids": [2, 4, 5],
    "index_n_heads": 2,
    "index_head_dim": 8,
    "index_topk": 2,
    "candidate_source_layer_id": 4,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 2,
}

TINY_TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def _tiny_engram_config() -> EngramConfig:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TINY_TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )
    return EngramConfig(
        layer_ids=[1],
        num_embeddings=[113],
        max_ngram_size=4,
        vocab_size=11,
        n_heads=2,
        head_dim=4,
        pad_token_id=2,
        compressed_vocab_size=6,
        token_map=list(compressed_token_map(tokenizer)[0]),
    )


def _cast_like_fsdp(model: torch.nn.Module) -> None:
    pinned = set()
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        pinned.update(prefix + name for name in getattr(module, "fp32_param_names", ()))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in pinned:
                param.data = param.data.to(torch.bfloat16)


@pytest.mark.gpu
@requires_cuda
class TestDeepseekV41EndToEndCompileDynamic:
    """DeepSeek-V4.1 整模型 compile_cfg=True + AC 在变长打包输入下的端到端行为。"""

    def test_tiny_model_varying_packed_rows_recompile_and_parity(self):
        # compile_cfg=True（含 CSA2/SinglePassHC/Engram/clamped_swiglu_fp32+RWA/AC）变打包文档步下与 BEFORE 逐 bit 一致
        # 示例:
        #   8 步打包文档数在 1..4 间变化、文档长 2..19、尾填充 0..5，输入 token 数随之变化
        #   after 首步 unique_graphs >= 6，第 2–8 步 3 个 MoE 目标零重编译且 unique_graphs 不再增长，loss/梯度与 before 逐 bit 一致
        pack_specs = [
            ((7, 5, 3), 1),
            ((12, 4), 0),
            ((5, 5, 5, 5), 3),
            ((19, 2), 2),
            ((4, 11, 6), 4),
            ((9, 9), 1),
            ((3, 17, 4, 2), 5),
            ((15, 6), 0),
        ]
        cpu_ctxs = []
        for seed, (lengths, padding) in enumerate(pack_specs, start=100):
            generator = torch.Generator().manual_seed(seed)
            total = sum(lengths) + padding
            ids = torch.randint(3, 9, (1, total), generator=generator, dtype=torch.long)
            segments = [*lengths[:-1], lengths[-1] + padding] if padding else list(lengths)
            cu = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
            cpu_ctxs.append(
                SequenceContext(
                    input_ids=ids,
                    cu_seq_lens_q=cu,
                    cu_seq_lens_k=cu,
                    cu_seq_lens_q_cpu=cu,
                    max_length_q=max(segments),
                    max_length_k=max(segments),
                    num_padding=padding,
                    device="cpu",
                )
            )

        before_cfg = {
            MOE_BLOCK_KEY: {"fullgraph": True},
            MOE_MLP_KEY: {"fullgraph": True},
            EPILOGUE_KEY: {"fullgraph": True},
            "xtuner.v1.module.residual.hyper_connection.hc_collapse": {"fullgraph": True, "dynamic": True},
            "xtuner.v1.model.deepseek_v41.engram._engram_gate": {"fullgraph": True, "dynamic": True},
            "xtuner.v1.model.deepseek_v41.csa2.compressor.CSA2Compressor.pool": {"fullgraph": True, "dynamic": True},
        }

        def make_model(compile_cfg):
            cfg = DeepseekV41Config(
                vocab_size=9,
                max_position_embeddings=128,
                pad_token_id=2,
                eos_token_id=1,
                num_hidden_layers=6,
                hidden_size=16,
                intermediate_size=16,
                moe_intermediate_size=16,
                rms_norm_eps=1e-20,
                attention=CSA2Config(**TINY_ATTENTION),
                n_routed_experts=4,
                n_shared_experts=1,
                num_experts_per_tok=2,
                engram=_tiny_engram_config(),
                compile_cfg=compile_cfg,
            )
            model = cfg.build().to("cuda")
            model.init_weights()
            _cast_like_fsdp(model)
            model.train()
            for key in list(model.layers.keys()):
                model.layers[key] = apply_activation_checkpointing(model.layers[key])
                model.layers[key] = ModuleCompiler.wrap_checkpoint_wrapper_for_compile(
                    model.layers[key], bool(model.compile_cfg)
                )
            return model

        _reset_compile_state()
        torch.manual_seed(4242)
        proto = make_model(compile_cfg=False)
        ref_state = copy.deepcopy(proto.state_dict())
        del proto
        _reset_compile_state()

        def run_steps(model):
            losses, logits_list, grads_list, ug_history, recompiles_per_step = [], [], [], [], []
            capture = _RecompileLogCapture()
            logging.getLogger("torch._dynamo").addHandler(capture)
            torch._logging.set_logs(recompiles=True)
            try:
                for cpu_ctx in cpu_ctxs:
                    model.zero_grad(set_to_none=True)
                    ctx = cpu_ctx.to("cuda")
                    cursor = len(capture.messages)
                    out = model(ctx, None)
                    real = ctx.mask[0]
                    target = torch.where(real[1:] & real[:-1], ctx.input_ids[0, 1:], -100)
                    target = torch.cat((target, torch.full((1,), -100, dtype=torch.long, device="cuda")))
                    n_real = int((target != -100).sum().item())
                    loss = F.cross_entropy(
                        out.logits.reshape(-1, out.logits.size(-1)).float(),
                        target,
                        ignore_index=-100,
                        reduction="sum",
                    ) / max(n_real, 1)
                    loss.backward()
                    torch.cuda.synchronize("cuda")
                    for n, p in model.named_parameters():
                        if not p.requires_grad:
                            assert p.grad is None, f"frozen parameter unexpectedly got grad: {n}"
                    ug_history.append(int(counters["stats"]["unique_graphs"]))
                    recompiles_per_step.append(capture.messages[cursor:])
                    losses.append(loss.detach().cpu().clone())
                    logits_list.append(out.logits.detach().cpu().clone())
                    grads_list.append(
                        {
                            clean_checkpoint_fqn(n): p.grad.detach().cpu().clone()
                            for n, p in model.named_parameters()
                            if p.requires_grad and p.grad is not None
                        }
                    )
            finally:
                logging.getLogger("torch._dynamo").removeHandler(capture)
                torch._logging.set_logs(recompiles=False)
            return losses, logits_list, grads_list, ug_history, recompiles_per_step

        _reset_compile_state()
        eager_model = make_model(compile_cfg=False)
        eager_model.load_state_dict(copy.deepcopy(ref_state))
        ref_losses, ref_logits, ref_grads, _, _ = run_steps(eager_model)

        _reset_compile_state()
        before_model = make_model(compile_cfg=before_cfg)
        before_model.load_state_dict(copy.deepcopy(ref_state))
        before_losses, before_logits, before_grads, before_ug, before_recompiles = run_steps(before_model)

        _reset_compile_state()
        dyn_model = make_model(compile_cfg=True)
        dyn_model.load_state_dict(copy.deepcopy(ref_state))
        assert all(option.get("dynamic") is True for option in dyn_model.compile_cfg.values())
        assert hasattr(unwrap_checkpoint(dyn_model.layers["0"]).experts.forward, "get_compiler_config")
        assert hasattr(dyn_model.layers["0"].forward, "get_compiler_config")
        dyn_losses, dyn_logits, dyn_grads, dyn_ug, dyn_recompiles = run_steps(dyn_model)

        # 首步确实触发编译（非空转），且 AFTER 第 2 步起不再新增 unique_graph
        step0_ug = dyn_ug[0]
        assert step0_ug >= 6, dyn_ug
        assert all(u == step0_ug for u in dyn_ug), dyn_ug

        moe_recompile_markers = ("moe_block.py", "moe_components.py", "moe_ffn.py")
        before_moe_step1 = [
            msg for msg in before_recompiles[1] if any(m in msg for m in moe_recompile_markers)
        ]
        assert len(before_moe_step1) > 0, before_recompiles
        for step_msgs in dyn_recompiles[1:]:
            for msg in step_msgs:
                assert not any(marker in msg for marker in moe_recompile_markers), msg

        expected_trainable = {
            clean_checkpoint_fqn(n) for n, p in eager_model.named_parameters() if p.requires_grad
        }
        assert len(expected_trainable) > 0
        for i in range(len(cpu_ctxs)):
            ref_step_norm = _total_grad_norm(list(ref_grads[i].values()))
            assert ref_step_norm > 0, f"reference grad norm must be > 0 at step {i}"
            # AFTER 与 BEFORE 的 loss、logits 及全部可训练参数梯度逐 bit 零容差一致
            assert dyn_losses[i].item() == before_losses[i].item()
            _assert_tensors_close(dyn_logits[i], before_logits[i], exact=True)
            assert set(dyn_grads[i]) == set(before_grads[i]) == set(ref_grads[i]) == expected_trainable
            for name in ref_grads[i]:
                _assert_tensors_close(dyn_grads[i][name], before_grads[i][name], exact=True)
