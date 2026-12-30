# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 VL compose onboarding for Layer 1 ``SyntheticModelConformanceSuite``.

TestDeepseekV41ComposeConformance
    test_hf_save_load_byte_equal_roundtrip: 非对称权重经 save_hf -> from_hf -> save_hf 字节级一致（继承门禁）
    test_rl_weight_iterator_hf_parity: WeightIterator 多后端 HF-bucket 键/形状/dtype/数值与 save_hf 一致（继承门禁）
    test_activation_checkpointing_preserves_cross_layer_carry_grads: 真实层栈重入 AC 的 loss 与全部参数梯度一致（自定义 hook）
    test_fsdp2_non_dataclass_hygiene: SequenceContext/StaticMeta/Carry/V41ImageMarkersExtra 过 FSDP2 非 dataclass 卫生门禁（继承门禁）
    test_sequence_parallel_matches_single_rank: 2-GPU SP=2 前向 loss/logits 与聚合参数梯度对齐单卡（自定义 2-GPU 子进程门禁）
    test_m3_key_grad_probe_mapping: CPU 小模型核对 6 个 M3 探针参数存在且 load_spec_mapping 映射到预期 HF key
    test_dcp_save_load_roundtrip: I6 post-3B DCP round-trip 与 pre-3B 遗留目录拒绝（默认 default_dcp_roundtrip_check）
TestDeepseekV41VLAutoModelParity
    test_vlm_m2_automodel_parity: FP32 XTUNER_HF_IMPL=true 下带图样本 logits/loss/pixel_values 梯度对齐 AutoModel Twin
    test_vlm_fsdp2_m3_automodel_parity: 2-GPU FSDP2 生产内核下 loss/logits/6 组探针梯度对齐 AutoModel Twin
TestDeepseekV41FSDPConformance
    test_fully_sharded_compose_sp_and_weight_iterator: 2-GPU FSDP fully_shard（含 DeepseekV41Aligner.fully_shard）下 SP 前反向与 WeightIterator 桶导出对齐 save_hf
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from tests.model.deepseek_v41._helpers.deepseek_v41_automodel import (
    automodel_deepseek_v41_available,
    load_automodel_deepseek_v41,
)
from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path
from xtuner._testing.synthetic_conformance import (
    SyntheticModelConformanceSpec,
    SyntheticModelConformanceSuite,
    default_dcp_roundtrip_check,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    TEXT,
    V41ImageMarkersExtra,
    image_span,
)
from xtuner.v1.model.deepseek_v41 import (
    DeepseekV41AlignerConfig,
    DeepseekV41BaseConfig,
    DeepseekV41Config,
    DeepseekV41VisionConfig,
)
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.sequence import initial_state
from xtuner.v1.model.deepseek_v41.text import _DeepseekV41Carry, _DeepseekV41StaticMeta
from xtuner.v1.model_core.checkpointing import apply_activation_checkpointing, clean_checkpoint_fqn
from xtuner.v1.model_core.compose import BaseComposeModel
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.rl.weight_update.data import RolloutWeightUpdateInfo, RolloutWeightUpdateTarget
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
from xtuner.v1.utils import IGNORE_INDEX
from xtuner.v1.utils.misc import set_deterministic


VOCAB = 64
IMAGE_TOKEN_ID = 63
PATCH_SIZE = 7
DOWNSAMPLE_RATIO = 2
GRIDS = ((4, 6), (2, 4))

M3_KEY_GRAD_PROBES = (
    "vision_tower.blocks.0.attn.wqkv.weight",
    "multi_modal_projector.w1.weight",
    "language_model.layers.2.self_attn.wkv.weight",
    "language_model.layers.1.attn_hc.base",
    "language_model.layers.1.mlp.experts.fused_w1w3.weight",
    "language_model.lm_head.weight",
)
EXPECTED_M3_PROBE_HF_KEYS: dict[str, list[str]] = {
    "vision_tower.blocks.0.attn.wqkv.weight": ["vision.blocks.0.attn.wqkv.weight"],
    "multi_modal_projector.w1.weight": ["aligner.w1.weight"],
    "language_model.layers.2.self_attn.wkv.weight": ["layers.2.attn.wkv.weight"],
    "language_model.layers.1.attn_hc.base": ["layers.1.hc_attn_base"],
    "language_model.layers.1.mlp.experts.fused_w1w3.weight": [
        key for e in range(4) for key in (f"layers.1.ffn.experts.{e}.w1.weight", f"layers.1.ffn.experts.{e}.w3.weight")
    ],
    "language_model.lm_head.weight": ["head.weight"],
}


def _tiny_vl_config() -> DeepseekV41BaseConfig:
    text = DeepseekV41Config(
        vocab_size=VOCAB,
        max_position_embeddings=256,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=6,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        attention=CSA2Config(
            num_attention_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            sliding_window=4,
            rms_norm_eps=1e-20,
            rope_theta=10000.0,
            rope_scaling=RopeParametersConfig(**DEFAULT_ROPE_SCALING),
            compress_ratios=[0, 0, 2, 2, 1, 1],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[2, 4],
            index_source_layer_ids=[2, 4, 5],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=4,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        ),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        engram=None,
    )
    vision = DeepseekV41VisionConfig(
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=PATCH_SIZE,
        attn_impl="sdpa",
        fully_shard=True,
        compile_cfg=False,
    )
    aligner = DeepseekV41AlignerConfig(
        vision_hidden_size=32,
        downsample_ratio=DOWNSAMPLE_RATIO,
        out_hidden_size=text.hidden_size,
        fully_shard=True,
    )
    return DeepseekV41BaseConfig(
        vision_config=vision,
        projector_config=aligner,
        text_config=text,
        image_token_id=IMAGE_TOKEN_ID,
    )


def _build_cpu_model(seed: int) -> Any:
    torch.manual_seed(seed)
    with patch("torch.cuda.Stream"):
        model = _tiny_vl_config().build()
    model.to("cpu")
    model.init_weights()
    return model


def _sample_row(device: torch.device | str = "cpu", seed: int = 0) -> tuple[SequenceContext, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    ids: list[int] = []
    markers: list[int] = []
    lengths: list[int] = []
    doc_pieces: list[list[tuple[str, tuple[int, ...]]]] = [
        [("text", (3,)), ("image", (4, 6)), ("text", (2,))],
        [("text", (3,)), ("image", (2, 4)), ("text", (1,))],
    ]
    for doc in doc_pieces:
        start = len(ids)
        for kind, vals in doc:
            if kind == "text":
                n = vals[0]
                ids.extend(torch.randint(0, IMAGE_TOKEN_ID, (n,), generator=generator).tolist())
                markers.extend([TEXT] * n)
            else:
                r, c = vals[0], vals[1]
                span_ids, span_markers = image_span(
                    -(-r // DOWNSAMPLE_RATIO), -(-c // DOWNSAMPLE_RATIO), IMAGE_TOKEN_ID
                )
                ids.extend(span_ids)
                markers.extend(span_markers)
        lengths.append(len(ids) - start)
    padding = 2
    ids.extend([2] * padding)
    markers.extend([TEXT] * padding)
    segments = [lengths[0], lengths[1] + padding]
    cu = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    marker_tensor = torch.tensor([markers], dtype=torch.long)
    mm_types = torch.zeros_like(marker_tensor)
    mm_types[marker_tensor != TEXT] = int(ModalityId.IMAGE)
    pixel_values = torch.randn(sum(r * c for r, c in GRIDS), 3, PATCH_SIZE, PATCH_SIZE, generator=generator)
    image_grid_thw = torch.tensor([[1, r, c] for r, c in GRIDS], dtype=torch.long)
    ctx = SequenceContext(
        input_ids=cast("torch.LongTensor", torch.tensor([ids], dtype=torch.long)),
        cu_seq_lens_q=cast("torch.IntTensor", cu),
        cu_seq_lens_k=cast("torch.IntTensor", cu),
        cu_seq_lens_q_cpu=cast("torch.IntTensor", cu),
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
        mm_token_type_ids=cast("torch.LongTensor", mm_types),
        pixel_values=cast("torch.FloatTensor", pixel_values),
        image_grid_thw=image_grid_thw,
        extras={"v41_image_markers": V41ImageMarkersExtra(markers=marker_tensor)},
    ).to(device)
    assert ctx.input_ids is not None
    real = ctx.mask[0]
    next_ids = torch.where(real[1:] & real[:-1], ctx.input_ids[0, 1:], torch.full_like(ctx.input_ids[0, 1:], -100))
    labels = torch.cat((next_ids, torch.full((1,), -100, dtype=torch.long, device=device))).view(1, -1)
    return ctx, labels


def _build_sample_inputs(model: Any) -> tuple[SequenceContext, Any]:
    ctx, labels = _sample_row("cpu", seed=11)
    loss_ctx = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
    ctx = ctx.to(next(model.parameters()).device)
    return ctx, loss_ctx


def _ac_carry_check(spec: SyntheticModelConformanceSpec) -> None:
    with (
        torch_moe_path(),
        patch("xtuner.v1.loss.ce_loss.DEVICE", "cpu"),
        patch("xtuner.v1.loss.moe_loss.DEVICE", "cpu"),
        patch("xtuner.v1.model_core.base.DEVICE", "cpu"),
        patch("xtuner.v1.model_core.backbone.DEVICE", "cpu"),
        patch("xtuner.v1.model_core.fsdp_topology.DEVICE", "cpu"),
        patch("xtuner.v1.model_core.moe.DEVICE", "cpu"),
        patch("xtuner.v1.model_core.types.DEVICE", "cpu"),
    ):
        model_eager = _build_cpu_model(2026)
        model_ac = _build_cpu_model(2026)
        model_ac.load_state_dict(copy.deepcopy(model_eager.state_dict()))
        for key in list(model_ac.language_model.layers.keys()):
            model_ac.language_model.layers[key] = apply_activation_checkpointing(
                model_ac.language_model.layers[key], preserve_rng_state=True
            )

        seq_e, loss_e = _build_sample_inputs(model_eager)
        seq_a, loss_a = _build_sample_inputs(model_ac)
        out_e = model_eager(seq_e, loss_e)
        out_a = model_ac(seq_a, loss_a)
        assert out_e.loss is not None and out_a.loss is not None
        torch.testing.assert_close(out_a.loss, out_e.loss, rtol=spec.ac_rtol, atol=spec.ac_atol)
        out_e.loss.backward()
        out_a.loss.backward()

        params_e = {clean_checkpoint_fqn(name): p for name, p in model_eager.named_parameters() if p.requires_grad}
        params_a = {clean_checkpoint_fqn(name): p for name, p in model_ac.named_parameters() if p.requires_grad}
        assert set(params_e) == set(params_a)
        compared = 0
        for name, pe in params_e.items():
            pa = params_a[name]
            assert (pe.grad is None) == (pa.grad is None), f"grad None mismatch at {name}"
            if pe.grad is not None:
                torch.testing.assert_close(pa.grad, pe.grad, rtol=spec.ac_rtol, atol=spec.ac_atol)
                compared += 1
        assert compared > 0


def _make_weight_iterator(model: Any, transport_type: str = "ipc", backend: str = "pytorch") -> WeightIterator:
    rc = SimpleNamespace(extra_rollout_config={}, expert_parallel_size=1, tensor_parallel_size=1)
    rollout_info = RolloutWeightUpdateInfo(
        rollout_config=cast(Any, rc),
        weight_update_targets=(
            RolloutWeightUpdateTarget(
                endpoint_rank=0,
                update_ranks=(0,),
                inference_engine_ranks=(0,),
                server_url="http://rollout",
                lifecycle_state="active",
            ),
        ),
        train_rank=0,
        transport_type=cast(Any, transport_type),
        backend=cast(Any, backend),
    )
    return WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=model.config),
        engine=SimpleNamespace(model=model),
        rollout_info=rollout_info,
        global_hf_keys_mapping_cache={},
    )


def _expected_tower_hf_keys(tower: Any) -> set[str]:
    tower._notify_weights_rematerialized()
    return {k for s in tower.checkpoint_io.load_spec_mapping.values() for k in s.global_hf_keys}


def _all_pinned_param_names(model: BaseComposeModel) -> set[str]:
    pinned = set(model.precision.param_names)
    for spec in model.named_towers():
        if spec.module is not None:
            pinned.update(f"{spec.name}.{name}" for name in spec.module.precision.param_names)
    return pinned


def _build_cuda_model_for_suite(seed: int) -> Any:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("DeepSeek-V4.1 CUDA conformance suite requires CUDA")
    model = _build_cpu_model(seed)
    model.to("cuda")
    pinned = _all_pinned_param_names(model)
    for name, param in model.named_parameters():
        if name not in pinned:
            param.data = param.data.to(torch.bfloat16)
    return model


class TestDeepseekV41ComposeConformance(SyntheticModelConformanceSuite):
    """继承 SyntheticModelConformanceSuite 门禁并在合成小 VL 模型上声明 SPEC 与公开行为 hook。"""

    SPEC = SyntheticModelConformanceSpec(
        name="DeepseekV41VLCompose",
        build_tiny_config=lambda: _build_cuda_model_for_suite(2026),
        build_sample_inputs=_build_sample_inputs,
        ac_carry_check_fn=_ac_carry_check,
        sp_check_fn=lambda spec: _spawn_workers("sp_mode"),
        build_extra_hygiene_samples=lambda: [
            _DeepseekV41StaticMeta(initial_state(_sample_row("cpu")[0]), None),
            _DeepseekV41Carry(pre_mix=torch.ones(1, 4, 4)),
            V41ImageMarkersExtra(torch.tensor([[TEXT, IMAGE, TEXT]], dtype=torch.long)),
        ],
        supports_hf_roundtrip=True,
        supports_rl_weight_sync=True,
        supports_ac_carry=True,
        supports_sp=True,
        supports_domino=False,
        supports_ep=False,
        supports_compile=False,
        supports_dcp_roundtrip=True,
        dcp_check_fn=lambda spec: default_dcp_roundtrip_check(
            dataclasses.replace(spec, build_tiny_config=lambda: _build_cpu_model(2026), device="cpu")
        ),
        device="cuda",
        save_dtype=torch.bfloat16,
        rtol=1e-4,
        atol=1e-5,
        ac_rtol=1e-5,
        ac_atol=1e-6,
    )

    def test_hf_save_load_byte_equal_roundtrip(self) -> None:
        # HF save/load 字节级 round-trip 门禁（继承自 SyntheticModelConformanceSuite）
        super().test_hf_save_load_byte_equal_roundtrip()

    def test_rl_weight_iterator_hf_parity(self) -> None:
        # RL WeightIterator HF-bucket 导出键/形状/dtype/数值与 save_hf 一致（原生运行 super()）
        super().test_rl_weight_iterator_hf_parity()

    def test_activation_checkpointing_preserves_cross_layer_carry_grads(self) -> None:
        # 真实 language_model.layers 重入 AC 的 loss 与全部参数梯度与 eager 一致
        super().test_activation_checkpointing_preserves_cross_layer_carry_grads()

    def test_fsdp2_non_dataclass_hygiene(self) -> None:
        # SequenceContext、StaticMeta、Carry、V41ImageMarkersExtra 的 FSDP2 非 dataclass 卫生检查
        super().test_fsdp2_non_dataclass_hygiene()

    def test_sequence_parallel_matches_single_rank(self) -> None:
        # 2 卡 SP 前向 logits/loss 与聚合参数梯度和单卡一致（2-GPU 子进程门禁）
        super().test_sequence_parallel_matches_single_rank()

    def test_m3_key_grad_probe_mapping(self) -> None:
        # CPU 静态核对 6 个探针在 tiny VLM named_parameters 与 load_spec_mapping 中都存在且映射到预期 HF key
        model = _build_cpu_model(self.SPEC.seed)
        assert _m3_probe_hf_keys(model) == EXPECTED_M3_PROBE_HF_KEYS

    def test_dcp_save_load_roundtrip(self) -> None:
        # I6 DCP 保存/扰动重载逐位恢复并拒绝 pre-3B 扁平遗留目录（CPU tiny 模型执行）
        super().test_dcp_save_load_roundtrip()


class TestDeepseekV41VLAutoModelParity:
    """DeepSeek-V4.1 VL 合成小模型上的 AutoModel 外部参考门禁（独立于 Tier 1 代数等价套件）。"""

    def test_vlm_m2_automodel_parity(self) -> None:
        # 带图样本在 XTUNER_HF_IMPL=true 的 FP32 oracle 下 logits/loss/pixel_values 梯度对齐 AutoModel Twin；与挂载 M2 一致走 HF oracle。
        prev = os.environ.get("XTUNER_HF_IMPL")
        os.environ["XTUNER_HF_IMPL"] = "true"
        try:
            _m2_vlm_twin_check()
        finally:
            if prev is None:
                os.environ.pop("XTUNER_HF_IMPL", None)
            else:
                os.environ["XTUNER_HF_IMPL"] = prev

    def test_vlm_fsdp2_m3_automodel_parity(self) -> None:
        # 2 卡 FSDP2 生产内核下 2 条不同 VL 样本 loss/logits/6 组探针梯度对齐 AutoModel Twin
        _m3_vlm_fsdp2_check()


def _spawn_workers(mode: str) -> None:
    if torch.cuda.device_count() < 2:
        raise unittest.SkipTest("DeepSeek-V4.1 conformance distributed gate requires 2 CUDA devices")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    with tempfile.TemporaryDirectory() as tmp:
        repo_root = str(Path(__file__).resolve().parents[3])
        env = {
            **os.environ,
            "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"),
            "MASTER_PORT": str(port),
            "CUBLAS_WORKSPACE_CONFIG": ":16:8",
            "XTUNER_DETERMINISTIC": "true",
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
            "NVIDIA_TF32_OVERRIDE": "0",
        }
        script = str(Path(__file__).resolve())
        procs: list[subprocess.Popen[str]] = []
        timed_out = False
        # 日志写临时文件而非 PIPE，避免子进程写满管道缓冲区后阻塞；轮询两进程实现单卡报错快速失败。
        with contextlib.ExitStack() as stack:
            try:
                for rank in range(2):
                    out_f = stack.enter_context(open(Path(tmp) / f"rank_{rank}.stdout", "w+"))
                    err_f = stack.enter_context(open(Path(tmp) / f"rank_{rank}.stderr", "w+"))
                    procs.append(
                        subprocess.Popen(
                            [sys.executable, script, mode, str(rank), str(port), tmp],
                            stdout=out_f,
                            stderr=err_f,
                            text=True,
                            env=env,
                        )
                    )
                deadline = time.monotonic() + 600
                fail_deadline: float | None = None
                while True:
                    rcs = [p.poll() for p in procs]
                    now = time.monotonic()
                    if all(rc is not None for rc in rcs):
                        break
                    # 已有一个 rank 非零退出时，对端大概率正卡在集合通信，最多再等 5s 就主动收尾
                    if fail_deadline is None and any(rc is not None and rc != 0 for rc in rcs):
                        fail_deadline = now + 5
                    if now >= deadline or (fail_deadline is not None and now >= fail_deadline):
                        timed_out = True
                        break
                    time.sleep(0.2)
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                for p in procs:
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
        outs = [
            (
                p.returncode,
                (Path(tmp) / f"rank_{rank}.stdout").read_text(),
                (Path(tmp) / f"rank_{rank}.stderr").read_text(),
            )
            for rank, p in enumerate(procs)
        ]
        if timed_out or [rc for rc, _, _ in outs] != [0, 0]:
            report = "\n".join(
                f"=== rank {rank} rc={rc} ===\nSTDOUT:\n{out}\nSTDERR:\n{err}"
                for rank, (rc, out, err) in enumerate(outs)
            )
            raise AssertionError(f"分布式子进程未全部成功退出 (timed_out={timed_out}):\n{report}")
        assert (Path(tmp) / "ok").exists()


def _gpu_unsharded_model(seed: int, device: torch.device) -> Any:
    model = _build_cpu_model(seed)
    model.to(device)
    pinned = _all_pinned_param_names(model)
    for name, param in model.named_parameters():
        if name not in pinned:
            param.data = param.data.to(torch.bfloat16)
    model.train()
    return model


def _assert_gpu_grads_close(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    a, e = actual.flatten().float(), expected.flatten().float()
    norm = float(e.norm())
    diff = float((a - e).norm())
    cosine = float(F.cosine_similarity(a, e, dim=0)) if norm > 0 else 1.0
    if norm >= 1e-3:
        assert diff <= 2e-2 * norm and cosine > 0.9999, f"{name}: diff={diff:.3e} norm={norm:.3e} cos={cosine:.6f}"
    else:
        assert diff <= 5e-5, f"{name}: diff={diff:.3e}"


def _sp_worker(rank: int, port: int, out_dir: str) -> None:
    set_deterministic()
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=300)
    )
    try:
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=False,
        ):
            sp_mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("sp",))
            sp_group = sp_mesh.get_group()
            world = dist.group.WORLD
            device = torch.device("cuda", rank)

            base = _gpu_unsharded_model(123, device)
            sp = _gpu_unsharded_model(123, device)
            sp.load_state_dict(copy.deepcopy(base.state_dict()))
            ctx_cpu, labels_cpu = _sample_row("cpu", seed=5)
            data = {"seq_ctx": ctx_cpu, "shifted_labels": labels_cpu}
            loss_ctx_base = base.build_loss_ctx_batch([data], sp_mesh=None)[0]
            ctx_dev = ctx_cpu.to(device)
            out_base = base(ctx_dev, loss_ctx_base)
            assert out_base.loss is not None and out_base.logits is not None and ctx_dev.input_ids is not None
            out_base.loss.backward()

            loss_ctx_sp = sp.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
            out_sp = sp(ctx_dev.split(sp_mesh), loss_ctx_sp)
            assert out_sp.loss is not None and out_sp.logits is not None
            out_sp.loss.backward()

            # 先完成全部集合通信再统一断言，避免单 rank 提前 assert 导致另一 rank 卡死在后续 all_reduce。
            sp_logits_parts = list(distF.all_gather(out_sp.logits.detach().contiguous(), group=sp_group))
            # aux_loss 的 tokens_per_expert_global 走异步 _c10d_functional.all_reduce，wait 掉避免退出时 ~WorkRegistry 告警
            for out in (out_base, out_sp):
                tpe = getattr(out, "tokens_per_expert_global", None)
                wait_fn = getattr(tpe, "wait", None)
                if callable(wait_fn):
                    wait_fn()

            base_params = dict(base.named_parameters())
            sp_items = list(sp.named_parameters())
            presence = torch.zeros((len(sp_items), 2), dtype=torch.long, device=device)
            for i, (name, p) in enumerate(sp_items):
                presence[i, 0] = p.grad is not None
                presence[i, 1] = base_params[name].grad is not None
            dist.all_reduce(presence, op=dist.ReduceOp.SUM, group=world)

            grad_pairs: list[tuple[str, torch.Tensor | None, torch.Tensor | None]] = []
            for i, (name, p) in enumerate(sp_items):
                g_sp = g_base = None
                # 两侧梯度各自跨 rank 求和后除 2：base 在两 rank 各跑全量序列，求和除 2 恰好回到单卡全量梯度
                if presence[i, 0] == 2 and p.grad is not None:
                    g_sp = p.grad.detach().float().clone()
                    dist.all_reduce(g_sp, op=dist.ReduceOp.SUM, group=world)
                    g_sp = g_sp / 2
                if presence[i, 1] == 2 and base_params[name].grad is not None:
                    g_base = base_params[name].grad.detach().float().clone()
                    dist.all_reduce(g_base, op=dist.ReduceOp.SUM, group=world)
                    g_base = g_base / 2
                grad_pairs.append((name, g_sp, g_base))

            sp_logits = torch.cat(sp_logits_parts, dim=-2).reshape(-1, out_sp.logits.shape[-1])
            sp_logits = sp_logits[: ctx_dev.input_ids.shape[1]]
            base_logits = out_base.logits.detach().reshape(-1, out_base.logits.shape[-1])
            base_logits = base_logits[: ctx_dev.input_ids.shape[1]]
            real_mask = ctx_dev.mask[0]
            rel_l2 = float((sp_logits[real_mask] - base_logits[real_mask]).norm() / base_logits[real_mask].norm())
            sp_loss = out_sp.loss.detach().clone()
            base_loss = out_base.loss.detach().clone()
            dist.barrier()

            torch.testing.assert_close(sp_loss, base_loss, rtol=1e-3, atol=1e-4)
            assert rel_l2 <= 1e-2, f"SP logits relative L2 {rel_l2:.3e}"
            for i, (name, g_sp, g_base) in enumerate(grad_pairs):
                assert presence[i, 0] in (0, 2) and presence[i, 1] in (0, 2), f"{name}: 跨 rank 梯度存在性不一致"
                assert (presence[i, 0] == 2) == (presence[i, 1] == 2), f"{name}: SP 与单卡梯度存在性不一致"
                if g_sp is not None and g_base is not None:
                    _assert_gpu_grads_close(name, g_sp, g_base)

            if rank == 0:
                (Path(out_dir) / "ok").write_text("ok")
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _fsdp_worker(rank: int, port: int, out_dir: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=300)
    )
    try:
        sp_mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("sp",))
        torch.manual_seed(321)
        with torch.device("meta"):
            model = _tiny_vl_config().build()
        model.fully_shard(FSDPConfig(ep_size=1, recompute_ratio=0.0, torch_compile=False))
        model.init_weights()
        model.train()

        ctx_cpu, labels_cpu = _sample_row("cpu", seed=7)
        data = {"seq_ctx": ctx_cpu, "shifted_labels": labels_cpu}
        ctx_dev = ctx_cpu.to(torch.device("cuda", rank))
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
        out = model(ctx_dev.split(sp_mesh), loss_ctx)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()
        model.scale_and_reduce_grad()

        for part in (model.vision_tower, model.multi_modal_projector):
            assert part is not None
            for name, param in part.named_parameters():
                grad = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
                assert grad is not None and torch.isfinite(grad).all(), name
                total = grad.float().abs().sum()
                dist.all_reduce(total, op=dist.ReduceOp.SUM)
                assert float(total) > 0, name

        # 各 rank 共用 out_dir 下的同一导出目录，避免分片写到各自私有临时目录后按索引读取找不到文件。
        save_root = Path(out_dir) / "hf_save"
        src_meta = save_root / "src"
        if rank == 0:
            src_meta.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        model.set_hf(src_meta)
        save_dir = save_root / "hf"
        model.save_hf(save_dir, save_dtype=torch.bfloat16)
        index = json.loads((save_dir / "model.safetensors.index.json").read_text())["weight_map"]
        ref_tensors: dict[str, torch.Tensor] = {}
        for key, fname in index.items():
            with safe_open(str(save_dir / fname), framework="pt", device="cpu") as f:
                ref_tensors[key] = f.get_tensor(key)

        towers = model.iter_weight_sync_towers(language_only=False)
        assert [name for name, _ in towers] == ["language_model", "vision_tower", "multi_modal_projector"]
        for transport in ("ipc", "nccl"):
            it = _make_weight_iterator(model, transport, "pytorch")
            groups = [list(group) for group in it.iter_batch_groups()]
            assert len(groups) == len(towers)
            merged: dict[str, torch.Tensor] = {}
            for group, (tower_name, tower_mod) in zip(groups, towers, strict=True):
                group_keys = {k for b in group for k in b.state_dict}
                assert group_keys == _expected_tower_hf_keys(tower_mod), (tower_name, transport)
                for b in group:
                    for k, t in b.state_dict.items():
                        merged[k] = t.detach().cpu()
            assert set(merged) == set(ref_tensors)
            for key, ref_t in ref_tensors.items():
                got = merged[key]
                assert got.shape == ref_t.shape and got.dtype == ref_t.dtype, (
                    key,
                    got.shape,
                    ref_t.shape,
                    got.dtype,
                    ref_t.dtype,
                )
                assert torch.equal(got, ref_t), (key, transport)

        if rank == 0:
            (Path(out_dir) / "ok").write_text("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestDeepseekV41FSDPConformance:
    """2 卡 FSDP 切分下整模型前反向与塔级 WeightIterator 导出契约。"""

    def test_fully_sharded_compose_sp_and_weight_iterator(self) -> None:
        # FSDP fully_shard（含 DeepseekV41Aligner.fully_shard）SP 前反向梯度与 WeightIterator 导出对齐 save_hf
        _spawn_workers("fsdp_mode")


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, e = actual.detach().float().flatten(), expected.detach().float().flatten()
    return float((a - e).norm() / e.norm().clamp_min(1e-12))


def _vl_test_modules() -> tuple[Any, Any, Any]:
    # 子进程以脚本方式直接执行本文件（无 package 上下文），故按文件位置把仓库根与 tests/ 放到 sys.path 首位。
    repo_root = str(Path(__file__).resolve().parents[3])
    tests_dir = str(Path(__file__).resolve().parents[2])
    for path_entry in (tests_dir, repo_root):
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)
    vl = importlib.import_module("tests.model.deepseek_v41.test_deepseek_v41_vision_language")
    parity = importlib.import_module("tests.model.deepseek_v41.test_deepseek_v41_reference_parity")
    vision = importlib.import_module("tests.model.deepseek_v41.test_deepseek_v41_vision")
    return vl, parity, vision


def _automation_reference_and_backend() -> tuple[Any, Any]:
    # load_automodel_deepseek_v41 先把 XTUNER_TEST_AUTOMODEL_DIR 加入 sys.path 并补齐 torch.pipelining 占位，再导入其子模块。
    reference = load_automodel_deepseek_v41()
    from nemo_automodel.components.models.common import BackendConfig

    backend = BackendConfig(
        attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch_mm", dispatcher="torch"
    )
    return reference, backend


def _text_next_token_labels(ctx: SequenceContext, markers: torch.Tensor) -> torch.Tensor:
    """Next-token text labels ``[1, L]``: ``IGNORE_INDEX`` on image spans, delimiters, doc tails and padding."""
    ids = ctx.input_ids
    assert ids is not None
    labels = torch.full_like(ids, IGNORE_INDEX)
    flat_markers = markers.reshape(-1)
    flat_ids = ids[0]
    real_len = flat_ids.numel() - int(ctx.num_padding)
    for t in range(max(real_len - 1, 0)):
        if flat_markers[t] == TEXT and flat_markers[t + 1] == TEXT:
            labels[0, t] = flat_ids[t + 1]
    return labels


def _export_fp32_vlm_checkpoint(ckpt_dir: Path, seed: int) -> None:
    """Write the released tiny VLM layout (``config.json`` + tokenizer) with exact FP32 tensors from AutoModel Twin."""
    vl, _, _ = _vl_test_modules()
    reference, backend = _automation_reference_and_backend()
    theirs, mine = vl.vision_language_pair(reference, backend, with_engram=False, seed=seed)
    vl.write_checkpoint(mine, ckpt_dir)
    # write_checkpoint 默认存 BF16；覆写为 AutoModel Twin 的精确 FP32 权重，保证两侧 from_hf 读到完全相同的权重值。
    fp32_tensors = {
        key: tensor.detach().to(dtype=torch.float32).contiguous()
        for key, tensor in theirs.state_dict_adapter.to_hf(theirs.state_dict()).items()
    }
    save_file(fp32_tensors, str(ckpt_dir / "model.safetensors"), metadata={"format": "pt"})


def _load_automodel_twin_from_ckpt(
    reference: Any, backend: Any, ckpt_dir: Path, device: torch.device, dtype: torch.dtype = torch.float32
) -> Any:
    """Load AutoModel VLM Twin from ``ckpt_dir`` through its own ``state_dict_adapter.from_hf``.

    ``dtype=torch.bfloat16`` 时由 ``initialize_weights``/``cast_model_to_dtype`` 按
    ``_keep_in_fp32_modules_strict`` 保留 lm_head、mHC、vision norm 等在 FP32，其余权重转 BF16；
    ``load_state_dict`` 按参数原 dtype 拷贝，保持该混合精度布局。
    """
    vl, parity, vision = _vl_test_modules()
    dtype_str = "bfloat16" if dtype == torch.bfloat16 else "float32"
    am_cfg = reference.config.DeepseekV41Config(
        vision_config=reference.config.DeepseekV41VisionConfig(**vision.VISION),
        text_config=parity.text_config(reference, dtype=dtype_str),
        image_token_id=vl.IMAGE_TOKENS[False],
        dtype=dtype_str,
    )
    theirs = reference.model.DeepseekV41ForCausalLM(am_cfg, backend=backend, tokenizer=None)
    theirs.to_empty(device=device)
    theirs.initialize_weights(device, dtype=dtype)

    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_names = ["model.safetensors"]
    raw_sd: dict[str, torch.Tensor] = {}
    for shard_name in shard_names:
        with safe_open(str(ckpt_dir / shard_name), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                raw_sd[key] = handle.get_tensor(key)
    native = theirs.state_dict_adapter.from_hf(dict(raw_sd))
    theirs.load_state_dict(native, strict=True)
    return theirs.to(device=device).train()


def _m3_samples(vl: Any) -> list[tuple[SequenceContext, torch.Tensor]]:
    """Two distinct image-carrying rows: different token counts, different images and different supervised counts."""
    ctx0 = vl.image_row([[("text", 5), ("image", 4, 6), ("text", 3)]], seed=101, padding=0)
    ctx1 = vl.image_row([[("text", 2), ("image", 2, 4), ("text", 14)]], seed=202, padding=3)
    samples: list[tuple[SequenceContext, torch.Tensor]] = []
    for ctx in (ctx0, ctx1):
        extra = ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert extra is not None
        samples.append((ctx, _text_next_token_labels(ctx, extra.markers)))
    return samples


def _m3_probe_hf_keys(model: Any) -> dict[str, list[str]]:
    """Map the 6 XTuner probe parameters to their released HF keys via ``load_spec_mapping``."""
    named_params = dict(model.named_parameters())
    missing = [name for name in M3_KEY_GRAD_PROBES if name not in named_params]
    assert not missing, f"M3 probe parameters missing from named_parameters(): {missing}"
    result: dict[str, list[str]] = {}
    for full_name in M3_KEY_GRAD_PROBES:
        tower_name, local_name = full_name.split(".", 1)
        part = getattr(model, tower_name)
        part_cio = part.checkpoint_io
        if not getattr(part_cio, "load_spec_mapping", None):
            part._notify_weights_rematerialized()
        spec = part_cio.load_spec_mapping.get(local_name)
        assert spec is not None, f"M3 probe {full_name} missing from {tower_name}.checkpoint_io.load_spec_mapping"
        result[full_name] = list(spec.global_hf_keys)
    return result


def _m3_xt_probe_grads_to_hf(
    model: Any, probe_hf_keys: dict[str, list[str]], full_grads: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Convert gathered full XTuner probe gradients into released HF-keyed tensors (splitting ``fused_w1w3``)."""
    converted: dict[str, torch.Tensor] = {}
    for full_name, hf_keys in probe_hf_keys.items():
        tower_name, local_name = full_name.split(".", 1)
        g = full_grads[full_name].detach().float()
        if len(hf_keys) == 1:
            converted[hf_keys[0]] = g
        elif "fused_w1w3" in local_name:
            n_experts = getattr(model, tower_name).config.n_routed_experts
            view = g.view(n_experts, -1, g.shape[-1])
            half = view.shape[1] // 2
            for expert in range(n_experts):
                converted[hf_keys[2 * expert]] = view[expert, :half]
                converted[hf_keys[2 * expert + 1]] = view[expert, half:]
        else:
            raise AssertionError(f"Unexpected multi-key M3 probe {full_name}: {hf_keys}")
    return converted


def _m2_vlm_twin_check() -> None:
    # M2 需要 CUDA 与 AutoModel 源码；调用方（挂载 M2 套件或独立 AutoModel 门禁）负责设置 XTUNER_HF_IMPL=true。
    if not torch.cuda.is_available() or not automodel_deepseek_v41_available():
        raise unittest.SkipTest("M2 VLM twin gate requires CUDA and the AutoModel DeepSeek-V4.1 reference")

    vl, parity, _ = _vl_test_modules()
    reference, backend = _automation_reference_and_backend()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    prev_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        set_deterministic()
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=False,
        ):
            with tempfile.TemporaryDirectory() as tmp:
                ckpt_dir = Path(tmp) / "vl_ckpt"
                _export_fp32_vlm_checkpoint(ckpt_dir, seed=2026)
                base_cfg = DeepseekV41BaseConfig.from_hf(ckpt_dir)
                cfg = base_cfg.model_copy(
                    update={
                        "vision_config": base_cfg.vision_config.model_copy(
                            update={"attn_impl": "eager_attention", "fully_shard": False, "compile_cfg": False}
                        ),
                        "projector_config": base_cfg.projector_config.model_copy(update={"fully_shard": False}),
                        "text_config": base_cfg.text_config.model_copy(update={"compile_cfg": False}),
                    }
                )
                mine = cfg.build().to(device)
                mine.from_hf(ckpt_dir, strict=True, load_device=device)
                mine.to(dtype=torch.float32).train()
                theirs = _load_automodel_twin_from_ckpt(reference, backend, ckpt_dir, device)

                # 无 padding 的单文档双图样本：全词表 logits 可在整行比较；labels 仅在相邻纯文本位置监督。
                ctx_cpu = vl.image_row([vl.WITH_TWO_IMAGES], seed=2026, padding=0)
                extra = ctx_cpu.get_extra("v41_image_markers", V41ImageMarkersExtra)
                assert extra is not None and ctx_cpu.pixel_values is not None
                labels = _text_next_token_labels(ctx_cpu, extra.markers)
                ctx_xt = ctx_cpu.to(device)
                ctx_am = ctx_cpu.to(device)
                labels_dev = labels.to(device)
                mine_pv = (
                    ctx_cpu.pixel_values.to(device=device, dtype=torch.float32).detach().clone().requires_grad_(True)
                )
                theirs_pv = (
                    ctx_cpu.pixel_values.to(device=device, dtype=torch.float32).detach().clone().requires_grad_(True)
                )
                ctx_xt = ctx_xt.copy(pixel_values=mine_pv)
                ctx_am = ctx_am.copy(pixel_values=theirs_pv)

                # FP32 下生产 grouped GEMM 不支持 FP32，M2 用 torch_moe_path 纯 torch 专家路径对齐 FP32 Twin。
                with torch_moe_path():
                    loss_ctx = mine.build_loss_ctx_batch([{"seq_ctx": ctx_xt, "shifted_labels": labels_dev}])[0]
                    out = mine(ctx_xt, loss_ctx)
                assert out.loss is not None and out.logits is not None
                out.loss.backward()

                theirs_logits = vl.reference_vision_logits(theirs, ctx_am, theirs_pv)
                sup_mask = labels_dev[0].ne(IGNORE_INDEX)
                assert int(sup_mask.sum()) > 0
                theirs_loss = F.cross_entropy(theirs_logits[0].float()[sup_mask], labels_dev[0][sup_mask])
                theirs_loss.backward()

                mine_logits = out.logits.detach().reshape(-1, out.logits.shape[-1])[: labels.shape[1]]
                ref_logits = theirs_logits.detach()[0]
                # 与 test_deepseek_v41_vision_language.py check_row 相同的外部 Twin 比对界限。
                parity.check_logits(mine_logits, ref_logits, "M2 VLM twin logits")
                torch.testing.assert_close(mine_logits, ref_logits, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(
                    out.loss.detach().float(), theirs_loss.detach().float(), rtol=1e-5, atol=1e-6
                )
                assert mine_pv.grad is not None and theirs_pv.grad is not None
                assert mine_pv.grad.abs().sum() > 0 and theirs_pv.grad.abs().sum() > 0
                px_diff = float((mine_pv.grad - theirs_pv.grad).float().norm())
                px_bound = parity.GRADIENT_MAX_RELATIVE_L2 * max(
                    float(theirs_pv.grad.float().norm()), parity.GRADIENT_NORM_FLOOR
                )
                assert px_diff <= px_bound, f"M2 dL/d(pixel_values) diff {px_diff:.3e} exceeds bound {px_bound:.3e}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.use_deterministic_algorithms(prev_deterministic, warn_only=prev_warn_only)


def _m3_vlm_fsdp2_check() -> None:
    # M3 需要 2 张 CUDA 卡与 AutoModel 源码；具体 FSDP2 子进程门禁复用 _spawn_workers("m3_fsdp_mode")。
    if torch.cuda.device_count() < 2 or not automodel_deepseek_v41_available():
        raise unittest.SkipTest("M3 VLM FSDP2 gate requires >=2 CUDA devices and the AutoModel reference")
    env = {
        "XTUNER_V41_M3_LOSS_RTOL": "3e-2",
        "XTUNER_V41_M3_LOGITS_REL_L2_TOL": "5e-2",
        "XTUNER_V41_M3_GRAD_REL_L2_TOL": "6e-2",
    }
    with patch.dict(os.environ, env):
        _spawn_workers("m3_fsdp_mode")


def _m3_fsdp_worker(rank: int, port: int, out_dir: str) -> None:
    loss_rtol = float(os.environ["XTUNER_V41_M3_LOSS_RTOL"])
    logits_rel_l2_tol = float(os.environ["XTUNER_V41_M3_LOGITS_REL_L2_TOL"])
    grad_rel_l2_tol = float(os.environ["XTUNER_V41_M3_GRAD_REL_L2_TOL"])
    os.environ["XTUNER_HF_IMPL"] = "false"
    set_deterministic()
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=300)
    )
    try:
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            device = torch.device("cuda", rank)
            world = dist.group.WORLD
            work = Path(out_dir)
            ckpt_dir = work / "m3_vl_ckpt"
            if rank == 0:
                _export_fp32_vlm_checkpoint(ckpt_dir, seed=2026)
            dist.barrier()

            base_cfg = DeepseekV41BaseConfig.from_hf(ckpt_dir)
            cfg = base_cfg.model_copy(
                update={
                    "vision_config": base_cfg.vision_config.model_copy(
                        update={"attn_impl": "sdpa", "fully_shard": True, "compile_cfg": False}
                    ),
                    "projector_config": base_cfg.projector_config.model_copy(update={"fully_shard": True}),
                    "text_config": base_cfg.text_config.model_copy(update={"compile_cfg": False, "ep_size": 1}),
                }
            )
            model = cfg.build().to(device)
            fsdp_cfg = FSDPConfig(
                cpu_offload=False,
                ep_size=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                fp32_lm_head=True,
                recompute_ratio=0.0,
                vision_recompute_ratio=0.0,
                torch_compile=False,
            )
            model.fully_shard(fsdp_cfg)
            model.from_hf(ckpt_dir, strict=True, load_device=device)
            model.train()

            vl, _, _ = _vl_test_modules()
            samples = _m3_samples(vl)
            ctx_cpu, labels_cpu = samples[rank]
            ctx_dev = ctx_cpu.to(device)
            labels_dev = labels_cpu.to(device)
            data = {"seq_ctx": ctx_dev, "shifted_labels": labels_dev}

            # build_loss_ctx_batch 内部按全局监督 token 数归一化并在 forward 对 loss 跨 rank SUM，
            # 因此本地产出的 out.loss 即为多样本 token 加权 loss，其 backward + scale_and_reduce_grad 给精确全局梯度。
            loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
            out = model(ctx_dev, loss_ctx)
            assert out.loss is not None and out.logits is not None
            out.loss.backward()
            model.scale_and_reduce_grad()

            tpe = getattr(out, "tokens_per_expert_global", None)
            wait_fn = getattr(tpe, "wait", None)
            if callable(wait_fn):
                wait_fn()

            # 先完成全部集合通信（探针 full_tensor、监督 logits all_gather、barrier）再统一做数值断言，避免单 rank 提前退出死锁。
            named_params = dict(model.named_parameters())
            full_grads: dict[str, torch.Tensor] = {}
            for name in M3_KEY_GRAD_PROBES:
                grad = named_params[name].grad if name in named_params else None
                if isinstance(grad, DTensor):
                    full_grads[name] = grad.full_tensor().detach().float()
                elif grad is not None:
                    full_grads[name] = grad.detach().float().clone()

            sup_mask = labels_dev[0].ne(IGNORE_INDEX)
            vocab_size = out.logits.shape[-1]
            seq_len = labels_dev.shape[1]
            local_sup_logits = out.logits.detach().float().reshape(-1, vocab_size)[:seq_len][sup_mask]
            max_sup = max(int(lab[0].ne(IGNORE_INDEX).sum()) for _, lab in samples)
            padded_logits = torch.zeros((max_sup, vocab_size), dtype=torch.float32, device=device)
            padded_logits[: local_sup_logits.shape[0]] = local_sup_logits
            gathered_logits = [torch.zeros_like(padded_logits) for _ in range(2)]
            dist.all_gather(gathered_logits, padded_logits, group=world)
            dist.barrier()

            if rank == 0:
                reference, backend = _automation_reference_and_backend()
                theirs = _load_automodel_twin_from_ckpt(reference, backend, ckpt_dir, device, dtype=torch.bfloat16)
                hf_loss_means: list[torch.Tensor] = []
                hf_sup_logits: list[torch.Tensor] = []
                n_list: list[int] = []
                for sample_ctx, sample_labels in samples:
                    ctx_am = sample_ctx.to(device)
                    am_logits = vl.reference_vision_logits(theirs, ctx_am)
                    am_mask = sample_labels.to(device)[0].ne(IGNORE_INDEX)
                    hf_loss_means.append(
                        F.cross_entropy(am_logits[0].float()[am_mask], sample_labels.to(device)[0][am_mask])
                    )
                    hf_sup_logits.append(am_logits[0].detach().float()[am_mask])
                    n_list.append(int(am_mask.sum()))
                assert n_list[0] != n_list[1] and n_list[0] > 0 and n_list[1] > 0
                n0, n1 = n_list
                token_weighted_loss = (hf_loss_means[0] * n0 + hf_loss_means[1] * n1) / (n0 + n1)
                token_weighted_loss.backward()

                hf_grads_hf = theirs.state_dict_adapter.to_hf(
                    {name: p.grad.detach() for name, p in theirs.named_parameters() if p.grad is not None}
                )
                probe_hf_keys = _m3_probe_hf_keys(model)
                xt_grads_hf = _m3_xt_probe_grads_to_hf(model, probe_hf_keys, full_grads)

                xt_loss_val = float(out.loss.detach().float())
                hf_loss_val = float(token_weighted_loss.detach().float())
                loss_rel_diff = abs(xt_loss_val - hf_loss_val) / max(abs(hf_loss_val), 1e-12)
                assert loss_rel_diff <= loss_rtol, (
                    f"M3 token-weighted loss rel diff {loss_rel_diff:.4g} > {loss_rtol} "
                    f"(xt={xt_loss_val:.6g}, hf={hf_loss_val:.6g})"
                )

                xt_sup = torch.cat([gathered_logits[r][: n_list[r]] for r in range(2)], dim=0)
                hf_sup = torch.cat(hf_sup_logits, dim=0)
                logits_rel_l2 = _rel_l2(xt_sup, hf_sup)
                assert logits_rel_l2 <= logits_rel_l2_tol, (
                    f"M3 supervised logits rel L2 {logits_rel_l2:.4g} > {logits_rel_l2_tol}"
                )

                for full_name, hf_keys in probe_hf_keys.items():
                    assert all(key in hf_grads_hf for key in hf_keys), f"{full_name}: missing HF grads {hf_keys}"
                    assert full_name in full_grads, f"{full_name}: missing gathered XT grad"
                    mx = torch.cat([xt_grads_hf[key].float().flatten() for key in hf_keys])
                    hx = torch.cat([hf_grads_hf[key].detach().float().flatten() for key in hf_keys])
                    assert torch.isfinite(mx).all() and torch.isfinite(hx).all(), f"{full_name}: non-finite grad"
                    assert mx.norm() > 0 and hx.norm() > 0, f"{full_name}: zero probe grad"
                    rel_l2 = _rel_l2(mx, hx)
                    assert rel_l2 <= grad_rel_l2_tol, f"{full_name}: M3 grad rel L2 {rel_l2:.4g} > {grad_rel_l2_tol}"

                (work / "ok").write_text("ok")
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "sp_mode":
        _sp_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 5 and sys.argv[1] == "fsdp_mode":
        _fsdp_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 5 and sys.argv[1] == "m3_fsdp_mode":
        _m3_fsdp_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit("unexpected worker arguments")
