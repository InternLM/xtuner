"""Qwen3.5-9B + (Qwen3.5-27B, Qwen3.5-35B-A3B) heterogeneous disk-resident
Train-Teacher MOPD (SP=4).

Single 8-GPU node colocated training-engine MOPD e2e accuracy & residency baseline:
- Student: Qwen3.5-9B (Dense, BF16, ep_size=1, sp_size=4, rollout tp=2)
- Teacher 0 (openai/gsm8k): Qwen3.5-27B (Dense, BF16, residency="disk", ep_size=1)
- Teacher 1 (hiyouga/geometry3k): Qwen3.5-35B-A3B (MoE, BF16, residency="disk", ep_size=8)
- 32 steps, train_batch_size=16, prompt_repeat_k=2, top_k=8, train_teacher_prefetch=True,
  swap_optimizer=True, exp_tracker="jsonl".
"""

import json
import os
from pathlib import Path

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.data_proto.rl_data import SampleParams
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLQwen3VLTokenizeFnConfig
from xtuner.v1.float8 import Float8Config, ScalingGranularity
from xtuner.v1.model.compose.qwen3_5 import Qwen3_5_VLMoE35BA3Config
from xtuner.v1.model.compose.qwen3_5.qwen3_5_config import (
    Qwen3_5_BaseConfig,
    Qwen3_5_ProjectorConfig,
    Qwen3_5_VisionConfig,
)
from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDenseConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.rl.advantage import GRPOAdvantageConfig
from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.agent_loop_manager import (
    AgentLoopManagerConfig,
    SamplerConfig,
    SyncProduceStrategyConfig,
    TaskSpecConfig,
)
from xtuner.v1.rl.distillation import DistillationConfig, TrainTeacherConfig
from xtuner.v1.rl.evaluator import EvaluatorConfig
from xtuner.v1.rl.judger import ComposedJudgerConfig, GEO3KJudgerConfig, GSM8KJudgerConfig
from xtuner.v1.rl.loss import DistillationLossConfig
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.trainer import WorkerConfig
from xtuner.v1.rl.utils import AcceleratorResourcesConfig, CPUResourcesConfig
from xtuner.v1.train.rl_trainer import RLColocateTrainerConfig


work_dir = os.environ["WORK_DIR"]
model_path = os.environ["MODEL_PATH"]
teacher_27b_model_path = os.environ["TEACHER_27B_MODEL_PATH"]
teacher_35b_model_path = os.environ["TEACHER_35B_MODEL_PATH"]
meta_data_path = os.environ["DATA_PATH"]
eval_meta_data_path = os.environ.get("EVAL_DATA_PATH", "")
NNODE = int(os.environ.get("WORLD_SIZE", "1"))
ENABLE_MOE_FP8 = os.environ.get("ENABLE_MOE_FP8", "0") == "1"


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _build_dense_qwen35_cfg(
    ckpt_path: str,
    *,
    freeze: bool,
    freeze_vision: bool = True,
    only_llm_forward: bool = False,
) -> Qwen3_5_BaseConfig:
    hf = json.loads((Path(ckpt_path) / "config.json").read_text(encoding="utf-8"))
    text, vision = hf["text_config"], hf["vision_config"]
    assert text["model_type"] == "qwen3_5_text" and "num_experts" not in text
    architecture = Qwen3_5_VLTextDenseConfig(
        **{
            key: text[key]
            for key in (
                "vocab_size",
                "max_position_embeddings",
                "eos_token_id",
                "num_hidden_layers",
                "hidden_size",
                "intermediate_size",
                "rms_norm_eps",
                "hidden_act",
            )
        },
        tie_word_embeddings=hf["tie_word_embeddings"],
        attention=MHAConfig(
            with_gate=text["attn_output_gate"],
            num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            qk_norm=True,
            rms_norm_eps=text["rms_norm_eps"],
            rms_norm_type="zero_centered",
        ),
        linear_attention=GatedDeltaNetConfig(
            num_value_heads=text["linear_num_value_heads"],
            num_key_heads=text["linear_num_key_heads"],
            key_head_dim=text["linear_key_head_dim"],
            value_head_dim=text["linear_value_head_dim"],
            conv_kernel_dim=text["linear_conv_kernel_dim"],
            hidden_act=text["hidden_act"],
            rms_norm_eps=text["rms_norm_eps"],
        ),
        rope_parameters_cfg=RopeParametersConfig(
            rope_type="qwen3_vl",
            **{key: text["rope_parameters"][key] for key in ("rope_theta", "mrope_section", "partial_rotary_factor")},
        ),
        float8_cfg=None,
        compile_cfg=False if freeze else None,
    )
    return Qwen3_5_BaseConfig(
        text_config=architecture,
        vision_config=Qwen3_5_VisionConfig(
            **{key: value for key, value in vision.items() if key in Qwen3_5_VisionConfig.model_fields},
            num_attention_heads=vision["num_heads"],
        ),
        projector_config=Qwen3_5_ProjectorConfig(
            vision_hidden_size=vision["hidden_size"],
            text_hidden_size=vision["out_hidden_size"],
            spatial_merge_size=vision["spatial_merge_size"],
            deepstack_visual_indexes=vision["deepstack_visual_indexes"],
        ),
        **{
            key: hf[key]
            for key in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")
        },
        freeze_vision=freeze_vision,
        freeze_projector=freeze_vision,
        freeze_language=freeze,
        only_llm_forward=only_llm_forward,
        dcp_ignore_frozen_params=False,
        compile_cfg=False if freeze else None,
    )


def _build_moe_35b_teacher_cfg(ep_size: int, *, enable_moe_fp8: bool = False) -> Qwen3_5_VLMoE35BA3Config:
    cfg = Qwen3_5_VLMoE35BA3Config(
        only_llm_forward=False,
        freeze_vision=True,
        freeze_projector=True,
        freeze_language=True,
        compile_cfg=False,
    )
    cfg.float8_cfg = None
    if enable_moe_fp8:
        cfg.text_config.float8_cfg = Float8Config(
            scaling_granularity_gemm=None,
            scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE,
        )
    else:
        cfg.text_config.float8_cfg = None
    cfg.text_config.ep_size = ep_size
    cfg.text_config.z_loss_cfg = None
    cfg.text_config.balancing_loss_cfg = None
    cfg.text_config.freeze_routers = True
    return cfg


EVAL_DATA_SOURCE_TAGS = {
    "openai/gsm8k": "gsm8k",
    "hiyouga/geometry3k": "geo3k",
}


def mopd_compute_metric(samples):
    """Emit per-source accuracy so tracker logs eval/gsm8k/acc,
    eval/geo3k/acc."""
    scores_by_source = {data_source: [] for data_source in EVAL_DATA_SOURCE_TAGS}
    for sample in samples:
        data_source = sample.extra_fields.get("origin_data_source")
        if data_source not in scores_by_source:
            raise ValueError(f"Unexpected evaluation data source: {data_source!r}")
        reward = sample.reward or {}
        if "score" not in reward:
            raise ValueError(f"Missing reward score for evaluation data source: {data_source!r}")
        scores_by_source[data_source].append(float(reward["score"]))

    missing_sources = [data_source for data_source, scores in scores_by_source.items() if not scores]
    if missing_sources:
        raise ValueError(f"Missing evaluation samples for data sources: {missing_sources}")

    all_scores = [score for scores in scores_by_source.values() for score in scores]
    metrics = {"score": sum(all_scores) / len(all_scores)}
    for data_source, tag in EVAL_DATA_SOURCE_TAGS.items():
        source_scores = scores_by_source[data_source]
        metrics[f"{tag}/acc"] = sum(source_scores) / len(source_scores)
    return metrics


# ---------------------------------------------------------------------------
# Basic training & parallelism settings (single-node 8-GPU, SP=4)
# ---------------------------------------------------------------------------
experimental_name = "qwen35_9b_mopd_27b_35ba3b_disk_sp4"
num_workers = int(os.environ.get("XTUNER_RL_NUM_WORKERS", str(8 * NNODE)))
total_epochs = int(os.environ.get("TOTAL_EPOCHS", "5"))
total_train_steps = int(os.environ.get("TOTAL_TRAIN_STEPS", "32"))
train_batch_size = int(os.environ.get("TRAIN_BATCH_SIZE", "16"))
prompt_repeat_k = int(os.environ.get("PROMPT_REPEAT_K", "2"))
top_k = int(os.environ.get("OPD_TOP_K", "8"))
rollout_tp_size = int(os.environ.get("ROLLOUT_TP_SIZE", "2"))
rollout_ep_size = 1
student_sp_size = int(os.environ.get("TRAIN_SP_SIZE", "4"))
teacher_35b_ep_size = int(os.environ.get("TEACHER_35B_EP_SIZE", str(min(8, num_workers))))
max_prompt_length = int(os.environ.get("MAX_PROMPT_LENGTH", "1024"))
max_response_length = int(os.environ.get("MAX_RESPONSE_LENGTH", "2048"))
pack_max_length = int(os.environ.get("PACK_MAX_LENGTH", "4096"))
train_optimizer_steps = int(os.environ.get("OPTIMIZER_STEPS", "1"))
enable_evaluate = bool(eval_meta_data_path)
evaluate_step = int(os.environ.get("EVALUATE_STEP", "16"))
eval_prompt_repeat_k = 1
fp32_lm_head = os.environ.get("FP32_LM_HEAD", "0") == "1"

resources = AcceleratorResourcesConfig(
    accelerator="GPU",
    num_workers=num_workers,
    num_cpus_per_worker=12,
    cpu_memory_per_worker=16 * 1024**3,
)

rollout_config = RolloutConfig(
    env=experimental_name,
    device=resources.accelerator,
    model_path=model_path,
    dtype="bfloat16",
    tensor_parallel_size=rollout_tp_size,
    expert_parallel_size=rollout_ep_size,
    gpu_memory_utilization=float(os.environ.get("ROLLOUT_GPU_MEMORY_UTILIZATION", "0.5")),
    context_length=max_prompt_length + max_response_length,
    enable_return_routed_experts=False,
    enable_prefix_caching=False,
    rollout_max_batch_size_per_instance=256,
    fp32_lm_head=fp32_lm_head,
    extra_rollout_config={
        "lmdeploy_backend": "pytorch",
        "lmdeploy_log_level": "INFO",
        "lmdeploy_uvicorn_log_level": "ERROR",
    },
)

# ---------------------------------------------------------------------------
# Student (Qwen3.5-9B Dense) & Heterogeneous Disk Teachers (27B Dense + 35B-A3B MoE)
# ---------------------------------------------------------------------------
student_model_cfg = _build_dense_qwen35_cfg(
    model_path,
    freeze=False,
    freeze_vision=True,
    only_llm_forward=False,
)
teacher_27b_model_cfg = _build_dense_qwen35_cfg(
    teacher_27b_model_path,
    freeze=True,
    freeze_vision=True,
    only_llm_forward=False,
)
teacher_35b_model_cfg = _build_moe_35b_teacher_cfg(
    ep_size=teacher_35b_ep_size,
    enable_moe_fp8=ENABLE_MOE_FP8,
)

lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0, lr_min=1e-6)
student_fsdp_cfg = FSDPConfig(
    torch_compile=False,
    cpu_offload=False,
    ep_size=1,
    reduce_dtype="float32",
    fp32_lm_head=fp32_lm_head,
)
optim_cfg = AdamWConfig(
    lr=1e-6,
    foreach=False,
    weight_decay=0.1,
    betas=(0.9, 0.98),
    swap_optimizer=os.environ.get("SWAP_OPTIMIZER", "1") == "1",
)

_skip_unused_old_logprobs = os.environ.get("SKIP_UNUSED_OLD_LOGPROBS", "0") == "1"
_distill_extra_kwargs = {}
if "skip_unused_old_logprobs" in DistillationLossConfig.model_fields:
    _distill_extra_kwargs["skip_unused_old_logprobs"] = _skip_unused_old_logprobs
elif _skip_unused_old_logprobs:
    raise ValueError(
        "SKIP_UNUSED_OLD_LOGPROBS=1 requires a branch supporting DistillationLossConfig.skip_unused_old_logprobs"
    )

loss_cfg = DistillationLossConfig(
    policy_loss_cfg={
        "cliprange_high": 0.28,
        "cliprange_low": 0.2,
        "loss_type": "vanilla",
        "clip_ratio_c": 10.0,
        "log_prob_diff_min": -20.0,
        "log_prob_diff_max": 20.0,
    },
    ignore_idx=-100,
    use_kl_loss=False,
    kl_loss_coef=0.0,
    kl_loss_type="low_var_kl",
    mode="chunk",
    chunk_size=512,
    loss_mode="reverse",
    use_policy_gradient=False,
    top_k=top_k,
    log_prob_min_clamp=-10.0,
    loss_max_clamp=10.0,
    task_adv_weight=0.0,
    distillation_loss_weight=1.0,
    **_distill_extra_kwargs,
)
train_worker_cfg = WorkerConfig(
    model_cfg=student_model_cfg,
    load_from=model_path,
    optim_cfg=optim_cfg,
    loss_cfg=loss_cfg,
    lr_cfg=lr_cfg,
    fsdp_cfg=student_fsdp_cfg,
    sp_size=student_sp_size,
    optimizer_steps=train_optimizer_steps,
    pack_max_length=pack_max_length,
)

# ---------------------------------------------------------------------------
# Datasets: GSM8K + Geometry3K
# ---------------------------------------------------------------------------
with open(meta_data_path, encoding="utf-8") as f:
    ds_collections = json.load(f)

train_dataset_cfg = []
for name, data in ds_collections.items():
    for annotation in _as_list(data["annotation"]):
        train_dataset_cfg.append(
            {
                "dataset": DatasetConfig(
                    name=name,
                    anno_path=annotation,
                    media_root=data.get("media_root", ""),
                    sample_ratio=data.get("sample_ratio", 1.0),
                    class_name="VLMJsonlDataset",
                ),
                "tokenize_fn": RLQwen3VLTokenizeFnConfig(
                    processor_path=model_path,
                    max_length=max_prompt_length,
                    system_message=data.get("system_message", None),
                    chat_template="qwen3.5-vl",
                    add_generation_prompt=True,
                    enable_thinking=True,
                ),
            }
        )

dataloader_cfg = DataloaderConfig(
    dataset_config_list=train_dataset_cfg,
    num_workers=4,
    pack_max_length=pack_max_length,
    collator="fake_collator",
    pack_level="none",
)
sampler_config = SamplerConfig(
    dataloader_cfg=dataloader_cfg,
    prompt_repeat_k=prompt_repeat_k,
)
training_sample_params = SampleParams(
    max_tokens=max_response_length,
    top_k=0,
    top_p=1.0,
    temperature=1.0,
    min_tokens=0,
    skip_special_tokens=False,
    return_logprob=True,
    return_token_ids=True,
    return_routed_experts=False,
)
agent_loop_config = SingleTurnAgentLoopConfig(
    hf_checkpoint=model_path,
    sample_params=training_sample_params,
)
judger_config = ComposedJudgerConfig(
    branches={
        "openai/gsm8k": GSM8KJudgerConfig(
            judger_name="openai/gsm8k",
            cpu_resources=CPUResourcesConfig(num_workers=1, num_cpus_per_worker=1),
        ),
        "hiyouga/geometry3k": GEO3KJudgerConfig(
            cpu_resources=CPUResourcesConfig(num_workers=1, num_cpus_per_worker=1),
        ),
    }
)
agent_loop_manager_cfg = AgentLoopManagerConfig(
    tasks=TaskSpecConfig(
        task_name="train_task",
        agent_loop_config=agent_loop_config,
        judger_config=judger_config,
        produce_strategy_config=SyncProduceStrategyConfig(),
        sampler_config=sampler_config,
    ),
)

eval_agent_loop_manager_cfg = None
evaluator_config = None
if enable_evaluate:
    with open(eval_meta_data_path, encoding="utf-8") as f:
        eval_ds_collections = json.load(f)

    eval_dataset_cfg = []
    for name, data in eval_ds_collections.items():
        for annotation in _as_list(data["annotation"]):
            eval_dataset_cfg.append(
                {
                    "dataset": DatasetConfig(
                        name=name,
                        anno_path=annotation,
                        media_root=data.get("media_root", ""),
                        sample_ratio=data.get("sample_ratio", 1.0),
                        class_name="VLMJsonlDataset",
                    ),
                    "tokenize_fn": RLQwen3VLTokenizeFnConfig(
                        processor_path=model_path,
                        max_length=max_prompt_length,
                        system_message=data.get("system_message", None),
                        chat_template="qwen3.5-vl",
                        add_generation_prompt=True,
                        enable_thinking=True,
                    ),
                }
            )

    eval_dataloader_cfg = DataloaderConfig(
        dataset_config_list=eval_dataset_cfg,
        num_workers=4,
        pack_max_length=pack_max_length,
        collator="fake_collator",
        pack_level="none",
    )
    eval_sampler_config = SamplerConfig(
        dataloader_cfg=eval_dataloader_cfg,
        prompt_repeat_k=eval_prompt_repeat_k,
    )
    eval_agent_loop_manager_cfg = AgentLoopManagerConfig(
        tasks=TaskSpecConfig(
            task_name="eval_task",
            agent_loop_config=SingleTurnAgentLoopConfig(
                hf_checkpoint=model_path,
                sample_params=training_sample_params,
            ),
            judger_config=judger_config,
            sampler_config=eval_sampler_config,
        ),
    )
    evaluator_config = EvaluatorConfig(compute_metric_func=mopd_compute_metric)

# ---------------------------------------------------------------------------
# DistillationConfig: disk-resident heterogeneous Teachers + prefetch
# ---------------------------------------------------------------------------
distillation_config = DistillationConfig(
    loss_config=loss_cfg,
    train_teacher_prefetch=os.environ.get("TEACHER_PREFETCH", "1") == "1",
    teachers=[
        TrainTeacherConfig(
            name="gsm8k_teacher_27b",
            model_path=teacher_27b_model_path,
            model_cfg=teacher_27b_model_cfg,
            residency="disk",
            fsdp_cfg=FSDPConfig(
                torch_compile=False,
                cpu_offload=False,
                ep_size=1,
                reduce_dtype="float32",
                fp32_lm_head=fp32_lm_head,
                recompute_ratio=0,
                vision_recompute_ratio=0,
                requires_grad=False,
            ),
        ),
        TrainTeacherConfig(
            name="geo3k_teacher_35b_a3b",
            model_path=teacher_35b_model_path,
            model_cfg=teacher_35b_model_cfg,
            residency="disk",
            fsdp_cfg=FSDPConfig(
                torch_compile=False,
                cpu_offload=False,
                ep_size=teacher_35b_ep_size,
                reduce_dtype="float32",
                fp32_lm_head=fp32_lm_head,
                recompute_ratio=0,
                vision_recompute_ratio=0,
                requires_grad=False,
            ),
        ),
    ],
    data_source_teacher_map={
        "openai/gsm8k": "gsm8k_teacher_27b",
        "hiyouga/geometry3k": "geo3k_teacher_35b_a3b",
    },
)

trainer = RLColocateTrainerConfig(
    resources=resources,
    train_worker_cfg=train_worker_cfg,
    rollout_config=rollout_config,
    tokenizer_path=model_path,
    replay_buffer_config=SyncReplayBufferConfig(),
    agent_loop_manager_cfg=agent_loop_manager_cfg,
    eval_agent_loop_manager_cfg=eval_agent_loop_manager_cfg,
    evaluator_config=evaluator_config,
    load_from=model_path,
    train_batch_size=train_batch_size,
    advantage_estimator_config=GRPOAdvantageConfig(eps=1e-8),
    distillation_config=distillation_config,
    enable_evaluate=enable_evaluate,
    enable_initial_evaluate=enable_evaluate,
    evaluate_step=evaluate_step,
    total_train_steps=total_train_steps,
    total_epochs=total_epochs,
    work_dir=work_dir,
    exp_tracker="jsonl",
    seed=1234,
    debug_rollout=False,
)
