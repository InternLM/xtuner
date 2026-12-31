"""Colocated multimodal reasoning PPO baseline for Qwen3.5-35B-A3B on Science-VL + ZeroBench-Gold.

需设置: WORK_DIR, MODEL_PATH, DATA_PATH
可选: EVAL_DATA_PATH, TRAINKIT_SRC, WORLD_SIZE, TOTAL_TRAIN_STEPS, EVALUATE_STEP,
     GLOBAL_BATCH_SIZE, PROMPT_REPEAT_K, PPO_FREEZE_VISION, PPO_FREEZE_PROJECTOR
DATA_PATH 与 EVAL_DATA_PATH 为纯多模多数据源 JSON 清单（含 science_vl 与 zerobench），
判分直接复用交付 v7 算法侧确定性规则判分器（trainkit.rl: VLRuleJudgerConfig + GoldRuleJudgerConfig）。
"""

import json
import os
import sys
from copy import deepcopy
from pathlib import Path

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.data_proto.rl_data import SampleParams
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLQwen3VLTokenizeFnConfig
from xtuner.v1.model import Qwen3_5_VLMoE35BA3Config
from xtuner.v1.rl.advantage import DecoupledGAEAdvantageConfig
from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.agent_loop_manager import (
    AgentLoopManagerConfig,
    AsyncProduceStrategyConfig,
    SamplerConfig,
    TaskSpecConfig,
)
from xtuner.v1.rl.evaluator import EvaluatorConfig
from xtuner.v1.rl.judger import ComposedJudgerConfig
from xtuner.v1.rl.loss import CriticLossConfig, GRPOLossConfig
from xtuner.v1.rl.replay_buffer import AsyncReplayBufferConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer import CriticWorkerConfig, WorkerConfig
from xtuner.v1.rl.utils import AcceleratorResourcesConfig
from xtuner.v1.train.rl_trainer import RLColocateTrainerConfig


work_dir = os.environ["WORK_DIR"]
model_path = os.environ["MODEL_PATH"]
meta_data_path = os.environ["DATA_PATH"]
eval_meta_data_path = os.environ.get("EVAL_DATA_PATH", "")
NNODE = int(os.environ.get("WORLD_SIZE", "1"))

_default_trainkit = Path(meta_data_path).resolve().parent / "code-snapshot-v7" / "trainkit" / "src"
trainkit_src = os.environ.get("TRAINKIT_SRC", str(_default_trainkit))
if os.path.isdir(trainkit_src) and trainkit_src not in sys.path:
    sys.path.insert(0, trainkit_src)

from trainkit.rl.local_verifiers import GoldRuleJudgerConfig  # noqa: E402
from trainkit.rl.vl_judger import VLRuleJudgerConfig  # noqa: E402


DATA_SOURCE_TO_JUDGER = {
    "zerobench_gold_numeric": {"gold_rule": 1.0},
    "zerobench_gold_counting": {"gold_rule": 1.0},
    "vl_microvqa_assay": {"vl_rule": 1.0},
    "vl_microvqa_em": {"vl_rule": 1.0},
    "vl_microvqa_fluo": {"vl_rule": 1.0},
    "vl_microvqa_histo": {"vl_rule": 1.0},
    "vl_microvqa_light": {"vl_rule": 1.0},
    "vl_sfe_astro": {"vl_rule": 1.0},
    "vl_sfe_earth": {"vl_rule": 1.0},
    "vl_scidoc_rule": {"vl_rule": 1.0},
}

DATA_SOURCE_TO_EVAL_DOMAIN = {
    "zerobench_gold_numeric": "zerobench",
    "zerobench_gold_counting": "zerobench",
    "vl_microvqa_assay": "science_vl",
    "vl_microvqa_em": "science_vl",
    "vl_microvqa_fluo": "science_vl",
    "vl_microvqa_histo": "science_vl",
    "vl_microvqa_light": "science_vl",
    "vl_sfe_astro": "science_vl",
    "vl_sfe_earth": "science_vl",
    "vl_scidoc_rule": "science_vl",
}


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _parse_bool(raw: str, default: bool) -> bool:
    if not raw:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _set_head_type(config, head_type: str):
    if hasattr(config, "text_config"):
        config.text_config.head_config.type = head_type
    else:
        config.head_config.type = head_type
    return config


def vl_ppo_compute_metric(samples):
    """Emit overall pure-multimodal accuracy and per-domain accuracy (eval/science_vl/acc, eval/zerobench/acc)."""
    scores_by_domain: dict[str, list[float]] = {"science_vl": [], "zerobench": []}
    for sample in samples:
        data_source = sample.extra_fields.get("origin_data_source")
        domain = DATA_SOURCE_TO_EVAL_DOMAIN.get(data_source)
        if domain is None:
            raise ValueError(f"Unexpected evaluation data source: {data_source!r}")
        reward = sample.reward or {}
        if "raw_score" in reward:
            acc_val = float(reward["raw_score"])
        elif "acc" in reward:
            acc_val = float(bool(reward["acc"]))
        elif "score" in reward:
            acc_val = 1.0 if float(reward["score"]) > 0.0 else 0.0
        else:
            raise ValueError(f"Missing reward accuracy/score for evaluation data source: {data_source!r}")
        scores_by_domain[domain].append(acc_val)

    all_scores = [score for scores in scores_by_domain.values() for score in scores]
    metrics = {"accuracy": sum(all_scores) / len(all_scores)}
    for domain, domain_scores in scores_by_domain.items():
        if domain_scores:
            metrics[f"{domain}/acc"] = sum(domain_scores) / len(domain_scores)
    return metrics


def _build_judger():
    return ComposedJudgerConfig(
        branches={
            "gold_rule": GoldRuleJudgerConfig(judger_name="gold_rule"),
            "vl_rule": VLRuleJudgerConfig(judger_name="vl_rule"),
        }
    )


def _build_dataset_cfg(meta_path: str, model_path: str, max_prompt_length: int, ignore_multimodal_info: bool = False):
    with open(meta_path, encoding="utf-8") as f:
        ds_collections = json.load(f)
    dataset_cfg = []
    for name, data in ds_collections.items():
        for annotation in _as_list(data["annotation"]):
            dataset_cfg.append(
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
                        ignore_multimodal_info=ignore_multimodal_info,
                        data_judger_mapping=DATA_SOURCE_TO_JUDGER,
                    ),
                }
            )
    return dataset_cfg


experimental_name = "ppo_qwen35_35b_a3b_vl_colocate"
total_train_steps = int(os.environ.get("TOTAL_TRAIN_STEPS", "16"))
evaluate_step = int(os.environ.get("EVALUATE_STEP", "16"))
enable_evaluate = bool(eval_meta_data_path)
train_optimizer_steps = 8
critic_num_passes = 2
critic_optimizer_steps = 8
actor_lr = 1e-6
critic_lr = 5e-6
actor_lr_warmup_updates = 16
critic_lr_warmup_updates = 16
actor_scheduler_steps = total_train_steps * train_optimizer_steps
critic_scheduler_steps = total_train_steps * critic_num_passes * critic_optimizer_steps
train_batch_size = int(os.environ.get("GLOBAL_BATCH_SIZE", "32"))
prompt_repeat_k = int(os.environ.get("PROMPT_REPEAT_K", "4"))
rollout_tp_size = 1
rollout_ep_size = 2
train_ep_size = 2
max_prompt_length = 4096
max_response_length = 4096
pack_max_length = 8192
sp_size = 1
swap_optimizer = True
freeze_vision = _parse_bool(os.environ.get("PPO_FREEZE_VISION", ""), default=False)
freeze_projector = _parse_bool(os.environ.get("PPO_FREEZE_PROJECTOR", ""), default=False)

resources = AcceleratorResourcesConfig(
    accelerator="GPU",
    num_workers=8 * NNODE,
    num_cpus_per_worker=12,
    cpu_memory_per_worker=16 * 1024**3,
)

rollout_config = RolloutConfig(
    fp32_lm_head=True,
    env=experimental_name,
    device=resources.accelerator,
    model_path=model_path,
    dtype="bfloat16",
    tensor_parallel_size=rollout_tp_size,
    expert_parallel_size=rollout_ep_size,
    gpu_memory_utilization=0.4,
    context_length=max_response_length + max_prompt_length,
    enable_return_routed_experts=True,
    skip_load_weights=True,
    weight_transport_type="ipc",
)

judger_config = _build_judger()
eval_judger_config = _build_judger()

actor_lr_cfg = LRConfig(lr_type="constant", warmup_ratio=actor_lr_warmup_updates, lr_min=actor_lr)
critic_lr_cfg = LRConfig(lr_type="constant", warmup_ratio=critic_lr_warmup_updates, lr_min=critic_lr)
fsdp_cfg = FSDPConfig(
    torch_compile=False,
    cpu_offload=False,
    ep_size=train_ep_size,
    fp32_lm_head=True,
    fp32_value_head=True,
)

model_cfg = Qwen3_5_VLMoE35BA3Config(freeze_vision=freeze_vision, freeze_projector=freeze_projector)
model_cfg.float8_cfg = None
model_cfg.compile_cfg = False
model_cfg.vision_config.compile_cfg = False
model_cfg.projector_config.compile_cfg = False
model_cfg.text_config.compile_cfg = False
model_cfg.text_config.ep_size = train_ep_size
model_cfg.text_config.balancing_loss_cfg = None
model_cfg.text_config.z_loss_cfg = None
model_cfg.text_config.freeze_routers = True
model_cfg.text_config.mtp_config = None

optim_cfg = AdamWConfig(
    lr=actor_lr,
    betas=(0.9, 0.95),
    max_grad_norm=1.0,
    weight_decay=0.1,
    foreach=False,
    skip_grad_norm_threshold=5.0,
    eps=1e-15,
    swap_optimizer=swap_optimizer,
)
loss_cfg = GRPOLossConfig(
    policy_loss_cfg=dict(
        cliprange_high=0.28,
        cliprange_low=0.2,
        loss_type=os.environ.get("LOSS_TYPE", "mask_pg"),
        clip_ratio_c=3.0,
        log_prob_diff_min=-20.0,
        log_prob_diff_max=20.0,
    ),
    ignore_idx=-100,
    use_kl_loss=False,
    kl_loss_coef=0.0,
    kl_loss_type="low_var_kl",
    mode=os.environ.get("LOSS_MODE", "chunk"),
    chunk_size=512,
    rollout_is=RolloutImportanceSampling(
        rollout_is_level="token",
        rollout_is_mode="both",
        rollout_is_threshold=(5, 0),
        rollout_is_mask_threshold=(5, 0.5),
        rollout_is_veto_threshold=(5, 0),
    ),
)

actor_model_cfg = _set_head_type(deepcopy(model_cfg), "lm_head")
critic_model_cfg = _set_head_type(deepcopy(model_cfg), "value_head")
critic_model_cfg.text_config.mesh_prefix = "critic"

critic_cfg = CriticWorkerConfig(
    model_cfg=critic_model_cfg,
    load_from=model_path,
    optim_cfg=AdamWConfig(
        lr=critic_lr,
        betas=(0.9, 0.95),
        max_grad_norm=10.0,
        weight_decay=0.1,
        foreach=False,
        eps=1e-15,
        swap_optimizer=swap_optimizer,
    ),
    loss_cfg=CriticLossConfig(cliprange_value=0.6, ignore_idx=-100),
    lr_cfg=critic_lr_cfg,
    num_passes=critic_num_passes,
    optimizer_steps_per_pass=critic_optimizer_steps,
    scheduler_steps=critic_scheduler_steps,
)
train_worker_cfg = WorkerConfig(
    model_cfg=actor_model_cfg,
    load_from=model_path,
    optim_cfg=optim_cfg,
    loss_cfg=loss_cfg,
    lr_cfg=actor_lr_cfg,
    fsdp_cfg=fsdp_cfg,
    sp_size=sp_size,
    optimizer_steps=train_optimizer_steps,
    scheduler_steps=actor_scheduler_steps,
    pack_max_length=pack_max_length,
    critic_cfg=critic_cfg,
    pack_strategy="lpt",
)

train_dataset_cfg = _build_dataset_cfg(meta_data_path, model_path, max_prompt_length, ignore_multimodal_info=False)
dataloader_cfg = DataloaderConfig(
    dataset_config_list=train_dataset_cfg,
    pack_max_length=pack_max_length,
    collator="fake_collator",
    pack_level="none",
    num_workers=4,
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
    return_routed_experts=True,
)
agent_loop_config = SingleTurnAgentLoopConfig(
    hf_checkpoint=model_path,
    sample_params=training_sample_params,
)
produce_strategy_config = AsyncProduceStrategyConfig(
    over_sample_threshold=1.0,
    enable_partial_rollout=True,
    max_staleness=1,
    max_token_staleness=None,
    tail_batch_trigger_size=-1,
)
agent_loop_manager_cfg = AgentLoopManagerConfig(
    tasks=TaskSpecConfig(
        task_name="train_task",
        agent_loop_config=agent_loop_config,
        judger_config=judger_config,
        produce_strategy_config=produce_strategy_config,
        sampler_config=sampler_config,
    ),
)

if enable_evaluate:
    eval_dataset_cfg = _build_dataset_cfg(
        eval_meta_data_path, model_path, max_prompt_length, ignore_multimodal_info=True
    )
    eval_dataloader_cfg = DataloaderConfig(
        dataset_config_list=eval_dataset_cfg,
        pack_max_length=pack_max_length,
        collator="fake_collator",
        pack_level="none",
        num_workers=4,
    )
    eval_sampler_config = SamplerConfig(
        dataloader_cfg=eval_dataloader_cfg,
        prompt_repeat_k=1,
    )
    evaluation_sample_params = SampleParams(
        max_tokens=max_response_length,
        top_k=1,
        top_p=1.0,
        temperature=0.0,
        min_tokens=0,
        return_routed_experts=False,
    )
    eval_agent_loop_config = SingleTurnAgentLoopConfig(
        hf_checkpoint=model_path,
        sample_params=evaluation_sample_params,
    )
    eval_agent_loop_manager_cfg = AgentLoopManagerConfig(
        tasks=TaskSpecConfig(
            task_name="eval_task",
            agent_loop_config=eval_agent_loop_config,
            judger_config=eval_judger_config,
            sampler_config=eval_sampler_config,
        ),
    )
    evaluator_config = EvaluatorConfig(compute_metric_func=vl_ppo_compute_metric)
else:
    eval_agent_loop_manager_cfg = None
    evaluator_config = None

trainer = RLColocateTrainerConfig(
    resources=resources,
    train_worker_cfg=train_worker_cfg,
    rollout_config=rollout_config,
    tokenizer_path=model_path,
    replay_buffer_config=AsyncReplayBufferConfig(),
    agent_loop_manager_cfg=agent_loop_manager_cfg,
    eval_agent_loop_manager_cfg=eval_agent_loop_manager_cfg,
    evaluator_config=evaluator_config,
    load_from=model_path,
    total_train_steps=total_train_steps,
    train_batch_size=train_batch_size,
    advantage_estimator_config=DecoupledGAEAdvantageConfig(
        actor_gamma=1.0,
        actor_lambda=1.0,
        actor_length_adaptive_alpha=2.0,
        critic_gamma=1.0,
        critic_lambda=1.0,
        reward_scope="segment",
        normalize_actor_advantage=True,
    ),
    enable_evaluate=enable_evaluate,
    enable_initial_evaluate=enable_evaluate,
    evaluate_step=evaluate_step,
    work_dir=work_dir,
    seed=42,
    debug_rollout=False,
    exp_tracker="jsonl",
)
