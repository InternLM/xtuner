#!/bin/bash
export GLM5_2_TINY_MOE_PATH=${CI_SHARE_MODEL}/GLM-5.2-30B
export GLM5_2_MODEL_PATH=${CI_SHARE_MODEL}/GLM-5.2
export GLM_5_3_FLASH_PATH=${CI_SHARE_MODEL}/GLM-5.3-Flash-25B
export QWEN3_VL_MOE_PATH=${CI_SHARE_MODEL}/Qwen3-VL-30B-A3B-Instruct_MOE
export QWEN3_VL_DENSE_PATH=${CI_SHARE_MODEL}/Qwen3-VL-4B-Instruct
export QWEN3_VL_2B_PATH=${CI_SHARE_MODEL}/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203
export QWEN3_5_DENSE_4B_PATH=${CI_SHARE_MODEL}/models--Qwen--Qwen3.5-4B
export INTERN_VL_1B_PATH=${CI_SHARE_MODEL}/InternVL3_5-1B-HF
export VIDEO_ROOT=${CI_SHARE_DATA}/images
export QWEN3_4B_PATH=${CI_SHARE_MODEL}/Qwen3-4B-Instruct-2507
export ROLLOUT_DATA_PATH=${CI_SHARE_DATA}/gsm8k/train.jsonl
export GEO3K_TRAIN_DATA_PATH=${CI_SHARE_DATA}/geometry3k/train.jsonl
export GEO3K_LONGTAIL_DATA_PATH=${CI_SHARE_DATA}/geometry3k/geometry3k_longtail_96.jsonl
export GEO3K_MEDIA_ROOT=${CI_SHARE_DATA}/geometry3k/
export OPD_DATA_PATH=${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_train.json
export OPD_EVAL_DATA_PATH=${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_eval.json
export DEEPSEEK_V3_PATH=${CI_SHARE_MODEL}/DeepSeek-V3.1
export GPT_OSS_MINI_PATH=${CI_SHARE_MODEL}/gpt-oss-20b-bf16
export ROLLOUT_TEST_DATA_PATH=${CI_SHARE_DATA}/gsm8k/test.jsonl
export VERL_ROLLOUT_DATA_PATH=${CI_SHARE_DATA}/verl-rollout-step0.jsonl
export QWEN3_PATH=${CI_SHARE_MODEL}/Qwen3-8B
export QWEN3_VL_PATH=${CI_SHARE_MODEL}/Qwen2.5-VL-3B-Instruct
export QWEN3_MOE_PATH=${CI_SHARE_MODEL}/Qwen3-30B-A3B
export QWEN3_5_MOE_PATH=${CI_SHARE_MODEL}/Qwen3.5-35B-A3B
export QWEN3_MOE_FOPE_PATH=${CI_SHARE_MODEL}/Qwen3_30B_fope_g0.1_sephead
export INTERNS1_DENSE_PATH=${CI_SHARE_MODEL}/intern-s1-mini
export ROLLOUT_MODEL_PATH=${CI_SHARE_MODEL}/Qwen3-8B
export ALPACA_PATH=${CI_SHARE_DATA}/alpaca
export INTERNS1_DATA_META=${CI_SHARE_DATA}/vlm_ci_data.json
export ROLLOUT_DAPO_DATA_PATH=${CI_SHARE_DATA}/rl_test_judger_dapo_math_data.jsonl
export GEO_ROLLOUT_DATA_PATH=${CI_SHARE_DATA}/rl_test_judge_geo_data.jsonl
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export XTUNER_DETERMINISTIC=true
export TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK=0
export XTUNER_USE_LMDEPLOY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPYCACHEPREFIX=/tmp
export TRITON_CACHE_DIR=/tmp/.triton
export PYTEST_ADDOPTS='-o cache_dir=/tmp/.pytest_cache'

# Some DDP test will cost more than 300s, set it to 600 avoid timeout error.
export DISTRIBUTED_TESTS_DEFAULT_TIMEOUT=600

proxy_off
# 内网 pypi 镜像对 regex 2026.11.15/18/19 的 wheel 返回 404（index 有条目、文件缺失），
# 而 transformers==5.17.0 依赖 regex>=2025.10.22，会让下面的 editable install 中断，
# 测试收集阶段因此缺少 transformers.models.glm5_next。
# 镜像基础环境预装的 regex 较旧（2024.11.6），只用上界不会触发升级，必须同时带下界；
# 2026.11.9 是镜像里可用的最高版本。镜像修复后可以删除这一行。
pip install "regex>=2025.10.22,<=2026.11.9"
pip install -e .[all]

TORCH_VERSION=$(python -c "import torch;print(torch.__version__.split('+')[0])")
if [[ $TORCH_VERSION == "2.9.1" ]]; then
    pip install nvidia-cudnn-cu12==9.15.1.9
fi

# 非必要依赖:lagent,指定版本 v1.0.0(@ 46e07b9f)
if [[ -n "${LAGENT:-}" ]]; then
    export PYTHONPATH=${LAGENT}:$PYTHONPATH
fi
# pytest and its Python subprocesses both import mini_agent from the checkout.
export PYTHONPATH="$PWD/plugins:${LM_DEPLOY}:$PYTHONPATH"

# The worker runs with Python -I. Keep its SDK pins outside the training environment.
if [[ -z "${XTUNER_TEST_WORKER_PYTHON:-}" ]]; then
    worker_venv=$(mktemp -d) || exit 1
    python -m venv --without-pip "$worker_venv" || exit 1
    worker_python="$worker_venv/bin/python"
    python -m pip --python "$worker_python" install -r plugins/mini_agent/requirements-worker.txt || exit 1
    python -m pip --python "$worker_python" install --no-deps mini-swe-agent==2.4.6 || exit 1
    worker_site=$("$worker_python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))') || exit 1
    printf '%s\n' "$PWD/plugins" > "$worker_site/mini-agent-source.pth" || exit 1
    export XTUNER_TEST_WORKER_PYTHON="$worker_python"
fi
