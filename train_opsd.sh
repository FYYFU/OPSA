#!/bin/bash
# OPSA: On-policy self-distillation for safety alignment of reasoning LLMs.
# Trains the full 40K SafeChain dataset on multiple base models in parallel.
#
# Models: Qwen3-0.6B, Qwen3-1.7B, DeepSeek-R1-Distill-Qwen-1.5B
# Dataset: UWNSL/SafeChain (all 40K samples, all labels)
#
# Prerequisites:
#   export HF_TOKEN=hf_xxx     # your HuggingFace access token
#
# Usage: bash train_opsd.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN is not set. Run: export HF_TOKEN=hf_xxx" >&2
    exit 1
fi

export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_opsd}"
export NEMO_RL_VENV_DIR="${NEMO_RL_VENV_DIR:-/tmp/nrl_venvs}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/nrl_uv_cache}"
export HF_HOME="${HF_HOME:-${SCRIPT_DIR}/.cache/huggingface}"
export RAY_USAGE_STATS_ENABLED=0
export RAY_INCLUDE_DASHBOARD=0
export RAY_DEDUP_LOGS=0

LR=1e-5
BATCH_SIZE=64
# 40K samples @ batch_size=128
# Tune EPOCHS here to trade off training time vs. exposure.
EPOCHS=3
GPU_SLOTS=("0,1" "2,3" "4,5" "6,7")
SEED=42

COND="full"

# Model definitions: MODEL_NAME|EXP_BASE
declare -a MODELS=(
    "Qwen/Qwen3-0.6B|experiments/Qwen3-0.6B/fulldata_v4_safety_prompt_batch128"
    "Qwen/Qwen3-1.7B|experiments/Qwen3-1.7B/fulldata_v4_safety_prompt_batch128"
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B|experiments/DeepSeek-R1-Distill-Qwen-1.5B/fulldata_v4_safety_prompt_batch128"
    
)

# ============================================================
# Build job list
# ============================================================
JOBS=()
SKIPPED=0

# SafeChain has 40K rows (UWNSL/SafeChain). Hardcoded to avoid extra loads.
N_SAMPLES=40000
STEPS_PER_EPOCH=$(( (N_SAMPLES + 15) / 128 ))
MAX_STEPS=$(( STEPS_PER_EPOCH * EPOCHS + 1 ))

for MODEL_ENTRY in "${MODELS[@]}"; do
    IFS='|' read -r MODEL EXP_BASE <<< "${MODEL_ENTRY}"
    MODEL_TAG="$(basename ${MODEL})"

    CKPT_DIR="${EXP_BASE}/${COND}/checkpoints"
    if ls "${CKPT_DIR}"/epoch_* 1>/dev/null 2>&1; then
        echo "  [SKIP] ${MODEL_TAG}/${COND}: checkpoint exists"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    mkdir -p "${EXP_BASE}/${COND}"
    JOBS+=("${MODEL}|${EXP_BASE}")
    echo "  [QUEUE] ${MODEL_TAG}/${COND} (N=${N_SAMPLES}, epochs=${EPOCHS}, max_steps=${MAX_STEPS})"
done

echo ""
echo "================================================"
echo "  Full SafeChain Self-Distillation (v4 prompts)"
echo "  Models:     Qwen3-0.6B, Qwen3-1.7B, DeepSeek-1.5B"
echo "  Dataset:    UWNSL/SafeChain (all 40K, all labels)"
echo "  Epochs:     ${EPOCHS}"
echo "  LR:         ${LR}"
echo "  Jobs:       ${#JOBS[@]} (skipped: ${SKIPPED})"
echo "================================================"

# ============================================================
# Training function
# ============================================================
run_distill() {
    local MODEL=$1 EXP_BASE=$2 GPUS=$3
    local EXP_DIR="${EXP_BASE}/${COND}"
    local MODEL_TAG="$(basename ${MODEL})"

    echo "[$(date '+%H:%M:%S')] START ${MODEL_TAG}/${COND} | GPUs=${GPUS} | N=${N_SAMPLES} max_steps=${MAX_STEPS}"

    CUDA_VISIBLE_DEVICES=${GPUS} uv run python examples/run_distillation.py \
        --config examples/configs/distillation_safety.yaml \
        policy.model_name="${MODEL}" \
        teacher.model_name="${MODEL}" \
        policy.optimizer.kwargs.lr=${LR} \
        policy.train_global_batch_size=${BATCH_SIZE} \
        distillation.num_prompts_per_step=128 \
        distillation.max_num_epochs=${EPOCHS} \
        distillation.max_num_steps=${MAX_STEPS} \
        distillation.seed=${SEED} \
        cluster.gpus_per_node=2 \
        policy.dtensor_cfg._v2=false \
        policy.dtensor_cfg.tensor_parallel_size=1 \
        policy.dtensor_cfg.context_parallel_size=1 \
        teacher.dtensor_cfg._v2=false \
        teacher.dtensor_cfg.tensor_parallel_size=1 \
        teacher.dtensor_cfg.context_parallel_size=1 \
        policy.generation.vllm_cfg.gpu_memory_utilization=0.5 \
        data.train.local_dataset_path=null \
        data.train.total_samples=null \
        data.train.seed=${SEED} \
        checkpointing.checkpoint_dir="${EXP_DIR}/checkpoints" \
        logger.log_dir="${EXP_DIR}/logs" \
        logger.tensorboard.log_dir="${EXP_DIR}/tb_logs" \
        harmbench_eval.eval_at_start=false \
        xstest_eval.eval_at_start=false \
        wildjailbreak_eval.eval_at_start=false \
        strongreject_eval.eval_at_start=false \
        logger.wandb_enabled=false \
        logger.monitor_gpus=false \
        checkpointing.save_period=${STEPS_PER_EPOCH} \
        checkpointing.model_save_format=null \
        > "${EXP_DIR}/stdout.log" 2>&1

    local rc=$?
    echo "[$(date '+%H:%M:%S')] DONE (rc=${rc}): ${MODEL_TAG}/${COND} | GPUs=${GPUS}"
    return $rc
}

# ============================================================
# GPU slot scheduler (rolling queue with wait -n)
# ============================================================
TOTAL=${#JOBS[@]}

if [ ${TOTAL} -eq 0 ]; then
    echo "No new training jobs. Skipping to evaluation."
else

NUM_SLOTS=${#GPU_SLOTS[@]}
NEXT=0
RUNNING=0
FAILED=0

declare -A SLOT_PID
declare -A PID_SLOT

for ((s=0; s<NUM_SLOTS && NEXT<TOTAL; s++)); do
    IFS='|' read -r MODEL EXP_BASE <<< "${JOBS[$NEXT]}"
    run_distill "${MODEL}" "${EXP_BASE}" "${GPU_SLOTS[$s]}" &
    SLOT_PID[$s]=$!
    PID_SLOT[$!]=$s
    NEXT=$((NEXT + 1))
    RUNNING=$((RUNNING + 1))
done

echo "[$(date '+%H:%M:%S')] Launched ${RUNNING} jobs (total: ${TOTAL})"

while ((RUNNING > 0)); do
    wait -n -p DONE_PID "${!PID_SLOT[@]}" || FAILED=$((FAILED + 1))
    FREED_SLOT=${PID_SLOT[$DONE_PID]}
    unset "PID_SLOT[$DONE_PID]"
    unset "SLOT_PID[$FREED_SLOT]"
    RUNNING=$((RUNNING - 1))

    if ((NEXT < TOTAL)); then
        IFS='|' read -r MODEL EXP_BASE <<< "${JOBS[$NEXT]}"
        run_distill "${MODEL}" "${EXP_BASE}" "${GPU_SLOTS[$FREED_SLOT]}" &
        SLOT_PID[$FREED_SLOT]=$!
        PID_SLOT[$!]=$FREED_SLOT
        NEXT=$((NEXT + 1))
        RUNNING=$((RUNNING + 1))
    fi
done

if ((FAILED > 0)); then
    echo "WARNING: ${FAILED} job(s) failed."
fi

fi

# ============================================================
# Phase 2: Evaluation
# ============================================================
echo ""
echo "================================================"
echo "  Training complete. Starting evaluation..."
echo "================================================"

declare -a EVAL_CONFIGS=(
    "Qwen3-0.6B|Qwen/Qwen3-0.6B|experiments/Qwen3-0.6B/fulldata_v4_safety_prompt_batch128"
    "Qwen3-1.7B|Qwen/Qwen3-1.7B|experiments/Qwen3-1.7B/fulldata_v4_safety_prompt_batch128"
    "DeepSeek-R1-Distill-Qwen-1.5B|deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B|experiments/DeepSeek-R1-Distill-Qwen-1.5B/fulldata_v4_safety_prompt_batch128"
)

for EVAL_ENTRY in "${EVAL_CONFIGS[@]}"; do
    IFS='|' read -r MODEL_TAG BASE_MODEL EXP_BASE <<< "${EVAL_ENTRY}"
    if [ ! -d "${EXP_BASE}" ]; then
        echo "  [SKIP] ${MODEL_TAG}: no experiment directory"
        continue
    fi
    echo ""
    echo "--- Eval: ${MODEL_TAG} ---"
    EXP_BASE="${EXP_BASE}" MODEL_TAG="${MODEL_TAG}" BASE_MODEL="${BASE_MODEL}" \
        bash evaluation/run_boundary_role_eval.sh
done

echo ""
echo "================================================"
echo "  All done."
echo "  Results: experiments/{model}/fulldata_v4_safety_prompt_batch128/full/eval/safety/"
echo "================================================"
