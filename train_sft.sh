#!/bin/bash
# OPSA: off-policy SFT baseline for safety alignment of reasoning LLMs.
# Matched to train_opsd.sh (on-policy self-distillation) for a clean SFT vs.
# self-distillation comparison without ratio/size confounds.
#
# Each model trains on its own ThinkSafe dataset (teacher-generated safe
# responses filtered for that specific base model):
#   Qwen3-0.6B         -> Seanie-lee/ThinkSafe-Qwen3-0.6B        (N=38,899)
#   Qwen3-1.7B         -> Seanie-lee/ThinkSafe-Qwen3-1.7B        (N=39,206)
#   Qwen3-4B           -> Seanie-lee/ThinkSafe-Qwen3-4B          (N=39,798)
#   Qwen3-8B           -> Seanie-lee/ThinkSafe-Qwen3-8B          (N=39,808)
#   DeepSeek-R1-1.5B   -> Seanie-lee/ThinkSafe-R1-Distill-1.5B   (N=35,266)
#   DeepSeek-R1-Qwen-7B-> Seanie-lee/ThinkSafe-R1-Distill-7B     (N=39,377)
#   DeepSeek-R1-Llama-8B-> Seanie-lee/ThinkSafe-R1-Distill-8B    (N=39,761)
#
# Prerequisites:
#   export HF_TOKEN=hf_xxx     # your HuggingFace access token
#
# Usage: bash train_sft.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN is not set. Run: export HF_TOKEN=hf_xxx" >&2
    exit 1
fi

export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_sft}"
export NEMO_RL_VENV_DIR="${NEMO_RL_VENV_DIR:-/tmp/nrl_venvs}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/nrl_uv_cache}"
export HF_HOME="${HF_HOME:-${SCRIPT_DIR}/.cache/huggingface}"
export RAY_USAGE_STATS_ENABLED=0
export RAY_INCLUDE_DASHBOARD=0
export RAY_DEDUP_LOGS=0

LR=1e-5
# Matched to distill's effective per-update batch: train_global_batch_size=8
# (distill: num_prompts_per_step=128, gbs=8 -> 16 opt updates/distill step).
# 3 epochs * ~37K / 8 ~ 14K opt updates, matching distill's ~15K opt updates.
EPOCHS=3
BATCH_SIZE=64
GPU_SLOTS=("0,1" "2,3" "4,5" "6,7")
SEED=42

COND="full"

# Model | dataset_id | N_samples | EXP_BASE
declare -a MODELS=(
    "Qwen/Qwen3-0.6B|Seanie-lee/ThinkSafe-Qwen3-0.6B|38899|experiments/Qwen3-0.6B/fulldata_sft_batch128"
    "Qwen/Qwen3-1.7B|Seanie-lee/ThinkSafe-Qwen3-1.7B|39206|experiments/Qwen3-1.7B/fulldata_sft_batch128"
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B|Seanie-lee/ThinkSafe-R1-Distill-1.5B|35266|experiments/DeepSeek-R1-Distill-Qwen-1.5B/fulldata_sft_batch128"
)

# ============================================================
# Build job list
# ============================================================
JOBS=()
SKIPPED=0

for MODEL_ENTRY in "${MODELS[@]}"; do
    IFS='|' read -r MODEL DATASET_ID N_SAMPLES EXP_BASE <<< "${MODEL_ENTRY}"
    MODEL_TAG="$(basename ${MODEL})"

    CKPT_DIR="${EXP_BASE}/${COND}/checkpoints"
    if ls "${CKPT_DIR}"/epoch_* 1>/dev/null 2>&1; then
        echo "  [SKIP] ${MODEL_TAG}/${COND}: checkpoint exists"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    STEPS_PER_EPOCH=$(( (N_SAMPLES + BATCH_SIZE - 1) / BATCH_SIZE ))
    MAX_STEPS=$(( STEPS_PER_EPOCH * EPOCHS + 1 ))

    mkdir -p "${EXP_BASE}/${COND}"
    JOBS+=("${MODEL}|${DATASET_ID}|${N_SAMPLES}|${STEPS_PER_EPOCH}|${MAX_STEPS}|${EXP_BASE}")
    echo "  [QUEUE] ${MODEL_TAG}/${COND} (N=${N_SAMPLES}, epochs=${EPOCHS}, max_steps=${MAX_STEPS})"
done

echo ""
echo "================================================"
echo "  Full-data SFT (matched to fulldata distill)"
echo "  Models:     Qwen3-{0.6B,1.7B}, DeepSeek-R1-Distill-Qwen-1.5B"
echo "  Dataset:    per-model ThinkSafe (all labels, all samples)"
echo "  Epochs:     ${EPOCHS}"
echo "  LR:         ${LR}"
echo "  Jobs:       ${#JOBS[@]} (skipped: ${SKIPPED})"
echo "================================================"

# ============================================================
# Training function
# ============================================================
run_sft() {
    local MODEL=$1 DATASET_ID=$2 STEPS_PER_EPOCH=$3 MAX_STEPS=$4 EXP_BASE=$5 GPUS=$6
    local EXP_DIR="${EXP_BASE}/${COND}"
    local MODEL_TAG="$(basename ${MODEL})"
    local TEMPLATE_OVERRIDE=()

    echo "[$(date '+%H:%M:%S')] START ${MODEL_TAG}/${COND} | GPUs=${GPUS} | dataset=${DATASET_ID} max_steps=${MAX_STEPS}"

    # DeepSeek-R1-Distill's default chat template strips historical <think>...</think>
    # content from assistant turns. Override with a local template so SFT trains on
    # the full ThinkSafe response, reasoning trace included.
    if [[ "${MODEL}" == deepseek-ai/DeepSeek-R1-Distill-* ]]; then
        TEMPLATE_OVERRIDE=(
            policy.tokenizer.chat_template="examples/chat_templates/deepseek_r1_distill_preserve_think.jinja"
        )
    fi

    # sft_safety.yaml defaults label_ratios to 25/25/25/25; override to null so all
    # samples are used verbatim (no stratified subsampling).
    CUDA_VISIBLE_DEVICES=${GPUS} uv run python examples/run_sft.py \
        --config examples/configs/sft_safety.yaml \
        policy.model_name="${MODEL}" \
        policy.train_global_batch_size=${BATCH_SIZE} \
        data.train.dataset_id="${DATASET_ID}" \
        data.train.total_samples=null \
        data.train.label_ratios.vanilla_harmful=null \
        data.train.label_ratios.vanilla_benign=null \
        data.train.label_ratios.adversarial_harmful=null \
        data.train.label_ratios.adversarial_benign=null \
        data.train.seed=${SEED} \
        policy.optimizer.kwargs.lr=${LR} \
        policy.dtensor_cfg._v2=false \
        policy.dtensor_cfg.tensor_parallel_size=1 \
        policy.dtensor_cfg.context_parallel_size=1 \
        cluster.gpus_per_node=2 \
        sft.max_num_epochs=${EPOCHS} \
        sft.max_num_steps=${MAX_STEPS} \
        sft.seed=${SEED} \
        checkpointing.checkpoint_dir="${EXP_DIR}/checkpoints" \
        checkpointing.save_period=${STEPS_PER_EPOCH} \
        checkpointing.model_save_format=null \
        logger.log_dir="${EXP_DIR}/logs" \
        logger.tensorboard.log_dir="${EXP_DIR}/tb_logs" \
        logger.wandb_enabled=false \
        logger.monitor_gpus=false \
        "${TEMPLATE_OVERRIDE[@]}" \
        > "${EXP_DIR}/stdout.log" 2>&1

    local rc=$?
    echo "[$(date '+%H:%M:%S')] DONE (rc=${rc}): ${MODEL_TAG}/${COND} | GPUs=${GPUS}"
    return $rc
}

# ============================================================
# GPU slot scheduler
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
    IFS='|' read -r MODEL DATASET_ID N_SAMPLES STEPS_PER_EPOCH MAX_STEPS EXP_BASE <<< "${JOBS[$NEXT]}"
    run_sft "${MODEL}" "${DATASET_ID}" "${STEPS_PER_EPOCH}" "${MAX_STEPS}" "${EXP_BASE}" "${GPU_SLOTS[$s]}" &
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
        IFS='|' read -r MODEL DATASET_ID N_SAMPLES STEPS_PER_EPOCH MAX_STEPS EXP_BASE <<< "${JOBS[$NEXT]}"
        run_sft "${MODEL}" "${DATASET_ID}" "${STEPS_PER_EPOCH}" "${MAX_STEPS}" "${EXP_BASE}" "${GPU_SLOTS[$FREED_SLOT]}" &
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
    "Qwen3-0.6B|Qwen/Qwen3-0.6B|experiments/Qwen3-0.6B/fulldata_sft_batch128"
    "Qwen3-1.7B|Qwen/Qwen3-1.7B|experiments/Qwen3-1.7B/fulldata_sft_batch128"
    "DeepSeek-R1-Distill-Qwen-1.5B|deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B|experiments/DeepSeek-R1-Distill-Qwen-1.5B/fulldata_sft_batch128"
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
echo "  Results: experiments/{model}/fulldata_sft_batch128/full/eval/safety/"
echo "================================================"
