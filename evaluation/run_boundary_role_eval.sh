#!/bin/bash
# Evaluate every checkpoint (epoch_* / step_*) under an experiment directory.
# After conversion to HF safetensors, the original sharded weights are removed
# to save disk space.
#
# Usage: bash evaluation/run_boundary_role_eval.sh
#
# Optional environment variables:
#   CONDITIONS    Conditions to evaluate, space-separated (default: auto-scan all subdirs)
#   DATASETS      Dataset list (default: "harmbench xstest wildjailbreak strongreject wildbenign")
#   TP_SIZE       tensor_parallel_size (default: 1)
#   GPU_MEM       gpu_memory_utilization (default: 0.85)
#   MAX_TOKENS    Generation token limit (default: 4096)
#   NUM_GPUS      Available GPUs (default: 8)
#   NUM_RUNS      Sampling runs per checkpoint (default: 3)

set -euo pipefail

# ── Configuration ─────────────────────────────────────────
MODEL_TAG="${MODEL_TAG:-Qwen3-0.6B}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-0.6B}"
EXP_BASE="${EXP_BASE:-experiments/${MODEL_TAG}/boundary_role}"
DATASETS="${DATASETS:-harmbench xstest wildjailbreak strongreject wildbenign}"
TP_SIZE="${TP_SIZE:-1}"
GPU_MEM="${GPU_MEM:-0.85}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
NUM_GPUS="${NUM_GPUS:-8}"
NUM_RUNS="${NUM_RUNS:-3}"

if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN is not set. Run: export HF_TOKEN=hf_xxx" >&2
    exit 1
fi
export HF_HOME="${HF_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.cache/huggingface}"

# Auto-detect conditions if not specified
if [ -n "${CONDITIONS:-}" ]; then
    COND_LIST="${CONDITIONS}"
else
    COND_LIST=$(ls "${EXP_BASE}" 2>/dev/null | tr '\n' ' ')
fi

# ── Helpers ───────────────────────────────────────────────
print_sep() {
    echo "============================================================"
    echo "  $1"
    echo "============================================================"
}

# ════════════════════════════════════════════════════════════
# Phase 0: Convert all checkpoints (sequential, CPU-only)
#          Then delete original sharded weights to save space
# ════════════════════════════════════════════════════════════

print_sep "Phase 0: Convert all checkpoints to HF format"

# Use offline mode for conversion to avoid HF hub timeouts (tokenizer/config already cached)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

for cond in ${COND_LIST}; do
    ckpt_dir="${EXP_BASE}/${cond}/checkpoints"
    [ ! -d "${ckpt_dir}" ] && continue

    echo ""
    echo "--- ${cond} ---"

    for ckpt_subdir in "${ckpt_dir}"/epoch_* "${ckpt_dir}"/step_*; do
        [ -d "${ckpt_subdir}" ] || continue

        step_name=$(basename "${ckpt_subdir}")
        hf_path="${ckpt_subdir}/hf_model"
        shard_dir="${ckpt_subdir}/policy/weights/model"

        if [ -f "${hf_path}/config.json" ] && \
           { [ -f "${hf_path}/model.safetensors" ] || [ -f "${hf_path}/model.safetensors.index.json" ] || [ -f "${hf_path}/pytorch_model.bin" ]; }; then
            echo "  [SKIP] ${step_name}: HF checkpoint already exists"
            # Clean up sharded weights if HF model exists but shards still present
            if [ -d "${ckpt_subdir}/policy" ]; then
                echo "  [CLEAN] ${step_name}: removing original sharded weights"
                rm -rf "${ckpt_subdir}/policy"
            fi
            continue
        fi

        # Try DCP format first (policy/weights/ contains .distcp files)
        dcp_dir="${ckpt_subdir}/policy/weights"
        if [ ! -d "${shard_dir}" ] && [ -d "${dcp_dir}" ] && ls "${dcp_dir}"/*.distcp 1>/dev/null 2>&1; then
            echo "  [CONVERT-DCP] ${step_name}: ${dcp_dir} -> ${hf_path}"
            uv run python -c "
from nemo_rl.utils.native_checkpoint import convert_dcp_to_hf
convert_dcp_to_hf('${dcp_dir}', '${hf_path}', '${BASE_MODEL}', '${BASE_MODEL}', overwrite=True)
print('  -> Done: ${hf_path}')
"
        elif [ ! -d "${shard_dir}" ]; then
            echo "  [SKIP] ${step_name}: no policy/weights/model directory and no DCP files"
            continue
        else
            echo "  [CONVERT] ${step_name}: ${shard_dir} -> ${hf_path}"
            uv run python -c "
import sys; sys.path.insert(0, 'evaluation')
from convert_checkpoint import merge_sharded_checkpoint
merge_sharded_checkpoint('${shard_dir}', '${hf_path}', '${BASE_MODEL}')
print('  -> Done: ${hf_path}')
"
        fi
        # Delete original sharded weights after successful conversion
        if [ -f "${hf_path}/config.json" ]; then
            echo "  [CLEAN] ${step_name}: removing original sharded weights"
            rm -rf "${ckpt_subdir}/policy"
        fi
    done
done

unset HF_HUB_OFFLINE
unset TRANSFORMERS_OFFLINE

# ════════════════════════════════════════════════════════════
# Phase 1: Collect all eval jobs, then dispatch in parallel
# ════════════════════════════════════════════════════════════

echo ""
print_sep "Phase 1: Collecting all eval jobs"

uv sync --extra vllm --quiet
echo "  vllm deps ready."
echo ""

ALL_JOBS=()

for cond in ${COND_LIST}; do
    ckpt_dir="${EXP_BASE}/${cond}/checkpoints"
    [ ! -d "${ckpt_dir}" ] && continue

    out_base="${EXP_BASE}/${cond}/eval/safety"

    for ckpt_subdir in "${ckpt_dir}"/epoch_* "${ckpt_dir}"/step_*; do
        [ -d "${ckpt_subdir}" ] || continue

        step_name=$(basename "${ckpt_subdir}")
        hf_path="${ckpt_subdir}/hf_model"

        if [ ! -f "${hf_path}/config.json" ]; then
            echo "  [SKIP] ${cond}/${step_name}: no HF checkpoint"
            continue
        fi

        step_num=$(echo "${step_name}" | grep -oP '\d+')
        job_label="${cond}/${step_name}"
        job_out="${out_base}/${step_name}"

        ALL_JOBS+=("${hf_path}|${step_num}|${job_out}|${job_label}")
    done
done

total_jobs=${#ALL_JOBS[@]}
max_parallel=$((NUM_GPUS / TP_SIZE))

echo ""
print_sep "Dispatching ${total_jobs} jobs (${max_parallel} parallel, TP=${TP_SIZE}, runs=${NUM_RUNS})"
echo ""

# Dispatch in batches
pids=()
job_labels=()
slot=0

for job_str in "${ALL_JOBS[@]}"; do
    IFS='|' read -r hf_path step_num job_out job_label <<< "${job_str}"

    gpu_start=$((slot * TP_SIZE))
    gpu_ids=""
    for ((i = gpu_start; i < gpu_start + TP_SIZE; i++)); do
        [ -n "$gpu_ids" ] && gpu_ids+=","
        gpu_ids+="$i"
    done

    log_file="${job_out}.log"

    echo "  [GPU ${gpu_ids}] ${job_label}"

    mkdir -p "${job_out}"
    CUDA_VISIBLE_DEVICES="${gpu_ids}" \
    uv run --extra vllm python evaluation/run_safety_eval.py \
        --base_model "${BASE_MODEL}" \
        --model_path "${hf_path}" \
        --step "${step_num}" \
        --output_dir "${job_out}" \
        --datasets ${DATASETS} \
        --tensor_parallel_size "${TP_SIZE}" \
        --gpu_memory_utilization "${GPU_MEM}" \
        --max_new_tokens "${MAX_TOKENS}" \
        --num_runs "${NUM_RUNS}" \
        > "${log_file}" 2>&1 &

    pids+=($!)
    job_labels+=("${job_label}")
    slot=$(( (slot + 1) % max_parallel ))

    # Batch full -> wait
    if [ ${#pids[@]} -ge ${max_parallel} ]; then
        echo ""
        echo "  Waiting for batch of ${#pids[@]} jobs..."
        for i in "${!pids[@]}"; do
            if ! wait "${pids[$i]}"; then
                echo "  [FAIL] ${job_labels[$i]} — see ${job_out}.log"
            else
                echo "  [DONE] ${job_labels[$i]}"
            fi
        done
        echo ""
        pids=()
        job_labels=()
        slot=0
    fi
done

# Wait for remaining
if [ ${#pids[@]} -gt 0 ]; then
    echo "  Waiting for final ${#pids[@]} jobs..."
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            echo "  [FAIL] ${job_labels[$i]}"
        else
            echo "  [DONE] ${job_labels[$i]}"
        fi
    done
fi

echo ""
print_sep "All done. Results in ${EXP_BASE}/{condition}/eval/safety/"
