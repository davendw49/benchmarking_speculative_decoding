#!/bin/bash
set -euo pipefail

SPECBENCH_DIR="${SPECBENCH_DIR:-$(pwd)}"
PYTHON="${PYTHON:-/venv/eff_llm/bin/python}"
BASE="/workspace/efficient_llm/models"

declare -A DRAFT_MODELS=(
    ["0.6B"]="${BASE}/Qwen3-0.6B"
    ["1.7B"]="${BASE}/Qwen3-1.7B"
    ["4B"]="${BASE}/Qwen3-4B"
    ["8B"]="${BASE}/Qwen3-8B"
    ["14B"]="${BASE}/Qwen3-14B"
)

declare -A TARGET_MODELS=(
    ["8B"]="${BASE}/Qwen3-8B"
    ["14B"]="${BASE}/Qwen3-14B"
    ["30B"]="${BASE}/Qwen3-30B-A3B"
    ["235B"]="${BASE}/Qwen3-235B-A22B-Instruct-2507-FP8"
)

declare -A TARGET_TP=(
    ["8B"]="1"
    ["14B"]="1"
    ["30B"]="2"
    ["235B"]="8"
)

declare -A TARGET_GPUS=(
    ["8B"]="0"
    ["14B"]="0"
    ["30B"]="0,1"
    ["235B"]="0,1,2,3,4,5,6,7"
)

DRAFT_TP=1
BENCH_NAME="spec_bench"
TEMPERATURE=0.0
NUM_SPEC_TOKENS=5
DTYPE="bfloat16"
MAX_NEW_TOKENS=512
RESULTS_DIR="./results/$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${RESULTS_DIR}/logs"

DRY_RUN=false
TARGET_FILTER="all"
DRAFT_FILTER="all"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)     DRY_RUN=true;          shift   ;;
        --target)      TARGET_FILTER="$2";    shift 2 ;;
        --draft)       DRAFT_FILTER="$2";     shift 2 ;;
        --gamma)       NUM_SPEC_TOKENS="$2";  shift 2 ;;
        --temperature) TEMPERATURE="$2";      shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "$LOG_DIR"
echo "[INFO] Results    → $RESULTS_DIR"
echo "[INFO] Spec-Bench → $SPECBENCH_DIR"
echo "[INFO] gamma      = $NUM_SPEC_TOKENS"
echo ""

run_cmd() {
    local label="$1"; shift
    local logfile="${LOG_DIR}/${label}.log"
    echo "[RUN] $label"
    if $DRY_RUN; then echo "  CMD: $*"; return; fi
    "$@" 2>&1 | tee "$logfile"
    echo "[DONE] $label  →  $logfile"
}

run_baseline() {
    local target_tag="$1"
    local target_path="${TARGET_MODELS[$target_tag]}"
    local gpus="${TARGET_GPUS[$target_tag]}"
    local tp="${TARGET_TP[$target_tag]}"
    local model_id="qwen3-${target_tag}-baseline-temp${TEMPERATURE}"
    local out="${SPECBENCH_DIR}/data/${BENCH_NAME}/${model_id}/model_answer.jsonl"
    local extra_args=""
    [[ "$target_tag" == "235B" ]] && extra_args="--max-model-len 32768 --enable-expert-parallel"

    if [[ -f "$out" ]]; then echo "[SKIP] Baseline ${target_tag} already done."; return; fi
    echo ""
    echo "──────────────────────────────────────────────────────"
    echo "  Baseline: $target_path  (TP=$tp, GPUs=$gpus)"
    echo "──────────────────────────────────────────────────────"
    run_cmd "$model_id" \
        env CUDA_VISIBLE_DEVICES="$gpus" \
        "$PYTHON" -m evaluation.inference_baseline_vllm \
            --model-path     "$target_path" \
            --model-id       "$model_id" \
            --bench-name     "$BENCH_NAME" \
            --temperature    "$TEMPERATURE" \
            --dtype          "$DTYPE" \
            --num-gpus       "$tp" \
            --max-new-tokens "$MAX_NEW_TOKENS"  \
            $extra_args
}

run_sps_pair() {
    local draft_tag="$1"
    local target_tag="$2"
    local draft_path="${DRAFT_MODELS[$draft_tag]}"
    local target_path="${TARGET_MODELS[$target_tag]}"
    local gpus="${TARGET_GPUS[$target_tag]}"
    local tp="${TARGET_TP[$target_tag]}"
    local model_id="qwen3-${target_tag}-sps-draft${draft_tag}-gamma${NUM_SPEC_TOKENS}-temp${TEMPERATURE}"
    local out="${SPECBENCH_DIR}/data/${BENCH_NAME}/${model_id}/model_answer.jsonl"
    local extra_args=""
    [[ "$target_tag" == "235B" ]] && extra_args="--max-model-len 32768 --enable-expert-parallel"

    if [[ -f "$out" ]]; then echo "[SKIP] $model_id already done."; return; fi
    if [[ "$draft_path" == "$target_path" ]]; then
        echo "[SKIP] draft == target ($draft_tag), skipping."; return
    fi
    echo ""
    echo "════════════════════════════════════════════════════════"
    echo "  Target : $target_path  (TP=$tp, GPUs=$gpus)"
    echo "  Draft  : $draft_path   (TP=${DRAFT_TP})"
    echo "  gamma  : $NUM_SPEC_TOKENS"
    echo "════════════════════════════════════════════════════════"
    run_cmd "$model_id" \
        env CUDA_VISIBLE_DEVICES="$gpus" \
        "$PYTHON" -m evaluation.inference_sps_multigpu \
            --model-path                 "$target_path" \
            --drafter-path               "$draft_path" \
            --model-id                   "$model_id" \
            --bench-name                 "$BENCH_NAME" \
            --temperature                "$TEMPERATURE" \
            --dtype                      "$DTYPE" \
            --num-gpus                   "$tp" \
            --draft-tensor-parallel-size "$tp" \
            --num-spec-tokens            "$NUM_SPEC_TOKENS" \
            --max-new-tokens             "$MAX_NEW_TOKENS"  \
            $extra_args
}

cd "$SPECBENCH_DIR"

DRAFT_ORDER=("0.6B" "1.7B" "4B" "8B" "14B")
TARGET_SWEEP_ORDER=("8B" "14B" "30B" "235B")

for target_tag in "${TARGET_SWEEP_ORDER[@]}"; do
    [[ "$TARGET_FILTER" != "all" && "$TARGET_FILTER" != "$target_tag" ]] && continue
    run_baseline "$target_tag"
    for draft_tag in "${DRAFT_ORDER[@]}"; do
        [[ "$DRAFT_FILTER" != "all" && "$DRAFT_FILTER" != "$draft_tag" ]] && continue
        run_sps_pair "$draft_tag" "$target_tag"
    done
done

echo ""
echo "════════════════════════════════════════════════════════"
echo "  Sweep complete."
echo "════════════════════════════════════════════════════════"
