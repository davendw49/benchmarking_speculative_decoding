#!/bin/bash
# =============================================================================
# download_models.sh — Qwen3 series
# Downloads all models for the draft-model scaling experiment.
#
# Usage:
#   bash download_models.sh                  # all models
#   bash download_models.sh --background     # background (nohup)
#   bash download_models.sh --draft-only
#   bash download_models.sh --target-only
#   bash download_models.sh --model 8B       # single model by tag
# =============================================================================

set -euo pipefail

# ── Model definitions ─────────────────────────────────────────────────────────
# Draft models: dense, pure text, standard RoPE → fully supported by vLLM draft_model
declare -A DRAFT_MODELS=(
    ["0.6B"]="Qwen/Qwen3-0.6B"
    ["1.7B"]="Qwen/Qwen3-1.7B"
    ["4B"]="Qwen/Qwen3-4B"
    ["8B"]="Qwen/Qwen3-8B"
    ["14B"]="Qwen/Qwen3-14B"
)

# Target models: MoE, pure text → vLLM draft_model officially supported
declare -A TARGET_MODELS=(
    ["4B"]="Qwen/Qwen3-4B"
    ["8B"]="Qwen/Qwen3-8B"
    ["14B"]="Qwen/Qwen3-14B"
    ["30B"]="Qwen/Qwen3-30B-A3B"
    ["235B"]="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
)

MODELS_DIR="/workspace/efficient_llm/models"
LOG_DIR="./logs/download"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/download_${TIMESTAMP}.log"

# ── CLI args ──────────────────────────────────────────────────────────────────
BACKGROUND=false
DRAFT_ONLY=false
TARGET_ONLY=false
MODEL_TAG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --background)  BACKGROUND=true;   shift   ;;
        --draft-only)  DRAFT_ONLY=true;   shift   ;;
        --target-only) TARGET_ONLY=true;  shift   ;;
        --model)       MODEL_TAG="$2";    shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Background re-launch
if $BACKGROUND; then
    mkdir -p "$LOG_DIR"
    ARGS="${@}"
    nohup bash "$0" $ARGS > "$LOG_FILE" 2>&1 &
    echo "================================================"
    echo "  Download running in background  PID=$!"
    echo "  Log: $LOG_FILE"
    echo "  Monitor: tail -f $LOG_FILE"
    echo "  Disk:    watch -n10 'du -sh $MODELS_DIR/*'"
    echo "================================================"
    exit 0
fi

# Build model list
declare -A ALL_MODELS
if [[ -n "$MODEL_TAG" ]]; then
    if [[ -v DRAFT_MODELS[$MODEL_TAG] ]]; then
        ALL_MODELS[$MODEL_TAG]="${DRAFT_MODELS[$MODEL_TAG]}"
    elif [[ -v TARGET_MODELS[$MODEL_TAG] ]]; then
        ALL_MODELS[$MODEL_TAG]="${TARGET_MODELS[$MODEL_TAG]}"
    else
        echo "❌  Unknown tag: $MODEL_TAG"
        echo "    Draft tags:  ${!DRAFT_MODELS[@]}"
        echo "    Target tags: ${!TARGET_MODELS[@]}"
        exit 1
    fi
elif $DRAFT_ONLY; then
    for k in "${!DRAFT_MODELS[@]}"; do ALL_MODELS[$k]="${DRAFT_MODELS[$k]}"; done
elif $TARGET_ONLY; then
    for k in "${!TARGET_MODELS[@]}"; do ALL_MODELS[$k]="${TARGET_MODELS[$k]}"; done
else
    for k in "${!DRAFT_MODELS[@]}";  do ALL_MODELS[$k]="${DRAFT_MODELS[$k]}";  done
    for k in "${!TARGET_MODELS[@]}"; do ALL_MODELS[$k]="${TARGET_MODELS[$k]}"; done
fi

# Verify hf CLI
if ! command -v hf &>/dev/null; then
    echo "Installing hf CLI..."
    curl -LsSf https://hf.co/cli/install.sh | bash
    export PATH="$HOME/.local/bin:$PATH"
fi

TOTAL=${#ALL_MODELS[@]}
COUNT=0
FAILED=()

# Download order: small → large
DOWNLOAD_ORDER=("0.6B" "1.7B" "4B" "8B" "14B" "30B" "235B")

echo ""
echo "================================================"
echo "  Models to download: $TOTAL"
echo "  Destination: $MODELS_DIR"
for tag in "${DOWNLOAD_ORDER[@]}"; do
    [[ -v ALL_MODELS[$tag] ]] && echo "    [$tag] ${ALL_MODELS[$tag]}"
done
echo "  Started: $(date)"
echo "================================================"
echo ""

for tag in "${DOWNLOAD_ORDER[@]}"; do
    [[ -v ALL_MODELS[$tag] ]] || continue
    repo="${ALL_MODELS[$tag]}"
    COUNT=$((COUNT + 1))
    MODEL_NAME=$(basename "$repo")
    LOCAL_DIR="${MODELS_DIR}/${MODEL_NAME}"
    mkdir -p "$LOCAL_DIR"

    echo "────────────────────────────────────────────────"
    echo "  [$COUNT/$TOTAL] $repo"
    echo "  → $LOCAL_DIR"
    echo "  Started: $(date)"
    echo "────────────────────────────────────────────────"

    if hf download "$repo" \
        --repo-type model \
        --local-dir "$LOCAL_DIR" \
        2>&1; then
        echo "  ✅  Done: $repo  ($(date))"
    else
        echo "  ❌  FAILED: $repo"
        FAILED+=("$repo")
    fi
    echo ""
done

echo "================================================"
echo "  Finished: $(date)"
echo "  Success: $((TOTAL - ${#FAILED[@]})) / $TOTAL"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "  Failed:"
    for m in "${FAILED[@]}"; do echo "    ❌  $m"; done
    exit 1
else
    echo "  ✅  All models downloaded."
fi
echo "================================================"
