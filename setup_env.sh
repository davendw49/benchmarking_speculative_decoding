#!/bin/bash
# =============================================================================
# setup_env.sh
# Installs all required packages for the Spec-Bench Qwen3.5 experiment.
# Safe to re-run — pip/apt skip already-installed packages.
#
# Usage:
#   bash setup_env.sh
#   bash setup_env.sh --no-hf-cli    # skip hf CLI install
# =============================================================================

set -euo pipefail

PYTHON="${PYTHON:-/venv/eff_llm/bin/python}"
PIP="${PYTHON} -m pip"

SKIP_HF_CLI=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-hf-cli) SKIP_HF_CLI=true; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "================================================"
echo "  Spec-Bench Environment Setup"
echo "  Python: $PYTHON"
echo "  Started: $(date)"
echo "================================================"
echo ""

# ── 1. hf CLI ────────────────────────────────────────────────────────────────
if ! $SKIP_HF_CLI; then
    echo "[1/5] Installing hf CLI..."
    if command -v hf &>/dev/null; then
        echo "      Already installed: $(hf --version 2>/dev/null)"
    else
        curl -LsSf https://hf.co/cli/install.sh | bash
        export PATH="$HOME/.local/bin:$PATH"
        echo "      ✅  hf CLI installed"
    fi
else
    echo "[1/5] Skipping hf CLI (--no-hf-cli)"
fi
echo ""

# ── 2. Core inference stack ───────────────────────────────────────────────────
echo "[2/5] Core inference packages..."
$PIP install --upgrade --quiet \
    "vllm" \
    "transformers>=4.45.0" \
    "accelerate>=0.34.0" \
    "tokenizers" \
    "sentencepiece" \
    "protobuf"
echo "      ✅  Done"
echo ""

# ── 3. Spec-Bench dependencies ────────────────────────────────────────────────
echo "[3/5] Spec-Bench dependencies..."
$PIP install --upgrade --quiet \
    "fschat[model_worker,webui]" \
    "shortuuid" \
    "anthropic" \
    "openai" \
    "ray"
echo "      ✅  Done"
echo ""

# ── 4. Analysis & plotting ────────────────────────────────────────────────────
echo "[4/5] Analysis and plotting packages..."
$PIP install --upgrade --quiet \
    "pandas>=2.0" \
    "matplotlib>=3.8" \
    "seaborn>=0.13" \
    "numpy>=1.26" \
    "scipy" \
    "scikit-learn" \
    "jupyterlab" \
    "ipywidgets"
echo "      ✅  Done"
echo ""

# ── 5. Utilities ──────────────────────────────────────────────────────────────
echo "[5/5] Utilities..."
$PIP install --upgrade --quiet \
    "huggingface_hub>=0.24" \
    "hf_transfer" \
    "tqdm" \
    "rich" \
    "psutil"

# Enable hf_transfer for faster downloads (5-10x speedup on fast NICs)
echo ""
echo "      Enabling HF_HUB_ENABLE_HF_TRANSFER for faster downloads..."
if ! grep -q "HF_HUB_ENABLE_HF_TRANSFER" ~/.bashrc 2>/dev/null; then
    echo 'export HF_HUB_ENABLE_HF_TRANSFER=1' >> ~/.bashrc
    echo "      Added HF_HUB_ENABLE_HF_TRANSFER=1 to ~/.bashrc"
fi
export HF_HUB_ENABLE_HF_TRANSFER=1
echo "      ✅  Done"
echo ""

# ── Summary ───────────────────────────────────────────────────────────────────
echo "================================================"
echo "  Version Summary"
echo "------------------------------------------------"
$PYTHON -c "
import torch, transformers, vllm, pandas, matplotlib, seaborn, numpy
print(f'  torch          {torch.__version__}')
print(f'  transformers   {transformers.__version__}')
print(f'  vllm           {vllm.__version__}')
print(f'  pandas         {pandas.__version__}')
print(f'  matplotlib     {matplotlib.__version__}')
print(f'  seaborn        {seaborn.__version__}')
print(f'  numpy          {numpy.__version__}')
"
echo "------------------------------------------------"
echo "  GPUs available: $(nvidia-smi --list-gpus 2>/dev/null | wc -l)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    | awk '{print "  GPU: "$0}' || true
echo "================================================"
echo "  ✅  Setup complete: $(date)"
echo ""
echo "  Next steps:"
echo "    1. bash download_models.sh --background"
echo "    2. python3 patches/patch_vllm.py"
echo "    3. bash run_experiments.sh --draft 9B --target 35B"
echo "================================================"
