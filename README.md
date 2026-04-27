# Qwen3 Draft-Model Scaling Study on Spec-Bench

Systematic measurement of **token acceptance rate (α)** and **wall-clock speedup**
across different draft model sizes using [Spec-Bench](https://github.com/hemingkx/Spec-Bench).

---

## Why Qwen3

Qwen3 is a pure text model with standard transformer architecture (no VLM, no M-RoPE,
no hybrid attention), making it fully compatible with vLLM's `draft_model` speculative
decoding out of the box — no patches required.

---

## Experiment Matrix

| Draft    | 8B-dense | 14B-dense | 30B-A3B (MoE) | 235B-A22B (MoE, FP8) |
|----------|:--------:|:---------:|:-------------:|:--------------------:|
| 0.6B     | ✓        | ✓         | ✓             | ✓                    |
| 1.7B     | ✓        | ✓         | ✓             | ✓                    |
| 4B       | ✓        | ✓         | ✓             | ✓                    |
| 8B       | —        | ✓         | ✓             | ✓                    |
| 14B      | ✓        | —         | ✓             | ✓                    |
| baseline | ✓        | ✓         | ✓             | ✓                    |

**γ sweep**: 2, 4, 6, 8, 10, 12 (on best draft per target)

---

## Repo Structure

```
.
├── evaluation/
│   ├── inference_sps_multigpu.py      # SpS with vLLM draft_model
│   └── inference_baseline_vllm.py     # Baseline autoregressive
├── scripts/
│   └── collect_results.py             # Aggregate results + plots
├── data/
│   └── spec_bench/
│       └── */acceptance_summary.json  # Results (tracked)
├── analysis/
│   └── results_summary.csv            # Summary table (tracked)
├── run_experiments.sh                 # Main sweep driver
├── download_models.sh                 # Download Qwen3 models
├── setup_env.sh                       # Install dependencies
└── README.md
```

---

## Setup

```bash
# 1. Clone this repo
git clone https://github.com/<your-username>/<repo-name>
cd <repo-name>

# 2. Clone Spec-Bench alongside
git clone https://github.com/hemingkx/Spec-Bench
cd Spec-Bench
cp ../evaluation/inference_sps_multigpu.py  evaluation/
cp ../evaluation/inference_baseline_vllm.py evaluation/
cp ../scripts/collect_results.py            scripts/

# 3. Install dependencies
bash ../setup_env.sh

# 4. Download models
bash ../download_models.sh --background
```

---

## Running

```bash
cd Spec-Bench
export SPECBENCH_DIR=$(pwd)
export PYTHON=/venv/eff_llm/bin/python

# Single pair smoke test
bash ../run_experiments.sh --draft 0.6B --target 8B --gamma 5

# Full draft-size sweep
bash ../run_experiments.sh --target 30B

# Gamma sweep on best draft
for gamma in 2 4 6 8 10 12; do
    bash ../run_experiments.sh --draft 4B --target 30B --gamma $gamma
done

# Full matrix
bash ../run_experiments.sh
```

---

## Collecting Results

```bash
/venv/eff_llm/bin/python scripts/collect_results.py \
    --specbench-data ./data/spec_bench \
    --out-dir        ./analysis
```

---

## Key Metrics

| Symbol | Meaning |
|--------|---------|
| **α** | Token acceptance rate = accepted / drafted |
| **τ** | Mean accepted tokens per step = α × γ |
| **γ** | Draft length (`--num-spec-tokens`) |
| **Speedup** | tok/s vs. same-target baseline |

---

## Hardware

- 8× NVIDIA H100 80GB HBM3
- CUDA 12.8, PyTorch 2.10
- vLLM 0.19.1

---

## Citation

```bibtex
@inproceedings{xia-etal-2024-unlocking,
  title     = {Unlocking Efficiency in Large Language Model Inference:
               A Comprehensive Survey of Speculative Decoding},
  author    = {Xia, Heming and others},
  booktitle = {Findings of ACL 2024},
  year      = {2024},
}
```
