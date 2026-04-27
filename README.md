# Qwen3.5 Draft-Scaling Experiment on Spec-Bench
### 8× H100 80GB · vLLM 0.19.x · No SLURM

---

## Setup (one-time)

```bash
# 1. Clone Spec-Bench
git clone https://github.com/hemingkx/Spec-Bench
cd Spec-Bench

# 2. Install dependencies
/venv/ellm/bin/pip install -r requirements.txt
/venv/ellm/bin/pip install seaborn pandas matplotlib

# 3. Copy experiment files
cp /path/to/specbench_final/evaluation/inference_sps_multigpu.py  evaluation/
cp /path/to/specbench_final/evaluation/inference_baseline_vllm.py evaluation/
cp /path/to/specbench_final/scripts/collect_results.py            scripts/

# 4. Patch vLLM (required — allows Qwen3.5 as external draft model)
python3 /path/to/specbench_final/patches/patch_vllm.py
```

---

## Experiment Matrix

| Draft    | 27B-dense | 35B-MoE | 122B-MoE | 397B-MoE |
|----------|:---------:|:-------:|:--------:|:--------:|
| 0.8B     | ✓ 2GPU    | ✓ 2GPU  | ✓ 4GPU   | ✓ 8GPU   |
| 2B       | ✓ 2GPU    | ✓ 2GPU  | ✓ 4GPU   | ✓ 8GPU   |
| 4B       | ✓ 2GPU    | ✓ 2GPU  | ✓ 4GPU   | ✓ 8GPU   |
| 9B       | ✓ 2GPU    | ✓ 2GPU  | ✓ 4GPU   | ✓ 8GPU   |
| 27B      | — (same)  | ✓ 2GPU  | ✓ 4GPU   | ✓ 8GPU   |
| baseline | ✓ 2GPU    | ✓ 2GPU  | ✓ 4GPU   | ✓ 8GPU   |

---

## Running

```bash
cd /workspace/efficient_llm/Spec-Bench
export SPECBENCH_DIR=$(pwd)

# Smoke test: single pair
bash ../run_experiments.sh --draft 9B --target 35B --gamma 5

# Gamma sweep on best draft (after initial results)
for gamma in 2 4 6 8 10 12; do
    bash ../run_experiments.sh --draft 9B --target 35B --gamma $gamma
done

# Full matrix
bash ../run_experiments.sh
```

---

## Collecting Results

```bash
/venv/ellm/bin/python scripts/collect_results.py \
    --specbench-data ./data/spec_bench \
    --out-dir        ./analysis
```

Produces:
- `analysis/results_summary.csv`
- `analysis/acceptance_rate_vs_draft_size.{pdf,png}`
- `analysis/mean_accepted_tokens_vs_draft_size.{pdf,png}`
- `analysis/speedup_vs_draft_size.{pdf,png}`
- `analysis/heatmap_acceptance_rate.{pdf,png}`
- `analysis/heatmap_mean_accepted_tau.{pdf,png}`

---

## Key Metrics

| Symbol | Meaning |
|--------|---------|
| **α** | Token acceptance rate = accepted / drafted |
| **τ** | Mean accepted tokens per step = α × γ |
| **γ** | Draft length (`--num-spec-tokens`) |
| **Speedup** | tok/s vs. same-target baseline |

---

## vLLM Patch Details

`patches/patch_vllm.py` makes 3 targeted edits to `eagle.py`:

1. Removes `Qwen3_5ForConditionalGeneration` and `Qwen3_5MoeForConditionalGeneration`
   from the hardcoded multimodal architecture list → vLLM stops treating the draft as a VLM
2. Skips embedding sharing in `_maybe_share_embeddings` (MTP branch)
   → avoids tensor shape mismatch (target hidden_size ≠ draft hidden_size)
3. Skips lm_head sharing in `_maybe_share_lm_head` (MTP branch)
   → same reason

To restore original vLLM:
```bash
python3 patches/patch_vllm.py --restore
```
