# 扫描 γ = 2, 4, 6, 8, 10, 12
for gamma in 2 4 6 8 10 12; do
    VLLM_FLASHINFER_CUTLASS_MOE_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash /workspace/efficient_llm/run_experiments.sh --target 235B --gamma $gamma
done
