# 扫描 γ = 2, 4, 6, 8, 10, 12
for gamma in 2 4 6 8 10 12; do
    bash /workspace/efficient_llm/run_experiments.sh --target 235B --gamma $gamma
done
