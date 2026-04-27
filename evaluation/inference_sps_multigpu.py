"""
inference_sps_multigpu.py — hooks SpecDecodingStats via shared memory counter
"""

import argparse
import json
import time
import multiprocessing
from pathlib import Path

try:
    from model.utils import load_questions
except ImportError:
    def load_questions(path, begin=None, end=None):
        qs = []
        with open(path) as f:
            for line in f:
                qs.append(json.loads(line))
        return qs[begin:end]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path",                required=True)
    p.add_argument("--drafter-path",              required=True)
    p.add_argument("--model-id",                  required=True)
    p.add_argument("--bench-name",                default="spec_bench")
    p.add_argument("--temperature",               type=float, default=0.0)
    p.add_argument("--dtype",                     default="bfloat16")
    p.add_argument("--num-gpus",                  type=int, default=1)
    p.add_argument("--draft-tensor-parallel-size",type=int, default=None)
    p.add_argument("--num-spec-tokens",           type=int, default=5)
    p.add_argument("--max-new-tokens",            type=int, default=512)
    p.add_argument("--question-begin",            type=int, default=None)
    p.add_argument("--question-end",              type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--gpu-memory-utilization",    type=float, default=0.85)
    p.add_argument("--enable-expert-parallel", action="store_true", default=False)
    return p.parse_args()


def format_prompt(question, tokenizer):
    messages = [{"role": "user", "content": question["turns"][0]}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return f"USER: {question['turns'][0]}\nASSISTANT:"


def patch_spec_decoding_stats():
    """
    Patch SpecDecodingStats.observe() which is called in the scheduler
    (same process as EngineCore) to write totals into a shared file.
    Uses /tmp file so both main process and EngineCore subprocess can access it.
    """
    import os, json
    from vllm.v1.spec_decode.metrics import SpecDecodingStats

    STATS_FILE = "/tmp/vllm_spec_stats.json"
    # Reset
    with open(STATS_FILE, "w") as f:
        json.dump({"num_drafts": 0, "num_draft_tokens": 0, "num_accepted_tokens": 0}, f)

    original_new = SpecDecodingStats.new.__func__ if hasattr(SpecDecodingStats.new, '__func__') else SpecDecodingStats.new

    # Patch the observe method on SpecDecodingMetrics instead
    from vllm.v1.spec_decode.metrics import SpecDecodingLogging
    original_observe = SpecDecodingLogging.observe

    def patched_observe(self, spec_decoding_stats):
        # Write to shared file
        try:
            with open(STATS_FILE, "r") as f:
                acc = json.load(f)
            acc["num_drafts"]          += spec_decoding_stats.num_drafts
            acc["num_draft_tokens"]    += spec_decoding_stats.num_draft_tokens
            acc["num_accepted_tokens"] += spec_decoding_stats.num_accepted_tokens
            with open(STATS_FILE, "w") as f:
                json.dump(acc, f)
        except Exception:
            pass
        return original_observe(self, spec_decoding_stats)

    SpecDecodingLogging.observe = patched_observe
    return STATS_FILE


def main():
    args = parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    import json

    bench_dir  = Path(f"data/{args.bench_name}")
    output_dir = bench_dir / args.model_id
    output_dir.mkdir(parents=True, exist_ok=True)

    questions = load_questions(
        str(bench_dir / "question.jsonl"),
        args.question_begin, args.question_end,
    )
    print(f"[data] {len(questions)} questions | γ={args.num_spec_tokens} | T={args.temperature}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts   = [format_prompt(q, tokenizer) for q in questions]

    draft_tp = args.draft_tensor_parallel_size or args.num_gpus

    print(f"[vLLM] target  : {args.model_path}  (TP={args.num_gpus})")
    print(f"[vLLM] draft   : {args.drafter_path}  (TP={draft_tp})")
    print(f"[vLLM] γ={args.num_spec_tokens} | dtype={args.dtype}")

    stats_file = patch_spec_decoding_stats()
    print(f"[patch] SpecDecodingLogging.observe hooked → {stats_file}")

    llm = LLM(
        model                    = args.model_path,
        tensor_parallel_size     = args.num_gpus,
        dtype                    = args.dtype,
        gpu_memory_utilization   = args.gpu_memory_utilization,
        trust_remote_code        = True,
        enforce_eager            = False,
        **({"enable_expert_parallel": True} if getattr(args, "enable_expert_parallel", False) else {}),
        enable_chunked_prefill   = False,
        disable_log_stats        = False,
        speculative_config       = {
            "method":                     "draft_model",
            "model":                      args.drafter_path,
            "num_speculative_tokens":     args.num_spec_tokens,
            "draft_tensor_parallel_size": draft_tp,
            "max_model_len":              args.max_model_len or 32768,  # ← 加这行
        },
        max_model_len = args.max_model_len, 
    )

    sampling_params = SamplingParams(
        temperature = args.temperature,
        max_tokens  = args.max_new_tokens,
    )

    print(f"[eval] Running {len(prompts)} prompts ...")
    t0      = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    wall    = time.perf_counter() - t0

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    global_tps   = total_tokens / wall

    # Read stats from shared file
    try:
        with open(stats_file) as f:
            acc = json.load(f)
        nd = acc["num_draft_tokens"]
        na = acc["num_accepted_tokens"]
        ns = acc["num_drafts"]
    except Exception:
        nd = na = ns = 0

    g_alpha = na / nd if nd > 0 else None
    g_tau   = na / ns if ns > 0 else None

    print(f"\n{'─'*54}")
    print(f"  γ  (spec tokens/step)      = {args.num_spec_tokens}")
    if g_alpha is not None:
        print(f"  α  (acceptance rate)       = {g_alpha:.4f}")
        print(f"  τ  (mean accepted tokens)  = {g_tau:.4f}")
    else:
        print(f"  α  = None  (drafted={nd}, accepted={na})")
    print(f"  throughput                 = {global_tps:.1f} tok/s")
    print(f"  total new tokens           = {total_tokens}")
    print(f"{'─'*54}\n")

    answers = []
    for q, out in zip(questions, outputs):
        answers.append({
            "question_id": q["question_id"],
            "answer_id":   args.model_id,
            "model_id":    args.model_id,
            "choices":     [{"index": 0, "turns": [out.outputs[0].text]}],
            "n_generated": len(out.outputs[0].token_ids),
            "acceptance_rate": round(g_alpha, 4) if g_alpha else None,
        })

    with open(output_dir / "model_answer.jsonl", "w") as f:
        for a in answers:
            f.write(json.dumps(a) + "\n")

    summary = {
        "model_id":                    args.model_id,
        "target_model":                args.model_path,
        "draft_model":                 args.drafter_path,
        "num_spec_tokens":             args.num_spec_tokens,
        "temperature":                 args.temperature,
        "n_questions":                 len(questions),
        "total_tokens_generated":      total_tokens,
        "total_wall_time_s":           round(wall, 2),
        "global_tokens_per_sec":       round(global_tps, 2),
        "global_acceptance_rate":      round(g_alpha, 4) if g_alpha else None,
        "global_mean_accepted_tokens": round(g_tau,  4) if g_tau   else None,
        "total_draft_tokens":          nd,
        "total_accepted_tokens":       na,
        "total_drafts":                ns,
    }
    with open(output_dir / "acceptance_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[done] → {output_dir}/acceptance_summary.json")


if __name__ == "__main__":
    main()
