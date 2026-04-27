"""
evaluation/inference_sps_multigpu.py
─────────────────────────────────────
Speculative Sampling for Qwen3 series using vLLM's native draft_model method.

Qwen3 is a pure text model (no VLM, no M-RoPE, standard transformer),
fully supported by vLLM's draft_model speculative decoding — no patches needed.

Usage:
    python -m evaluation.inference_sps_multigpu \
        --model-path    /workspace/efficient_llm/models/Qwen3-30B-A3B \
        --drafter-path  /workspace/efficient_llm/models/Qwen3-8B \
        --model-id      qwen3-30B-sps-draft8B-gamma5-temp0.0 \
        --num-gpus      2 \
        --draft-tensor-parallel-size 1 \
        --num-spec-tokens 5
"""

import argparse
import json
import time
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
    p.add_argument("--dtype",                     default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--num-gpus",                  type=int, default=2,
                   help="Tensor-parallel size for target model")
    p.add_argument("--draft-tensor-parallel-size",type=int, default=1,
                   help="TP for draft model (1 recommended per vLLM docs)")
    p.add_argument("--num-spec-tokens",           type=int, default=5,
                   help="γ: speculative tokens per step")
    p.add_argument("--max-new-tokens",            type=int, default=512)
    p.add_argument("--question-begin",            type=int, default=None)
    p.add_argument("--question-end",              type=int, default=None)
    p.add_argument("--gpu-memory-utilization",    type=float, default=0.85)
    return p.parse_args()


def format_prompt(question: dict, tokenizer) -> str:
    messages = [{"role": "user", "content": question["turns"][0]}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,   # non-thinking mode for fair comparison
        )
    except Exception:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return f"USER: {question['turns'][0]}\nASSISTANT:"


def main():
    args = parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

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

    print(f"[vLLM] target  : {args.model_path}  (TP={args.num_gpus})")
    print(f"[vLLM] draft   : {args.drafter_path}  (TP={args.draft_tensor_parallel_size})")
    print(f"[vLLM] γ={args.num_spec_tokens} | dtype={args.dtype}")

    llm = LLM(
        model                    = args.model_path,
        tensor_parallel_size     = args.num_gpus,
        dtype                    = args.dtype,
        gpu_memory_utilization   = args.gpu_memory_utilization,
        trust_remote_code        = True,
        enforce_eager            = False,     # allow cudagraph for speed
        enable_chunked_prefill   = False,     # required for spec-decode
        speculative_config       = {
            "method":                     "draft_model",
            "model":                      args.drafter_path,
            "num_speculative_tokens":     args.num_spec_tokens,
            "draft_tensor_parallel_size": args.draft_tensor_parallel_size,
        },
    )

    sampling_params = SamplingParams(
        temperature = args.temperature,
        max_tokens  = args.max_new_tokens,
    )

    print(f"[eval] Running {len(prompts)} prompts ...")
    t0      = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    wall    = time.perf_counter() - t0

    total_tokens   = sum(len(o.outputs[0].token_ids) for o in outputs)
    global_tps     = total_tokens / wall
    total_drafted  = 0
    total_accepted = 0

    answers = []
    for q, out in zip(questions, outputs):
        o0 = out.outputs[0]
        nd = getattr(o0, "num_drafted_tokens",          None)
        na = getattr(o0, "num_accepted_tokens",         None)
        ar = getattr(o0, "spec_decode_acceptance_rate", None)
        if nd is not None: total_drafted  += nd
        if na is not None: total_accepted += na
        answers.append({
            "question_id":    q["question_id"],
            "answer_id":      args.model_id,
            "model_id":       args.model_id,
            "choices":        [{"index": 0, "turns": [o0.text]}],
            "n_generated":    len(o0.token_ids),
            "acceptance_rate": round(ar, 4) if ar is not None else None,
        })

    g_alpha = total_accepted / total_drafted if total_drafted > 0 else None
    g_tau   = g_alpha * args.num_spec_tokens if g_alpha is not None else None

    print(f"\n{'─'*54}")
    print(f"  γ  (spec tokens/step)      = {args.num_spec_tokens}")
    print(f"  α  (acceptance rate)       = {g_alpha}")
    print(f"  τ  (mean accepted tokens)  = {g_tau}")
    print(f"  throughput                 = {global_tps:.1f} tok/s")
    print(f"  total new tokens           = {total_tokens}")
    print(f"{'─'*54}\n")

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
        "global_acceptance_rate":      round(g_alpha, 4) if g_alpha is not None else None,
        "global_mean_accepted_tokens": round(g_tau,  4) if g_tau  is not None else None,
        "total_drafted":               total_drafted,
        "total_accepted":              total_accepted,
    }
    with open(output_dir / "acceptance_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[done] answers → {output_dir}/model_answer.jsonl")
    print(f"[done] summary → {output_dir}/acceptance_summary.json")


if __name__ == "__main__":
    main()
