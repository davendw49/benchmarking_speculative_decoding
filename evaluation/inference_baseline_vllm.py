"""
evaluation/inference_baseline_vllm.py
──────────────────────────────────────
Autoregressive baseline (no speculative decoding) using vLLM.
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
    p.add_argument("--model-path",     required=True)
    p.add_argument("--model-id",       required=True)
    p.add_argument("--bench-name",     default="spec_bench")
    p.add_argument("--temperature",    type=float, default=0.0)
    p.add_argument("--dtype",          default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--num-gpus",       type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--question-begin", type=int, default=None)
    p.add_argument("--question-end",   type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--enable-expert-parallel", action="store_true", default=False)
    return p.parse_args()


def format_prompt(question: dict, tokenizer) -> str:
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
    print(f"[data] {len(questions)} questions")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts   = [format_prompt(q, tokenizer) for q in questions]

    print(f"[vLLM] {args.model_path}  TP={args.num_gpus}")
    llm = LLM(
        model                  = args.model_path,
        tensor_parallel_size   = args.num_gpus,
        dtype                  = args.dtype,
        gpu_memory_utilization = args.gpu_memory_utilization,
        trust_remote_code      = True,
        enforce_eager          = False,
        **({"enable_expert_parallel": True} if getattr(args, "enable_expert_parallel", False) else {}),
        **({"max_model_len": args.max_model_len} if getattr(args, "max_model_len", None) else {}),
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
    tps          = total_tokens / wall
    print(f"\n[baseline] {total_tokens} tokens | {wall:.1f}s | {tps:.1f} tok/s\n")

    answers = []
    for q, out in zip(questions, outputs):
        answers.append({
            "question_id": q["question_id"],
            "answer_id":   args.model_id,
            "model_id":    args.model_id,
            "choices":     [{"index": 0, "turns": [out.outputs[0].text]}],
            "n_generated": len(out.outputs[0].token_ids),
        })

    with open(output_dir / "model_answer.jsonl", "w") as f:
        for a in answers:
            f.write(json.dumps(a) + "\n")

    summary = {
        "model_id":                    args.model_id,
        "target_model":                args.model_path,
        "draft_model":                 None,
        "is_baseline":                 True,
        "n_questions":                 len(questions),
        "total_tokens_generated":      total_tokens,
        "total_wall_time_s":           round(wall, 2),
        "global_tokens_per_sec":       round(tps, 2),
        "global_acceptance_rate":      None,
        "global_mean_accepted_tokens": None,
    }
    with open(output_dir / "acceptance_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[done] answers → {output_dir}/model_answer.jsonl")
    print(f"[done] summary → {output_dir}/acceptance_summary.json")


if __name__ == "__main__":
    main()
