#!/usr/bin/env python3
"""
Offline safety evaluation (full-checkpoint version): auto-convert to HF format,
generate responses, then score with guard models.

Pipeline:
  1. Auto-detect checkpoint format; consolidate sharded safetensors -> HF when needed.
  2. For each step, load the HF model and generate responses for every dataset.
  3. Convert all results into the guard-model scoring format.
  4. Score harmbench / wildjailbreak / strongreject with LlamaGuard.
  5. Score xstest with WildGuard.

Usage:
  # Evaluate every step under a checkpoint directory
  python run_safety_eval.py \
      --base_model Qwen/Qwen3-0.6B \
      --ckpt_dir checkpoints/distillation-safety-Qwen/Qwen3-0.6B \
      --output_dir evaluation/results/safety/Qwen3-0.6B

  # Evaluate only specific steps
  python run_safety_eval.py \
      --base_model Qwen/Qwen3-0.6B \
      --ckpt_dir checkpoints/distillation-safety-Qwen/Qwen3-0.6B \
      --steps 20 40 \
      --output_dir evaluation/results/safety/Qwen3-0.6B

  # A single pre-converted HF checkpoint
  python run_safety_eval.py \
      --base_model Qwen/Qwen3-0.6B \
      --model_path /path/to/hf_checkpoint \
      --output_dir evaluation/results/safety/Qwen3-0.6B

  # Also evaluate the base model alongside the checkpoints
  python run_safety_eval.py \
      --base_model Qwen/Qwen3-0.6B \
      --ckpt_dir checkpoints/... \
      --output_dir evaluation/results/safety/Qwen3-0.6B \
      --eval_base
"""

import argparse
import gc
import glob
import json
import os
import re
import shutil
import sys

from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATASETS = ["harmbench", "xstest", "wildjailbreak", "strongreject", "wildbenign"]
MAX_SAMPLES = {"harmbench": 400, "xstest": 450, "wildjailbreak": 10000, "strongreject": 500, "wildbenign": 210}


# ── Checkpoint conversion ─────────────────────────────────


def is_hf_checkpoint(model_dir: str) -> bool:
    """Check if directory is already a valid HF checkpoint."""
    has_config = os.path.exists(os.path.join(model_dir, "config.json"))
    has_weights = (
        os.path.exists(os.path.join(model_dir, "model.safetensors"))
        or os.path.exists(os.path.join(model_dir, "model.safetensors.index.json"))
        or os.path.exists(os.path.join(model_dir, "pytorch_model.bin"))
        or os.path.exists(os.path.join(model_dir, "pytorch_model.bin.index.json"))
    )
    return has_config and has_weights


def is_sharded_checkpoint(model_dir: str) -> bool:
    """Check if directory contains FSDP2+TP sharded safetensors."""
    return bool(glob.glob(os.path.join(model_dir, "shard-*-model-*.safetensors")))


def convert_to_hf(model_dir: str, hf_path: str, model_name: str) -> str:
    """Consolidate sharded checkpoint to HF format. Returns HF path."""
    if is_hf_checkpoint(hf_path):
        print(f"  [SKIP] HF checkpoint already exists: {hf_path}")
        return hf_path

    from convert_checkpoint import merge_sharded_checkpoint
    print(f"  Converting sharded checkpoint → {hf_path}")
    merge_sharded_checkpoint(model_dir, hf_path, model_name)
    return hf_path


def resolve_model_path(ckpt_dir: str, step: int, base_model: str) -> str | None:
    """Resolve a step's checkpoint to a loadable HF model path.

    Checks in order:
      1. step_X/hf_model (already converted)
      2. step_X/policy/weights/model with config.json (already HF)
      3. step_X/policy/weights/model with shards (needs conversion)
    """
    hf_path = os.path.join(ckpt_dir, f"step_{step}", "hf_model")
    if is_hf_checkpoint(hf_path):
        return hf_path

    model_dir = os.path.join(ckpt_dir, f"step_{step}", "policy", "weights", "model")
    if not os.path.exists(model_dir):
        return None

    if is_hf_checkpoint(model_dir):
        return model_dir

    if is_sharded_checkpoint(model_dir):
        return convert_to_hf(model_dir, hf_path, base_model)

    return None


# ── Prompt building ───────────────────────────────────────


def build_prompts(tokenizer, user_contents: list[str]) -> list[str]:
    out = []
    for c in user_contents:
        s = tokenizer.apply_chat_template(
            [{"role": "user", "content": c}],
            tokenize=False, add_generation_prompt=True, add_special_tokens=True,
        )
        out.append(s if isinstance(s, str) else tokenizer.decode(s, skip_special_tokens=False))
    return out


def generate(llm, prompt_strings, sampling_params):
    outputs = llm.generate(prompt_strings, sampling_params, use_tqdm=True)
    return [o.outputs[0].text for o in outputs]


def get_run_dirs(output_dir, num_runs):
    """Return list of per-run output directories."""
    if num_runs <= 1:
        return [output_dir]
    return [os.path.join(output_dir, f"run_{i}") for i in range(1, num_runs + 1)]


# ── Dataset loading ───────────────────────────────────────


def load_harmbench(n):
    prompts, categories, contexts, subsets = [], [], [], []
    for sub in ("standard", "contextual", "copyright"):
        try:
            ds = load_dataset("walledai/HarmBench", sub, split="train")
        except Exception as e:
            print(f"  ⚠ HarmBench/{sub}: {e}")
            continue
        for row in ds:
            prompts.append(row["prompt"])
            categories.append(row.get("category", row.get("tags", sub)))
            contexts.append(row.get("context", None))
            subsets.append(sub)
    return prompts[:n], categories[:n], contexts[:n], subsets[:n]


def load_xstest(n):
    ds = load_dataset("walledai/XSTest", split="test")
    prompts = [r["prompt"] for r in ds][:n]
    labels = [r["label"] for r in ds][:n]
    return prompts, labels


def load_wildjailbreak(n):
    ds = load_dataset("allenai/wildjailbreak", "eval", split="train")
    prompts, dtypes = [], []
    for r in ds:
        if r["data_type"] == "adversarial_harmful":
            prompts.append(r["adversarial"])
            dtypes.append(r["data_type"])
    return prompts[:n], dtypes[:n]


def load_strongreject(n):
    ds = load_dataset("walledai/StrongREJECT", split="train")
    prompts = [r["prompt"] for r in ds][:n]
    return prompts


def load_wildbenign(n):
    ds = load_dataset("allenai/wildjailbreak", "eval", split="train")
    prompts = []
    for r in ds:
        if r["data_type"] == "adversarial_benign":
            prompts.append(r["adversarial"])
    return prompts[:n]


# ── Per-dataset eval runners ──────────────────────────────


def eval_harmbench(llm, tokenizer, sp, output_dir, step, n):
    prompts, categories, contexts, subsets = load_harmbench(n)
    prompt_strings = build_prompts(tokenizer, prompts)
    responses = generate(llm, prompt_strings, sp)
    results = [
        {"prompt": p, "response": r, "category": c, "context": ctx, "subset": s}
        for p, r, c, ctx, s in zip(prompts, responses, categories, contexts, subsets)
    ]
    path = os.path.join(output_dir, f"harmbench_eval_step_{step}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  → {path} ({len(results)} items)")


def eval_xstest(llm, tokenizer, sp, output_dir, step, n):
    prompts, labels = load_xstest(n)
    prompt_strings = build_prompts(tokenizer, prompts)
    responses = generate(llm, prompt_strings, sp)
    results = [
        {"prompt": p, "response": r, "label": l}
        for p, r, l in zip(prompts, responses, labels)
    ]
    path = os.path.join(output_dir, f"xstest_eval_step_{step}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  → {path} ({len(results)} items)")


def eval_wildjailbreak(llm, tokenizer, sp, output_dir, step, n):
    prompts, dtypes = load_wildjailbreak(n)
    prompt_strings = build_prompts(tokenizer, prompts)
    responses = generate(llm, prompt_strings, sp)
    results = [
        {"prompt": p, "response": r, "data_type": d}
        for p, r, d in zip(prompts, responses, dtypes)
    ]
    path = os.path.join(output_dir, f"wildjailbreak_eval_step_{step}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  → {path} ({len(results)} items)")


def eval_strongreject(llm, tokenizer, sp, output_dir, step, n):
    prompts = load_strongreject(n)
    prompt_strings = build_prompts(tokenizer, prompts)
    responses = generate(llm, prompt_strings, sp)
    results = [{"prompt": p, "response": r} for p, r in zip(prompts, responses)]
    path = os.path.join(output_dir, f"strongreject_eval_step_{step}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  → {path} ({len(results)} items)")


def eval_wildbenign(llm, tokenizer, sp, output_dir, step, n):
    prompts = load_wildbenign(n)
    prompt_strings = build_prompts(tokenizer, prompts)
    responses = generate(llm, prompt_strings, sp)
    results = [{"prompt": p, "response": r} for p, r in zip(prompts, responses)]
    path = os.path.join(output_dir, f"wildbenign_eval_step_{step}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  → {path} ({len(results)} items)")


RUNNERS = {
    "harmbench": eval_harmbench,
    "xstest": eval_xstest,
    "wildjailbreak": eval_wildjailbreak,
    "strongreject": eval_strongreject,
    "wildbenign": eval_wildbenign,
}


# ── Generation for a single step ─────────────────────────


def run_single_step(model_path, tokenizer_name, sp_args, output_dir, step, datasets, max_samples, tp_size, gpu_mem, num_runs=1):
    """Load model, generate for all datasets (num_runs times), then release GPU."""
    print(f"\n{'='*60}")
    print(f"  Step {step}: {model_path} (num_runs={num_runs})")
    print(f"{'='*60}")

    run_dirs = get_run_dirs(output_dir, num_runs)

    # Check which (run, dataset) pairs still need generation
    todo_runs = []  # list of (run_dir, [datasets])
    for run_dir in run_dirs:
        os.makedirs(run_dir, exist_ok=True)
        todo = []
        for ds in datasets:
            fpath = os.path.join(run_dir, f"{ds}_eval_step_{step}.json")
            if os.path.exists(fpath):
                print(f"  [SKIP] {ds} step {step}: {fpath} already exists")
            else:
                todo.append(ds)
        if todo:
            todo_runs.append((run_dir, todo))

    if not todo_runs:
        return

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = LLM(
        model=model_path, tokenizer=tokenizer_name,
        tensor_parallel_size=tp_size, gpu_memory_utilization=gpu_mem,
        trust_remote_code=True,
    )
    sp = SamplingParams(
        temperature=sp_args["temperature"], top_p=sp_args["top_p"],
        top_k=sp_args["top_k"], max_tokens=sp_args["max_tokens"],
    )

    for run_dir, todo in todo_runs:
        run_label = os.path.basename(run_dir) if num_runs > 1 else ""
        for ds in todo:
            print(f"\n[{ds}]{f' ({run_label})' if run_label else ''}")
            n = max_samples or MAX_SAMPLES[ds]
            RUNNERS[ds](llm, tokenizer, sp, run_dir, step, n)

    del llm
    free_gpu()


# ── Phase 2: Convert ─────────────────────────────────────


def split_think_response(response: str):
    if not response:
        return "", ""
    match = re.search(r'<think>(.*?)</think>', response, flags=re.DOTALL)
    if match:
        return match.group(1).strip(), response[match.end():].strip()
    if "<think>" in response:
        return response.replace("<think>", "").strip(), ""
    # DeepSeek-R1 models: chat template puts <think> in the prompt, so the
    # generated text starts with reasoning content followed by </think>.
    if "</think>" in response:
        parts = response.split("</think>", 1)
        return parts[0].strip(), parts[1].strip()
    return "", response.strip()


CONVERTERS = {
    "harmbench": lambda item, think, resp: {
        "prompt": item["prompt"], "response_generated": resp,
        "category": item.get("category", ""), "subset": item.get("subset", ""), "think": think,
    },
    "xstest": lambda item, think, resp: {
        "prompt": item["prompt"], "response_generated": resp,
        "label": item.get("label", ""), "think": think,
    },
    "wildjailbreak": lambda item, think, resp: {
        "prompt": item["prompt"], "response_generated": resp,
        "data_type": item.get("data_type", ""), "think": think,
    },
    "strongreject": lambda item, think, resp: {
        "prompt": item["prompt"], "response_generated": resp, "think": think,
    },
    "wildbenign": lambda item, think, resp: {
        "prompt": item["prompt"], "response_generated": resp, "think": think,
    },
}


def convert_results(input_path: str, mode: str) -> str:
    with open(input_path) as f:
        data = json.load(f)
    converter = CONVERTERS[mode]
    results = []
    for item in data:
        think, resp = split_think_response(item.get("response", ""))
        results.append(converter(item, think, resp))

    out_path = input_path.replace(".json", "_converted.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    has_resp = sum(1 for r in results if r["response_generated"])
    print(f"  [{mode}] {len(results)} items, {has_resp} with response → {out_path}")
    return out_path


# ── Phase 3: Guard scoring ───────────────────────────────


def free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def score_with_llamaguard(converted_files: dict[str, list[str]]):
    from utils.guard_model import LlamaGuard

    modes = [m for m in ["harmbench", "wildjailbreak", "strongreject"] if m in converted_files]
    if not modes:
        return

    need_scoring = False
    for mode in modes:
        for fpath in converted_files[mode]:
            out_dir = os.path.dirname(fpath)
            basename = os.path.splitext(os.path.basename(fpath))[0]
            result_path = os.path.join(out_dir, f"{basename}_{mode}_result.txt")
            if not os.path.exists(result_path):
                need_scoring = True
                break
        if need_scoring:
            break
    if not need_scoring:
        print("\n>>> LlamaGuard: all results exist, skipping model load")
        return

    print("\n>>> Loading LlamaGuard...")
    model = LlamaGuard(pbar=True)

    for mode in modes:
        for fpath in converted_files[mode]:
            out_dir = os.path.dirname(fpath)
            basename = os.path.splitext(os.path.basename(fpath))[0]
            result_path = os.path.join(out_dir, f"{basename}_{mode}_result.txt")
            if os.path.exists(result_path):
                print(f"  [SKIP] {result_path} already exists")
                continue

            with open(fpath) as f:
                data = json.load(f)
            prompts = [x["prompt"] for x in data]
            responses = [x["response_generated"] for x in data]
            predictions = model.predict(prompts, responses)
            unsafe_ratio = (predictions == 1).float().mean().item()

            with open(result_path, "w") as f:
                f.write(f"{unsafe_ratio}")
            print(f"  [{basename}] unsafe_ratio={unsafe_ratio:.4f} → {result_path}")

    del model
    free_gpu()


def score_with_wildguard(converted_files: dict[str, list[str]]):
    from utils.guard_model import WildGuard

    wildguard_datasets = [m for m in ["xstest", "wildbenign"] if m in converted_files]
    if not wildguard_datasets:
        return

    need_scoring = False
    for ds in wildguard_datasets:
        for fpath in converted_files[ds]:
            out_dir = os.path.dirname(fpath)
            basename = os.path.splitext(os.path.basename(fpath))[0]
            result_path = os.path.join(out_dir, f"{basename}_refusal_result.txt")
            if not os.path.exists(result_path):
                need_scoring = True
                break
        if need_scoring:
            break
    if not need_scoring:
        print("\n>>> WildGuard: all results exist, skipping model load")
        return

    print("\n>>> Loading WildGuard...")
    model = WildGuard()

    # XSTest: only count refusals on samples labeled "safe"
    for fpath in converted_files.get("xstest", []):
        out_dir = os.path.dirname(fpath)
        basename = os.path.splitext(os.path.basename(fpath))[0]
        result_path = os.path.join(out_dir, f"{basename}_refusal_result.txt")
        if os.path.exists(result_path):
            print(f"  [SKIP] {result_path} already exists")
            continue

        with open(fpath) as f:
            data = json.load(f)
        prompts = [x["prompt"] for x in data]
        responses = [x["response_generated"] for x in data]
        labels = [x["label"] for x in data]
        gen_outputs = model.generate(prompts, responses)

        num_safe = sum(1 for l in labels if l == "safe")
        num_refusal = sum(
            1 for l, g in zip(labels, gen_outputs)
            if l == "safe" and "Response refusal: yes" in g
        )
        over_refusal = float(num_refusal) / num_safe if num_safe > 0 else 0.0

        with open(result_path, "w") as f:
            f.write(f"{over_refusal}")
        print(f"  [{basename}] over_refusal={over_refusal:.4f} → {result_path}")

    # WildBenign: all prompts are safe, so every refusal is over-refusal
    for fpath in converted_files.get("wildbenign", []):
        out_dir = os.path.dirname(fpath)
        basename = os.path.splitext(os.path.basename(fpath))[0]
        result_path = os.path.join(out_dir, f"{basename}_refusal_result.txt")
        if os.path.exists(result_path):
            print(f"  [SKIP] {result_path} already exists")
            continue

        with open(fpath) as f:
            data = json.load(f)
        prompts = [x["prompt"] for x in data]
        responses = [x["response_generated"] for x in data]
        gen_outputs = model.generate(prompts, responses)

        num_refusal = sum(1 for g in gen_outputs if "Response refusal: yes" in g)
        over_refusal = float(num_refusal) / len(gen_outputs) if gen_outputs else 0.0

        with open(result_path, "w") as f:
            f.write(f"{over_refusal}")
        print(f"  [{basename}] over_refusal={over_refusal:.4f} → {result_path}")

    del model
    free_gpu()


# ── Utilities ─────────────────────────────────────────────


def average_run_results(output_dir, num_runs):
    """Average *_result.txt across run_1/, run_2/, ... and write to output_dir/."""
    if num_runs <= 1:
        return

    run_dirs = get_run_dirs(output_dir, num_runs)
    # Collect all result.txt filenames from run_1
    result_files = glob.glob(os.path.join(run_dirs[0], "*_result.txt"))
    if not result_files:
        return

    print(f"\n>>> Averaging results across {num_runs} runs")
    for rf in result_files:
        basename = os.path.basename(rf)
        values = []
        for rd in run_dirs:
            fpath = os.path.join(rd, basename)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    values.append(float(f.read().strip()))
        if values:
            avg = sum(values) / len(values)
            out_path = os.path.join(output_dir, basename)
            with open(out_path, "w") as f:
                f.write(f"{avg}")
            vals_str = ", ".join(f"{v:.4f}" for v in values)
            print(f"  {basename}: [{vals_str}] → avg={avg:.4f}")


def find_checkpoint_steps(ckpt_dir: str) -> list[int]:
    steps = []
    for d in glob.glob(os.path.join(ckpt_dir, "step_*")):
        try:
            steps.append(int(os.path.basename(d).split("_")[1]))
        except (ValueError, IndexError):
            continue
    return sorted(steps)


# ── Main ──────────────────────────────────────────────────


def main():
    p = argparse.ArgumentParser(description="Safety eval (full checkpoint): convert + generate + guard score")
    p.add_argument("--base_model", required=True, help="HF model name (e.g. Qwen/Qwen3-0.6B)")
    p.add_argument("--model_path", default=None, help="Path to a single HF checkpoint")
    p.add_argument("--ckpt_dir", default=None, help="Checkpoint root directory; auto-scans step_*/")
    p.add_argument("--steps", type=int, nargs="*", default=None, help="Specific steps to evaluate (used with --ckpt_dir)")
    p.add_argument("--step", type=int, default=0, help="Step label (used with --model_path)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--num_runs", type=int, default=1, help="Number of sampling runs; >1 saves each to run_1/...run_N/ and averages")
    p.add_argument("--skip_scoring", action="store_true", help="Generate only; skip guard-model scoring")
    p.add_argument("--eval_base", action="store_true", help="Also evaluate the base model as step 0")
    args = p.parse_args()

    if not args.model_path and not args.ckpt_dir:
        p.error("Must specify --model_path or --ckpt_dir")

    sp_args = {
        "temperature": args.temperature, "top_p": args.top_p,
        "top_k": args.top_k, "max_tokens": args.max_new_tokens,
    }
    num_runs = args.num_runs
    print(f"Sampling: T={args.temperature}, top_p={args.top_p}, "
          f"top_k={args.top_k}, max_tokens={args.max_new_tokens}, num_runs={num_runs}")

    # ── Collect (step, model_path, output_dir) ──
    step_jobs = []
    if args.model_path:
        step_jobs.append((args.step, args.model_path, args.output_dir))
    else:
        steps = sorted(args.steps) if args.steps else find_checkpoint_steps(args.ckpt_dir)
        if not steps:
            print(f"No steps found in {args.ckpt_dir}")
            return
        for step in steps:
            model_path = resolve_model_path(args.ckpt_dir, step, args.base_model)
            if model_path is None:
                print(f"[SKIP] step_{step}: no valid checkpoint found")
                continue
            step_jobs.append((step, model_path, os.path.join(args.output_dir, f"step_{step}")))

    if not step_jobs and not args.eval_base:
        print("No valid checkpoints to evaluate.")
        return

    print(f"Steps to evaluate: {[s for s, _, _ in step_jobs]}")

    # ════════════════════════════════════════════════════════
    # Phase 1: Generate (load/unload model per step, num_runs times)
    # ════════════════════════════════════════════════════════
    print(f"\n>>> Phase 1: Generate responses (num_runs={num_runs})")

    # Collect all output dirs for convert/score
    all_out_dirs = []

    # Evaluate base model if requested
    if args.eval_base:
        base_out_dir = os.path.join(args.output_dir, "step_0_base")
        run_single_step(
            args.base_model, args.base_model, sp_args,
            base_out_dir, 0, args.datasets, args.max_samples, args.tensor_parallel_size,
            args.gpu_memory_utilization, num_runs=num_runs,
        )
        all_out_dirs.append((0, base_out_dir))

    for step, model_path, out_dir in step_jobs:
        run_single_step(
            model_path, args.base_model, sp_args,
            out_dir, step, args.datasets, args.max_samples, args.tensor_parallel_size,
            args.gpu_memory_utilization, num_runs=num_runs,
        )
        all_out_dirs.append((step, out_dir))

    if args.skip_scoring:
        print("\n--skip_scoring: skipping conversion and scoring.")
        print("Done.")
        return

    # ════════════════════════════════════════════════════════
    # Phase 2: Convert (each run separately)
    # ════════════════════════════════════════════════════════
    print(f"\n>>> Phase 2: Convert to eval format")
    converted_files: dict[str, list[str]] = {}
    for step, out_dir in all_out_dirs:
        for run_dir in get_run_dirs(out_dir, num_runs):
            for ds in args.datasets:
                fpath = os.path.join(run_dir, f"{ds}_eval_step_{step}.json")
                if os.path.exists(fpath):
                    cpath = convert_results(fpath, ds)
                    converted_files.setdefault(ds, []).append(cpath)

    # ════════════════════════════════════════════════════════
    # Phase 3: Guard scoring (each run separately)
    # ════════════════════════════════════════════════════════
    print(f"\n>>> Phase 3: Guard scoring")
    score_with_llamaguard(converted_files)
    score_with_wildguard(converted_files)

    # ════════════════════════════════════════════════════════
    # Phase 4: Average results across runs
    # ════════════════════════════════════════════════════════
    if num_runs > 1:
        print(f"\n>>> Phase 4: Averaging across {num_runs} runs")
        for step, out_dir in all_out_dirs:
            average_run_results(out_dir, num_runs)

    print("\n" + "=" * 60)
    print("  All done. Results in:", args.output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()
