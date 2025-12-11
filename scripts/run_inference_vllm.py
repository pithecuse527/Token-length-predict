#!/usr/bin/env python3
import argparse
import csv
import json
import multiprocessing as mp
import os
import random  # Added for dataset sampling
import sys
import time
import uuid

# Ensure spawn start method to avoid fork-related CUDA issues when running on GPU
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    # start method already set; continue
    pass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast
from vllm import LLM, SamplingParams
from datasets import load_dataset, Dataset # Added for Hugging Face datasets

# local feature extractor (same as your TF harness)
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))
from feature_extractor import extract_prompt_features  # noqa

SAFE_MAX_LEN = 4096


def chunked(iterable, n):
    buf = []
    for x in iterable:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def read_prompts_csv(path: str) -> List[Dict[str, str]]:
    """Reads prompts from a local CSV file."""
    rows = []
    basename = Path(path).stem
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            if not r.get("prompt_id"):
                r["prompt_id"] = f"{basename}_{idx}"
            rows.append(r)
    return rows


def load_and_sample_dolly(dataset_name: str, num_prompts: int) -> List[Dict[str, str]]:
    """
    Loads a Hugging Face dataset (e.g., Dolly 15k), samples prompts evenly across 
    domains (categories), and converts them to the expected row format.
    """
    print(f"Loading dataset: {dataset_name}...")
    
    # Load the full dataset 'train' split
    ds = cast(Dataset, load_dataset(dataset_name, split="train"))

    # Get unique categories (domains)
    domains = ds.unique("category")
    num_domains = len(domains)
    
    # Calculate how many samples to take per domain to ensure even distribution
    samples_per_domain = num_prompts // num_domains
    remaining_samples = num_prompts % num_domains

    sampled_rows = []
    
    # Sample from each domain
    for domain_idx, domain in enumerate(domains):
        # Filter dataset for the current domain
        domain_ds = ds.filter(lambda x: x["category"] == domain)
        
        # Determine number of samples for this domain
        k = samples_per_domain
        if domain_idx < remaining_samples:
            k += 1 # Distribute remaining samples
            
        # Ensure k does not exceed the available size in the domain
        k = min(k, len(domain_ds))

        if k > 0:
            # Randomly sample k elements
            indices = random.sample(range(len(domain_ds)), k)
            batch = domain_ds.select(indices).to_list()
            
            for item in batch:
                # Dolly 15K columns: instruction, context, response, category
                
                # Combine instruction and context for the full prompt text
                prompt_text = item["instruction"]
                if item["context"]:
                    # Prepend context to instruction for a richer prompt
                    prompt_text = f"{item['context']}\n\n{item['instruction']}"
                    
                sampled_rows.append({
                    # Generate a unique ID for the prompt
                    "prompt_id": f"dolly15k_{domain}_{str(uuid.uuid4())[:8]}", 
                    "prompt_text": prompt_text,
                    "domain": item["category"],
                    "source": dataset_name,
                })

    print(f"Successfully sampled {len(sampled_rows)} prompts across {num_domains} domains.")
    return sampled_rows


def default_prompt_cache_path(out_csv: str) -> Path:
    out_path = Path(out_csv)
    return out_path.with_suffix(out_path.suffix + ".prompts.json")


def load_prompts_from_cache(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        data = cast(List[Dict[str, Any]], json.load(fh))
    print(f"Loaded {len(data)} prompts from cache {path}.")
    return data


def save_prompt_cache(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(list(rows), fh, ensure_ascii=False)
    print(f"Saved {len(rows)} prompts to cache {path} for potential resume.")


def load_prompts_from_source(args: argparse.Namespace) -> List[Dict[str, str]]:
    if args.prompts_csv:
        print(f"Reading prompts from CSV: {args.prompts_csv}")
        if args.num_prompts is not None:
            print("Warning: --num_prompts is ignored when using --prompts_csv.")
        return read_prompts_csv(args.prompts_csv)

    if args.num_prompts is None:
        raise ValueError("--num_prompts is required when using a Hugging Face dataset.")

    dataset_name = args.dataset_name or ""
    dataset_full_name = "databricks/databricks-dolly-15k" if "dolly" in dataset_name.lower() else dataset_name
    return load_and_sample_dolly(dataset_full_name, args.num_prompts)


def load_existing_prompt_ids(csv_path: str) -> Set[str]:
    prompt_ids: Set[str] = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row.get("prompt_id")
            if pid:
                prompt_ids.add(str(pid))
    return prompt_ids


def write_rows_csv_batch(
    path: str,
    rows: List[Dict[str, Any]],
    write_header: bool,
) -> None:
    """
    Write a batch of rows to CSV.

    - If write_header is True, overwrite file and write header + rows.
    - If write_header is False, append only rows (no header).
    """
    if not rows:
        return

    mode = "w" if write_header else "a"
    with open(path, mode, newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys())
        # Use an escapechar and explicit quoting to handle text containing
        # characters that require escaping (newlines, quotes, etc.).
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            escapechar="\\",
            quoting=csv.QUOTE_MINIMAL,
        )
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def apply_resume_filter(
    rows: List[Dict[str, Any]], args: argparse.Namespace
) -> Tuple[List[Dict[str, Any]], bool]:
    if not args.resume:
        if os.path.exists(args.out_csv):
            os.remove(args.out_csv)
        return rows, False

    if not os.path.exists(args.out_csv):
        raise FileNotFoundError(
            f"Resume requested but output CSV not found at {args.out_csv}."
        )

    existing_prompt_ids = load_existing_prompt_ids(args.out_csv)
    processed_rows = len(existing_prompt_ids)
    print(f"Resume mode: detected {processed_rows} completed rows in {args.out_csv}.")

    filtered_rows = [r for r in rows if str(r.get("prompt_id")) not in existing_prompt_ids]
    skipped_rows = len(rows) - len(filtered_rows)
    print(f"Skipping {skipped_rows} prompts already processed; {len(filtered_rows)} remaining.")
    return filtered_rows, True


def build_row(prompt_id: str, prompt: str, domain: str, source: str,
              gen: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    feats = extract_prompt_features(prompt)
    row = {
        "sample_id": str(uuid.uuid4()),
        "prompt_id": prompt_id,
        "prompt_text": prompt,
        "domain": domain or "unknown",
        "source": source or "synthetic",
        "temperature": cfg.get("temperature", 0.7),
        "top_p": cfg.get("top_p", 0.95),
        "max_new_tokens": 0,
        "natural_stop": bool(cfg.get("natural_stop", False)),
        "max_time": cfg.get("max_time", None),
        "ctx_cap": cfg.get("ctx_cap", 4096),
        "engine": "vllm",
        "model_name": cfg.get("model_name", "unknown"),
        "model_family": cfg.get("model_name", "unknown").split("/")[0],
        "features_json": json.dumps(feats, separators=(",", ":")),
        **gen,
    }
    return row


def resolve_model_name(args: argparse.Namespace) -> str:
    if args.model_name:
        return args.model_name

    try:
        config_path = SCRIPT_DIR.parent / "config" / "models.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as cf:
                cfg_json = json.load(cf)
                model = cfg_json.get("default_model")
                if model:
                    return model
    except Exception:
        pass

    return "meta-llama/Llama-3.1-8B-instruct"


def initialize_llm(args: argparse.Namespace, model_name: str):
    print(f"Using model: {model_name}")
    if args.disable_awq:
        print("AWQ quantization disabled; loading model in native precision.")

    llm_kwargs: Dict[str, Any] = dict(
        model=model_name,
        dtype="float16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.ctx_cap,
        trust_remote_code=False,
    )
    if not args.disable_awq:
        llm_kwargs["quantization"] = "awq"

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def filter_prompts_by_length(
    tokenizer,
    rows: Sequence[Dict[str, Any]],
    max_len: int,
) -> Tuple[List[Dict[str, Any]], int]:
    kept: List[Dict[str, Any]] = []
    skipped = 0
    for row in rows:
        prompt = str(row.get("prompt_text", ""))
        length = len(tokenizer.encode(prompt))
        if length <= max_len:
            kept.append(dict(row))
        else:
            skipped += 1
    return kept, skipped


def build_sampling_params(
    args: argparse.Namespace,
    tokenizer,
    max_tokens: int,
) -> SamplingParams:
    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None
    if args.natural_stop:
        return SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            stop_token_ids=stop_ids,
        )
    return SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_tokens,
        stop_token_ids=stop_ids,
    )


def batch_max_new_tokens(
    tokenizer,
    prompts: Sequence[str],
    ctx_cap: int,
) -> int:
    lengths = [len(tokenizer.encode(p)) for p in prompts]
    return max(1, min(ctx_cap - l - 1 for l in lengths))


def prepare_prompt_rows(args: argparse.Namespace, cache_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    if args.resume and cache_path.exists():
        rows = load_prompts_from_cache(cache_path)
    elif args.resume:
        print(
            f"Warning: Resume requested but prompt cache not found at {cache_path}. Starting fresh run."
        )

    if not rows:
        rows = load_prompts_from_source(args)
        save_prompt_cache(cache_path, rows)

    return rows


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run vLLM inference over prompts with optional resume support.")

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--prompts_csv", help="Path to the input CSV file containing prompts.")
    source_group.add_argument(
        "--dataset_name",
        help="Hugging Face dataset name (e.g., databricks/databricks-dolly-15k)",
    )

    parser.add_argument("--out_csv", required=True, help="Destination CSV for inference outputs")
    parser.add_argument(
        "--num_prompts",
        type=int,
        help="Number of prompts to sample from the dataset (required when using --dataset_name)",
    )
    parser.add_argument("--model_name", help="Model name or path (falls back to config/models.json)")
    parser.add_argument("--batch_size", type=int, default=16, help="Parallel sequences per batch")
    parser.add_argument("--ctx_cap", type=int, default=SAFE_MAX_LEN, help="Soft cap on max model length")
    parser.add_argument("--natural_stop", action="store_true", help="Enable greedy decoding (temperature=0)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_time", type=float, help="(Not enforced per-request by vLLM)")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument(
        "--disable_awq",
        action="store_true",
        help="Skip requesting AWQ quantization when loading the model.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume generation by skipping prompts already present in the output CSV.",
    )
    parser.add_argument(
        "--prompt_cache_path",
        help="Optional path to store/load the sampled prompt list for resume runs.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    cache_path = (
        Path(args.prompt_cache_path)
        if args.prompt_cache_path
        else default_prompt_cache_path(args.out_csv)
    )

    rows_in = prepare_prompt_rows(args, cache_path)
    if not rows_in:
        print("Error: No prompts loaded. Exiting.")
        sys.exit(1)

    rows_in, append_mode = apply_resume_filter(rows_in, args)
    if not rows_in:
        print("All prompts already processed. Nothing to do.")
        return

    model_name = resolve_model_name(args)
    llm, tokenizer = initialize_llm(args, model_name)

    cfg = dict(
        temperature=args.temperature,
        top_p=args.top_p,
        natural_stop=args.natural_stop,
        max_time=args.max_time,
        ctx_cap=args.ctx_cap,
        model_name=model_name,
    )

    print(
        f"Filtering prompts that exceed the model's hard limit of {SAFE_MAX_LEN} tokens..."
    )
    rows_in, dropped = filter_prompts_by_length(tokenizer, rows_in, SAFE_MAX_LEN)
    print(f"Dropped {dropped} long prompts. Proceeding with {len(rows_in)} prompts.")

    if not rows_in:
        print("Error: All selected prompts were too long. Exiting.")
        sys.exit(1)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text))

    total_rows = 0
    for batch_idx, batch in enumerate(chunked(rows_in, args.batch_size)):
        prompts = [str(r["prompt_text"]) for r in batch]
        max_tokens = batch_max_new_tokens(tokenizer, prompts, SAFE_MAX_LEN)
        sampling = build_sampling_params(args, tokenizer, max_tokens)

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling)
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        batch_rows_out: List[Dict[str, Any]] = []

        for r_in, out in zip(batch, outputs):
            text = out.outputs[0].text if out.outputs else ""
            in_tokens = getattr(out.metrics, "prompt_tokens", None)
            out_tokens = getattr(out.metrics, "generated_tokens", None)
            if in_tokens is None:
                in_tokens = count_tokens(str(r_in["prompt_text"]))
            if out_tokens is None:
                out_tokens = count_tokens(text)

            gen = {
                "response_text": text,
                "input_tokens": int(in_tokens),
                "output_tokens": int(out_tokens),
                "ttft_ms": None,
                "tpot_ms": e2e_ms / max(1, int(out_tokens)),
                "e2e_latency_ms": float(e2e_ms),
            }
            batch_rows_out.append(
                build_row(
                    prompt_id=str(r_in.get("prompt_id", str(uuid.uuid4()))),
                    prompt=str(r_in["prompt_text"]),
                    domain=str(r_in.get("domain", "unknown")),
                    source=str(r_in.get("source", "synthetic")),
                    gen=gen,
                    cfg=cfg,
                )
            )

        write_rows_csv_batch(
            args.out_csv,
            batch_rows_out,
            write_header=(batch_idx == 0 and not append_mode),
        )

        total_rows += len(batch_rows_out)
        print(
            f"Processed batch {batch_idx + 1}, wrote {len(batch_rows_out)} rows (total {total_rows})"
        )

    print(f"Done. Wrote {total_rows} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
    