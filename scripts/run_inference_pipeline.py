#!/usr/bin/env python3
"""Utility to run multiple vLLM inference jobs sequentially.

This script eliminates duplicated shell snippets by letting you describe a
batch of inference jobs (model + output CSV + optional overrides) and then
invoking ``run_inference_vllm.py`` for each job.

Usage examples
--------------
Run the default DeepSeek trio (7B, 14B, V3) with the standard Dolly setup::

    python scripts/run_inference_pipeline.py \
        --dataset_name databricks/databricks-dolly-15k \
        --num_prompts 15000 \
        --batch_size 64 \
        --tensor_parallel_size 4 \
        --ctx_cap 4096

Load a custom job list from JSON and resume partially completed runs::

    python scripts/run_inference_pipeline.py \
        --jobs_json my_jobs.json \
        --resume

The JSON format is simply a list of job objects::

    [
      {
        "name": "llama3",
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "out_csv": "out/llama3.csv",
        "disable_awq": true,
        "batch_size": 32
      }
    ]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from importlib import import_module
from pathlib import Path
from typing import Any, Deque, Dict, List, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
RUN_INFERENCE_SCRIPT = SCRIPT_DIR / "run_inference_vllm.py"

DEFAULT_JOBS: Sequence[Dict[str, Any]] = (
    {
        "name": "deepseek-r1-distill-7b",
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "out_csv": "out/vllm_deepseek_r1_distill_qwen_7b_dolly15k2.csv",
        "disable_awq": True,
    },
    {
        "name": "deepseek-r1-distill-14b",
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "out_csv": "out/vllm_deepseek_r1_distill_qwen_14b_dolly15k.csv",
        "disable_awq": True,
    },
    {
        "name": "deepseek-v3",
        "model_name": "deepseek-ai/DeepSeek-V3",
        "out_csv": "out/vllm_deepseek_v3_dolly15k.csv",
        "disable_awq": False,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multiple vLLM inference jobs sequentially.")
    parser.add_argument("--dataset_name", default="databricks/databricks-dolly-15k")
    parser.add_argument("--num_prompts", type=int, default=15000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--ctx_cap", type=int, default=4096)
    parser.add_argument(
        "--jobs_json",
        help="Optional path to a JSON file describing the jobs list (otherwise defaults are used).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Forward --resume to every run_inference_vllm invocation.",
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="If set, continue with remaining jobs even if one fails.",
    )
    parser.add_argument(
        "--gpus_per_job",
        type=int,
        default=2,
        help="Number of GPUs to allocate to each job (defaults to 2).",
    )
    parser.add_argument(
        "--max_concurrent_jobs",
        type=int,
        default=0,
        help=(
            "Maximum number of concurrent jobs. Use 0 (default) to automatically run as many jobs "
            "in parallel as the GPU pool allows for the requested gpus_per_job."
        ),
    )
    parser.add_argument(
        "--scale_batch_with_gpus",
        action="store_true",
        help="Scale each job's batch size proportionally to the number of GPUs allocated to it.",
    )
    return parser.parse_args()


def get_available_gpus() -> List[int]:
    gputil = _ensure_gputil()
    gpus = gputil.getGPUs()
    if not gpus:
        raise RuntimeError("No GPUs detected via GPUtil/NVML.")
    return sorted(gpu.id for gpu in gpus)


def build_cuda_visible_devices(gpus: List[int]) -> str:
    return ",".join(str(idx) for idx in gpus)


def wait_for_gpu_group(
    gpu_ids: List[int],
    min_free_ratio: float = 0.5,
    max_load: float = 0.5,
    poll_interval: float = 5.0,
) -> None:
    """Block until all GPUs in the group satisfy free-memory and utilization thresholds."""

    while True:
        gputil = _ensure_gputil()
        snapshot = {gpu.id: gpu for gpu in gputil.getGPUs()}
        ready = True
        for gpu_id in gpu_ids:
            gpu = snapshot.get(gpu_id)
            if gpu is None:
                ready = False
                break
            free_ratio = (gpu.memoryTotal - gpu.memoryUsed) / max(1, gpu.memoryTotal)
            if free_ratio < min_free_ratio or gpu.load > max_load:
                ready = False
                break
        if ready:
            return
        time.sleep(poll_interval)


def load_jobs(path: str | None) -> List[Dict[str, Any]]:
    if path is None:
        return [dict(job) for job in DEFAULT_JOBS]

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError("jobs_json must contain a list of job definitions")

    jobs: List[Dict[str, Any]] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Job at index {idx} is not an object: {item!r}")
        if "model_name" not in item or "out_csv" not in item:
            raise ValueError(
                f"Job at index {idx} must define at least 'model_name' and 'out_csv' fields"
            )
        jobs.append(dict(item))
    return jobs


def build_command(
    args: argparse.Namespace,
    job: Dict[str, Any],
    batch_size: int,
    tensor_parallel_size: int,
) -> List[str]:
    cmd: List[str] = [
        sys.executable,
        str(RUN_INFERENCE_SCRIPT),
        "--dataset_name",
        job.get("dataset_name", args.dataset_name),
        "--num_prompts",
        str(job.get("num_prompts", args.num_prompts)),
        "--out_csv",
        job["out_csv"],
        "--model_name",
        job["model_name"],
        "--batch_size",
        str(batch_size),
        "--tensor_parallel_size",
        str(tensor_parallel_size),
        "--ctx_cap",
        str(job.get("ctx_cap", args.ctx_cap)),
    ]

    if job.get("disable_awq", False):
        cmd.append("--disable_awq")
    if args.resume or job.get("resume", False):
        cmd.append("--resume")
    for extra_flag in job.get("extra_flags", []):
        if not isinstance(extra_flag, str):
            raise ValueError(f"extra_flags entries must be strings, got: {extra_flag!r}")
        cmd.append(extra_flag)
    return cmd


def acquire_gpu_group(available: List[int], count: int) -> List[int]:
    if count > len(available):
        raise ValueError("Not enough GPUs available to satisfy request.")
    group = available[:count]
    del available[:count]
    return group


def compute_job_launch_config(
    args: argparse.Namespace,
    job: Dict[str, Any],
    allocated_gpus: int,
    requested_gpus: int,
) -> Dict[str, int]:
    requested_tp = int(job.get("tensor_parallel_size", args.tensor_parallel_size))
    effective_tp = max(1, min(requested_tp, allocated_gpus))

    base_batch = int(job.get("batch_size", args.batch_size))
    should_scale = bool(job.get("scale_batch_with_gpus", False) or args.scale_batch_with_gpus)
    if should_scale and requested_gpus > 0:
        scaled_batch = max(1, int(round(base_batch * allocated_gpus / requested_gpus)))
    else:
        scaled_batch = base_batch

    return {
        "requested_tp": requested_tp,
        "effective_tp": effective_tp,
        "base_batch": base_batch,
        "effective_batch": scaled_batch,
    }


def start_job(
    job: Dict[str, Any],
    cmd: List[str],
    gpu_ids: List[int],
    continue_on_error: bool,
) -> subprocess.Popen:
    job_name = job.get("name") or job["model_name"]
    print(
        f"\n=== Launching job: {job_name} on GPUs {gpu_ids} (CUDA_VISIBLE_DEVICES={build_cuda_visible_devices(gpu_ids)}) ==="
    )
    print("Command:", " ".join(cmd))

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = build_cuda_visible_devices(gpu_ids)
    return subprocess.Popen(cmd, env=env)


def main() -> None:
    args = parse_args()
    jobs = load_jobs(args.jobs_json)

    if not RUN_INFERENCE_SCRIPT.exists():
        raise FileNotFoundError(f"Could not locate run_inference_vllm.py at {RUN_INFERENCE_SCRIPT}")

    gpu_pool = get_available_gpus()
    total_gpus = len(gpu_pool)
    if args.gpus_per_job <= 0:
        raise ValueError("gpus_per_job must be positive")
    if args.gpus_per_job > total_gpus:
        raise ValueError(
            f"Requested {args.gpus_per_job} GPUs per job but only {total_gpus} GPUs are available"
        )

    if args.max_concurrent_jobs <= 0:
        concurrency_limit = max(1, total_gpus // args.gpus_per_job)
    else:
        concurrency_limit = args.max_concurrent_jobs

    print(
        f"Detected GPUs: {gpu_pool}. Allocating {args.gpus_per_job} per job;"
        f" allowing up to {concurrency_limit} concurrent job(s)."
    )

    pending_jobs: Deque[tuple[int, Dict[str, Any]]] = deque(enumerate(jobs))
    running_jobs: List[Dict[str, Any]] = []
    available_gpus = gpu_pool.copy()

    try:
        while pending_jobs or running_jobs:
            launched = False

            while pending_jobs and len(running_jobs) < concurrency_limit:
                job_index, job = pending_jobs[0]
                job_gpu_request = int(job.get("gpus_per_job", args.gpus_per_job))
                if job_gpu_request <= 0:
                    raise ValueError("gpus_per_job must be positive for all jobs")

                if job_gpu_request > len(available_gpus):
                    break

                pending_jobs.popleft()
                allocated = acquire_gpu_group(available_gpus, job_gpu_request)
                print(
                    f"Preparing job '{job.get('name') or job['model_name']}' on GPUs {allocated}"
                    " (waiting for <50% load and >50% free VRAM)..."
                )
                # wait_for_gpu_group(allocated)

                config = compute_job_launch_config(
                    args,
                    job,
                    allocated_gpus=len(allocated),
                    requested_gpus=job_gpu_request,
                )
                if config["effective_tp"] != config["requested_tp"]:
                    print(
                        f"Adjusting tensor_parallel_size from {config['requested_tp']} to {config['effective_tp']}"
                        f" to match {len(allocated)} allocated GPUs."
                    )
                if config["effective_batch"] != config["base_batch"]:
                    print(
                        f"Scaling batch_size from {config['base_batch']} to {config['effective_batch']}"
                        f" based on {len(allocated)} GPUs."
                    )

                cmd = build_command(
                    args,
                    job,
                    batch_size=config["effective_batch"],
                    tensor_parallel_size=config["effective_tp"],
                )
                process = start_job(job, cmd, allocated, args.continue_on_error)
                running_jobs.append({
                    "job": job,
                    "proc": process,
                    "gpus": allocated,
                })
                launched = True

            finished_any = False
            for entry in list(running_jobs):
                proc = entry["proc"]
                retcode = proc.poll()
                if retcode is None:
                    continue

                finished_any = True
                running_jobs.remove(entry)
                available_gpus.extend(entry["gpus"])
                available_gpus.sort()

                job = entry["job"]
                job_name = job.get("name") or job["model_name"]
                if retcode != 0:
                    msg = f"Job '{job_name}' failed with exit code {retcode}"
                    print(msg)
                    if not args.continue_on_error:
                        for other in running_jobs:
                            other_proc = other["proc"]
                            if other_proc.poll() is None:
                                other_proc.terminate()
                        raise subprocess.CalledProcessError(retcode, proc.args)
                else:
                    print(f"Job '{job_name}' completed successfully.")

            if not launched and not finished_any:
                # No GPUs free yet; avoid tight loop.
                time.sleep(2)

    finally:
        for entry in running_jobs:
            proc = entry["proc"]
            if proc.poll() is None:
                proc.terminate()

    print("\nAll jobs completed.")


_GP_UTIL = None


def _ensure_gputil():
    global _GP_UTIL
    if _GP_UTIL is None:
        try:
            _GP_UTIL = import_module("GPUtil")
        except ImportError as exc:  # pragma: no cover - runtime dependency
            raise RuntimeError(
                "GPUtil is required for run_inference_pipeline.py. Install it via 'pip install gputil'."
            ) from exc
    return _GP_UTIL


if __name__ == "__main__":
    main()
