"""
Unconditional molecular generation using vLLM.

Generation structure adapted from:
molecular_generation_c4/src/generate_qwen_vllm.py

Prompt:
molecular_generation_c4/src/prompting_unconditional.py
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import vllm

from vllm import LLM, SamplingParams

from common import (
    read_jsonl,
    append_jsonl,
    make_record,
)

from prompting_unconditional import (
    build_messages,
    ENABLE_THINKING,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]


def load_config(path):

    config_path = Path(path)

    if not config_path.is_absolute():
        config_path = PROJECT_DIR / config_path

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration not found: {config_path}"
        )

    with config_path.open(encoding="utf-8") as f:
        return json.load(f)


def preflight(engine_config):

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Request a GPU allocation first."
        )

    gpu_count = torch.cuda.device_count()

    tensor_parallel_size = int(
        engine_config.get("tensor_parallel_size", 1)
    )

    if gpu_count < tensor_parallel_size:
        raise RuntimeError(
            f"Requested tensor_parallel_size={tensor_parallel_size}, "
            f"but only {gpu_count} GPUs are visible."
        )

    gpu_memory = []

    for index in range(gpu_count):

        props = torch.cuda.get_device_properties(index)

        memory_gb = props.total_memory / (1024 ** 3)

        gpu_memory.append(memory_gb)

        print(
            f"GPU {index}: {props.name} | "
            f"{memory_gb:.1f} GiB"
        )

    visible_memory = sum(gpu_memory)

    minimum_vram = float(
        engine_config.get("minimum_gpu_vram_gb", 0)
    )

    cpu_offload = float(
        engine_config.get("cpu_offload_gb", 0)
    )

    print(
        "Total visible GPU memory:",
        round(visible_memory, 2),
        "GiB",
    )

    if minimum_vram > 0 and visible_memory < minimum_vram:

        if cpu_offload <= 0:
            raise RuntimeError(
                "Available GPU memory is below the configured minimum."
            )

        print(
            "WARNING: Configured GPU memory is below the model minimum. "
            "CPU offloading may be necessary."
        )


def load_engine(config, model_id):

    model_config = config["model"]
    engine_config = config["vllm"]

    print("\nPyTorch:", torch.__version__)
    print("vLLM:", vllm.__version__)
    print("Model:", model_id)

    preflight(engine_config)

    engine_kwargs = {
        "model": model_id,

        "trust_remote_code": bool(
            model_config.get("trust_remote_code", True)
        ),

        "dtype": model_config.get("dtype", "bfloat16"),

        "tensor_parallel_size": int(
            engine_config.get("tensor_parallel_size", 1)
        ),

        "max_model_len": int(
            engine_config.get("max_model_len", 4096)
        ),

        "max_num_seqs": int(
            engine_config.get("max_num_seqs", 4)
        ),

        "max_num_batched_tokens": int(
            engine_config.get("max_num_batched_tokens", 4096)
        ),

        "gpu_memory_utilization": float(
            engine_config.get("gpu_memory_utilization", 0.90)
        ),

        "enable_prefix_caching": bool(
            engine_config.get("enable_prefix_caching", True)
        ),

        "language_model_only": bool(
            engine_config.get("language_model_only", True)
        ),

        "seed": int(config.get("seed", 42)),

        "runner": "generate",
        "tokenizer_mode": (
            "deepseek_v4"
            if "deepseek-v4" in model_id.lower()
            else "auto"
        ),
    }

    cpu_offload = float(
        engine_config.get("cpu_offload_gb", 0)
    )

    if cpu_offload > 0:
        engine_kwargs["cpu_offload_gb"] = cpu_offload

    print("\nInitializing vLLM engine...")

    llm = LLM(**engine_kwargs)

    tokenizer = llm.get_tokenizer()

    print("vLLM engine initialized.")
    print("Tokenizer:", type(tokenizer).__name__)

    return llm, tokenizer


def prepare_prompt(tokenizer):
    """Build token IDs with the selected model's native chat template."""

    messages = build_messages()

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        add_generation_prompt=True,
        thinking=False,
        enable_thinking=False,
    )

    if hasattr(encoded, "keys"):
        prompt_token_ids = encoded["input_ids"]
    else:
        prompt_token_ids = encoded

    if hasattr(prompt_token_ids, "tolist"):
        prompt_token_ids = prompt_token_ids.tolist()

    if isinstance(prompt_token_ids, tuple):
        prompt_token_ids = list(prompt_token_ids)

    if (
        prompt_token_ids
        and isinstance(prompt_token_ids[0], list)
    ):
        prompt_token_ids = prompt_token_ids[0]

    if not isinstance(prompt_token_ids, list) or not prompt_token_ids:
        raise RuntimeError(
            f"Expected non-empty token IDs, got "
            f"{type(prompt_token_ids).__name__}"
        )

    rendered_prompt = tokenizer.decode(
        prompt_token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    return (
        {"prompt_token_ids": prompt_token_ids},
        messages,
        rendered_prompt,
    )


def make_sampling_params(seed, generation_config, model_id):

    do_sample = bool(
        generation_config.get("do_sample", True)
    )

    temperature = (
        float(generation_config.get("temperature", 1.0))
        if do_sample
        else 0.0
    )

    return SamplingParams(
        n=1,
        temperature=temperature,
        top_p=float(
            generation_config.get("top_p", 0.95)
        ),
        max_tokens=int(
            generation_config.get("max_new_tokens", 128)
        ),
        repetition_penalty=float(
            generation_config.get("repetition_penalty", 1.0)
        ),
        seed=int(seed),
        skip_special_tokens=("ether0" not in model_id.lower()),
    )



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="configs/unconditional.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--debug", action="store_true")

    args = parser.parse_args()

    config = load_config(args.config)

    model_config = config["model"]
    generation_config = config["generation"]
    engine_config = config["vllm"]

    manifest_path = PROJECT_DIR / config["paths"]["job_manifest"]
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            "Run python ../build_manifest.py --model <model_name> first."
        )

    jobs = read_jsonl(manifest_path)
    if not jobs:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    required = {"job_id", "seed"}
    for index, job in enumerate(jobs):
        missing = required - set(job)
        if missing:
            raise ValueError(
                f"Manifest job {index} missing fields: {sorted(missing)}"
            )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        jobs = jobs[:args.limit]

    model_id = args.model_id or model_config["model_id"]

    output_path = Path(
        args.output or config["paths"]["generation_output"]
    )
    if not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing = read_jsonl(output_path)
    completed_ids = {
        record["job_id"] for record in existing
    }

    pending_jobs = [
        job for job in jobs
        if job["job_id"] not in completed_ids
    ]

    print("Experiment:", config["experiment_name"])
    print("Model:", model_id)
    print("Manifest:", manifest_path)
    print("Total selected jobs:", len(jobs))
    print("Already completed:", len(completed_ids))
    print("Pending jobs:", len(pending_jobs))
    print("Output:", output_path)

    if not pending_jobs:
        print("All selected manifest jobs are complete.")
        return

    llm, tokenizer = load_engine(config, model_id)

    batch_size = int(engine_config.get("batch_size", 4))
    max_num_seqs = int(engine_config.get("max_num_seqs", 4))

    if batch_size <= 0 or batch_size > max_num_seqs:
        raise ValueError(
            "batch_size must be positive and cannot exceed max_num_seqs"
        )

    prepared_prompt, messages, rendered_prompt = prepare_prompt(tokenizer)

    if args.debug:
        print("\nRendered prompt:\n", rendered_prompt)

    started = time.perf_counter()
    completed_this_run = 0

    total_batches = math.ceil(len(pending_jobs) / batch_size)

    for batch_start in range(0, len(pending_jobs), batch_size):
        batch_jobs = pending_jobs[
            batch_start:batch_start + batch_size
        ]

        batch_number = batch_start // batch_size + 1

        prompts = [prepared_prompt for _ in batch_jobs]

        sampling_params = [
            make_sampling_params(job["seed"], generation_config, model_id)
            for job in batch_jobs
        ]

        print(
            f"\nBatch {batch_number}/{total_batches} "
            f"| jobs={len(batch_jobs)}"
        )

        outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            use_tqdm=False,
        )

        if len(outputs) != len(batch_jobs):
            raise RuntimeError(
                "vLLM returned a different number of outputs than submitted jobs"
            )

        for position, (job, result) in enumerate(
            zip(batch_jobs, outputs), start=1
        ):
            raw_output = (
                result.outputs[0].text if result.outputs else ""
            )

            generated_tokens = (
                len(result.outputs[0].token_ids)
                if result.outputs else 0
            )

            sampling_record = {
                "temperature": (
                    float(generation_config.get("temperature", 1.0))
                    if generation_config.get("do_sample", True)
                    else 0.0
                ),
                "top_p": float(generation_config.get("top_p", 0.95)),
                "max_new_tokens": int(
                    generation_config.get("max_new_tokens", 128)
                ),
                "repetition_penalty": float(
                    generation_config.get("repetition_penalty", 1.0)
                ),
                "seed": int(job["seed"]),
                "do_sample": bool(
                    generation_config.get("do_sample", True)
                ),
            }

            record = make_record(
                job_id=job["job_id"],
                model_id=model_id,
                seed=int(job["seed"]),
                messages=messages,
                rendered_prompt=rendered_prompt,
                raw_output=raw_output,
                backend=f"{model_id} | vLLM {vllm.__version__}",
                sampling_parameters=sampling_record,
                generated_tokens=generated_tokens,
            )

            record["finish_reason"] = (
                result.outputs[0].finish_reason if result.outputs else None
            )

            append_jsonl(output_path, record)
            completed_this_run += 1

            print(
                f"[{position}/{len(batch_jobs)}] "
                f"{job['job_id']} | "
                f"valid={record['valid']} | "
                f"SMILES={record['smiles'] or '<invalid>'}"
            )

            if args.debug:
                print("Raw output:", repr(raw_output))

    elapsed = time.perf_counter() - started
    all_records = read_jsonl(output_path)
    valid_count = sum(bool(r.get("valid")) for r in all_records)

    print("\nGeneration finished.")
    print("New records:", completed_this_run)
    print("Total records:", len(all_records))
    print("Valid molecules:", valid_count)
    print(
        "Validity:",
        round(100 * valid_count / max(len(all_records), 1), 2),
        "%"
    )
    print("Elapsed seconds:", round(elapsed, 2))
    print("Output:", output_path)


if __name__ == "__main__":
    main()
