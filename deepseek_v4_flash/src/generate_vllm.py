"""
Unconditional molecular generation through a vLLM OpenAI-compatible server.

Follows the calling pattern of Chemberta4_new:
  * vLLM serves the model (``vllm serve ...``); this script is only a client.
  * Requests go through litellm with the ``hosted_vllm/`` model prefix.
  * Thinking is switched off with ``chat_template_kwargs`` (both names, since
    Qwen/GLM read ``enable_thinking`` and DeepSeek V4 reads ``thinking``).
  * Requests run concurrently (``--workers``) and vLLM batches them server-side.
  * Finished jobs are appended to a JSONL checkpoint; a request that fails is
    NOT written, so running the same command again retries it.

Usage:
    vllm serve deepseek-ai/DeepSeek-V4-Flash-0731 --tensor-parallel-size 4 \
        --max-model-len 4096 --enable-prefix-caching --trust-remote-code
    export HOSTED_VLLM_API_BASE=http://localhost:8000/v1
    python deepseek_v4_flash/src/generate_vllm_server.py \
        --config configs/unconditional.json --limit 4 --debug \
        --output outputs/pilot_server.jsonl
"""

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (
    read_jsonl,
    append_jsonl,
    make_record,
)

from prompting_unconditional import build_messages


PROJECT_DIR = Path(__file__).resolve().parents[1]

API_BASE_ENV = "HOSTED_VLLM_API_BASE"
API_KEY_ENV = "HOSTED_VLLM_API_KEY"
DEFAULT_API_BASE = "http://localhost:8000/v1"
DEFAULT_API_KEY = "EMPTY"

REQUEST_TIMEOUT_SECONDS = 600.0
REQUEST_RETRIES = 3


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


def completion_params(model, messages, generation_config, seed):
    """Keyword arguments for one litellm.completion call."""

    do_sample = bool(generation_config.get("do_sample", True))

    temperature = (
        float(generation_config.get("temperature", 1.0))
        if do_sample
        else 0.0
    )

    extra_body = {
        # Thinking off. Templates ignore the key they do not use.
        "chat_template_kwargs": {
            "enable_thinking": False,
            "thinking": False,
        },
    }

    repetition_penalty = float(
        generation_config.get("repetition_penalty", 1.0)
    )

    if repetition_penalty != 1.0:
        extra_body["repetition_penalty"] = repetition_penalty

    return {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": float(generation_config.get("top_p", 0.95)),
        "max_tokens": int(generation_config.get("max_new_tokens", 128)),
        "seed": int(seed),
        "timeout": REQUEST_TIMEOUT_SECONDS,
        "num_retries": REQUEST_RETRIES,
        "api_base": os.getenv(API_BASE_ENV, DEFAULT_API_BASE),
        "api_key": os.getenv(API_KEY_ENV, DEFAULT_API_KEY),
        "extra_body": extra_body,
    }


def generate_one(job, model, messages, generation_config):
    """Send one request. Returns a dict; never raises."""

    import litellm
    from litellm import completion

    litellm.suppress_debug_info = True

    params = completion_params(
        model, messages, generation_config, job["seed"]
    )

    try:
        response = completion(**params)

    except Exception as exc:
        return {
            "job": job,
            "error": f"{type(exc).__name__}: {exc}",
        }

    choice = response.choices[0]
    message = choice.message
    usage = getattr(response, "usage", None)

    return {
        "job": job,
        "error": None,
        "text": message.content or "",
        "reasoning": (
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
            or ""
        ),
        "finish_reason": choice.finish_reason,
        "generated_tokens": (
            getattr(usage, "completion_tokens", 0) or 0
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="configs/unconditional.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--model",
        default=None,
        help="litellm model id, e.g. hosted_vllm/deepseek-ai/DeepSeek-V4-Flash-0731",
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--debug", action="store_true")

    args = parser.parse_args()

    if args.workers <= 0:
        raise ValueError("--workers must be positive")

    config = load_config(args.config)

    model_config = config["model"]
    generation_config = config["generation"]

    manifest_path = PROJECT_DIR / config["paths"]["job_manifest"]
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            "Run python build_manifest.py --model <model_name> first."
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

    model_id = model_config["model_id"]
    model = args.model or f"hosted_vllm/{model_id}"
    api_base = os.getenv(API_BASE_ENV, DEFAULT_API_BASE)

    output_path = Path(
        args.output or config["paths"]["generation_output"]
    )
    if not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing = read_jsonl(output_path)
    completed_ids = {record["job_id"] for record in existing}

    pending_jobs = [
        job for job in jobs
        if job["job_id"] not in completed_ids
    ]

    print("Experiment:", config["experiment_name"])
    print("Model:", model)
    print("Server:", api_base)
    print("Manifest:", manifest_path)
    print("Total selected jobs:", len(jobs))
    print("Already completed:", len(completed_ids))
    print("Pending jobs:", len(pending_jobs))
    print("Workers:", args.workers)
    print("Output:", output_path)

    if not pending_jobs:
        print("All selected manifest jobs are complete.")
        return

    messages = build_messages()

    if args.debug:
        print("\nMessages sent to the server:")
        print(json.dumps(messages, indent=2, ensure_ascii=False))

    started = time.perf_counter()
    counts = Counter()
    first_error = ""

    with ThreadPoolExecutor(max_workers=args.workers) as pool:

        futures = [
            pool.submit(
                generate_one, job, model, messages, generation_config
            )
            for job in pending_jobs
        ]

        for number, future in enumerate(as_completed(futures), start=1):

            result = future.result()
            job = result["job"]

            if result["error"]:
                # Not checkpointed: running the same command retries it.
                counts["failed"] += 1
                first_error = first_error or result["error"]
                print(f"[{number}/{len(futures)}] {job['job_id']} | FAILED")
                continue

            raw_output = result["text"]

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
                # The server renders the prompt; keep the messages it was given.
                rendered_prompt="(rendered by the vLLM server from messages)",
                raw_output=raw_output,
                backend=f"{model} | vLLM server",
                sampling_parameters=sampling_record,
                generated_tokens=result["generated_tokens"],
            )

            record["finish_reason"] = result["finish_reason"]

            if result["reasoning"]:
                record["reasoning"] = result["reasoning"]

            append_jsonl(output_path, record)
            counts["valid" if record["valid"] else "invalid"] += 1

            if args.debug or number % 100 == 0:
                print(
                    f"[{number}/{len(futures)}] {job['job_id']} | "
                    f"valid={record['valid']} | "
                    f"SMILES={record['smiles'] or '<invalid>'}"
                )

            if args.debug:
                print("Raw output:", repr(raw_output))

    elapsed = time.perf_counter() - started
    all_records = read_jsonl(output_path)
    valid_count = sum(bool(r.get("valid")) for r in all_records)

    print("\nGeneration finished.")
    print("This run:", dict(counts))
    print("Total records:", len(all_records))
    print("Valid molecules:", valid_count)
    print(
        "Validity:",
        round(100 * valid_count / max(len(all_records), 1), 2),
        "%"
    )
    print("Elapsed seconds:", round(elapsed, 2))
    print("Output:", output_path)

    if counts["failed"]:
        print(
            f"\n{counts['failed']} request(s) failed and were not saved. "
            "Run the same command again to retry them."
        )
        print("First error:", first_error)


if __name__ == "__main__":
    main()
