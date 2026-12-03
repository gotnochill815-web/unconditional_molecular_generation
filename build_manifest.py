import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent

MODELS = [
    "qwen_flash_next",
    "deepseek_v4_flash",
    "ether0_vllm",
]


def build_manifest(model_name):
    model_dir = ROOT / model_name
    config_path = model_dir / "configs" / "unconditional.json"

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    with config_path.open(encoding="utf-8") as f:
        config = json.load(f)

    total = int(config["generation"]["num_generations"])
    base_seed = int(config.get("seed", 42))
    model_id = config["model"]["model_id"]

    if total <= 0:
        raise ValueError("num_generations must be positive")

    manifest_dir = model_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    jobs_path = manifest_dir / "unconditional_jobs.jsonl"
    metadata_path = manifest_dir / "unconditional_manifest.json"

    jobs = []

    for index in range(total):
        jobs.append({
            "job_index": index,
            "job_id": f"unconditional_{index + 1:05d}",
            "experiment": "unconditional",
            "model": model_id,
            "seed": base_seed + index,
        })

    with jobs_path.open("w", encoding="utf-8") as f:
        for job in jobs:
            f.write(json.dumps(job) + "\n")

    metadata = {
        "project": config["project"],
        "experiment_name": config["experiment_name"],
        "model": model_id,
        "generation_type": "unconditional",
        "num_generations": total,
        "base_seed": base_seed,
        "seed_strategy": "base_seed + job_index",
        "thinking": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(jobs_path.relative_to(model_dir)),
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Add manifest paths to the model configuration.
    config.setdefault("paths", {})
    config["paths"]["job_manifest"] = "manifests/unconditional_jobs.jsonl"
    config["paths"]["manifest_metadata"] = "manifests/unconditional_manifest.json"

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    print(f"\nModel: {model_name}")
    print(f"HF model: {model_id}")
    print(f"Generations: {total}")
    print(f"Jobs created: {len(jobs)}")
    print(f"Job manifest: {jobs_path}")
    print(f"Metadata: {metadata_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=MODELS + ["all"],
        default="all",
    )
    args = parser.parse_args()

    selected = MODELS if args.model == "all" else [args.model]

    for model_name in selected:
        build_manifest(model_name)

    print("\nAll requested manifests created.")


if __name__ == "__main__":
    main()
