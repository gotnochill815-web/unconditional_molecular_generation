# Unconditional Molecular Generation with vLLM

This repository runs three independent **unconditional molecular-generation** experiments:

| Experiment | Model ID | Runner directory |
|---|---|---|
| Qwen3.8 Flash Next | `Inferact/Qwen3.8-Flash-Next-NVFP4` | `qwen_flash_next/` |
| DeepSeek V4 Flash | `deepseek-ai/DeepSeek-V4-Flash-0731` | `deepseek_v4_flash/` |
| Ether0 | `futurehouse/ether0` | `ether0_vllm/` |

Each experiment has its own configuration, manifest, generation script, prompt builder, result file, and log file. The default configuration is **10,000 generations per model**. No training dataset is required: the model receives the unconditional chemistry prompt defined in that experiment's `src/prompting_unconditional.py`.

> Run the commands below from the repository root on a GPU compute node, with the Python environment containing a compatible vLLM installation already activated.

## 1. Repository structure

```text
unconditional_molecular_generation/
├── build_manifest.py
├── qwen_flash_next/
│   ├── configs/unconditional.json
│   ├── manifests/                 # Generation jobs and manifest metadata
│   ├── outputs/                   # Generated molecule records (JSONL)
│   ├── logs/                      # Console logs captured with tee
│   └── src/
│       ├── common.py
│       ├── generate_vllm.py
│       └── prompting_unconditional.py
├── deepseek_v4_flash/
│   ├── configs/unconditional.json
│   ├── manifests/
│   ├── outputs/
│   ├── logs/
│   └── src/
│       ├── common.py
│       ├── generate_vllm.py
│       └── prompting_unconditional.py
└── ether0_vllm/
    ├── configs/unconditional.json
    ├── manifests/
    ├── outputs/
    ├── logs/
    └── src/
        ├── common.py
        ├── generate_vllm.py
        └── prompting_unconditional.py
```

The `logs/` directories are created by the launch commands below. They are not created or populated automatically by the Python runners.

## 2. Connect to the GPU node and enter the repository

Connect to your cluster using SSH or MobaXterm, obtain a GPU compute-node allocation using your cluster's scheduler, and activate the Python environment where vLLM, PyTorch, Transformers, and RDKit are installed.

Then enter the repository:

```bash
cd /path/to/unconditional_molecular_generation
```

Confirm that the shell is on the GPU node and that the GPU is visible:

```bash
hostname
nvidia-smi
python -c "import torch, vllm; print('CUDA:', torch.cuda.is_available()); print('vLLM:', vllm.__version__)"
```

The model weights are downloaded from Hugging Face on the first load. Set the Hugging Face cache to a directory with sufficient storage, preferably the cluster's scratch or project storage:

```bash
export HF_HOME=/path/to/your/huggingface_cache
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HUB_CACHE"
```

Set these variables in each new session or in the scheduler job script. Authenticate with `hf auth login` only when the selected checkpoint requires Hugging Face access or authentication.

## 3. Choose the experiment and review its configuration

Before generating, open the configuration for the model you intend to run:

```text
qwen_flash_next/configs/unconditional.json
deepseek_v4_flash/configs/unconditional.json
ether0_vllm/configs/unconditional.json
```

The default generation settings in each configuration are:

| Setting | Default |
|---|---:|
| `generation.num_generations` | `10000` |
| `generation.temperature` | `1.0` |
| `generation.top_p` | `0.95` |
| `generation.max_new_tokens` | `128` |
| `generation.do_sample` | `true` |
| `generation.repetition_penalty` | `1.0` |
| `seed` | `42` |

The vLLM configuration controls the model's runtime, including `dtype`, `tensor_parallel_size`, `max_model_len`, `max_num_seqs`, `max_num_batched_tokens`, `gpu_memory_utilization`, and `batch_size`. Keep these settings compatible with the GPU allocation and the selected model. In particular, the requested tensor-parallel size must not exceed the number of GPUs allocated to the job.

The prompts are maintained separately for each experiment in `src/prompting_unconditional.py`. The generation scripts use the selected model tokenizer's chat template to format those messages.

## 4. Build the manifest for the selected model

A manifest contains one job for each requested generation. Each job has a stable `job_id` and its own seed. Build the manifest **after reviewing the model configuration**.

From the repository root, run only the command for the experiment you plan to launch:

```bash
# Qwen3.8 Flash Next
python build_manifest.py --model qwen_flash_next

# DeepSeek V4 Flash
python build_manifest.py --model deepseek_v4_flash

# Ether0
python build_manifest.py --model ether0_vllm
```

To create all three manifests in one command instead:

```bash
python build_manifest.py --model all
```

The builder reads `generation.num_generations`, `seed`, and `model.model_id` from each configuration. For the default 10,000-generation setting, it creates job IDs `unconditional_00001` through `unconditional_10000`, with seeds starting at `42` and increasing by one.

For each model, the generated files are:

```text
<model_directory>/manifests/unconditional_jobs.jsonl
<model_directory>/manifests/unconditional_manifest.json
```

The builder also writes the manifest paths into that model's `configs/unconditional.json` file. Rebuild the relevant manifest whenever you change the generation count or base seed. Do not rebuild or edit a manifest while its generation run is active.

## 5. Launch the full generation run

Run the selected command from the repository root. Each command starts the number of generations in that model's configuration. `tee` saves everything printed by the runner and vLLM to a log file while also displaying it in the terminal.

Use `set -o pipefail` so that a Python failure is not hidden by the `tee` command.

### Qwen3.8 Flash Next

```bash
mkdir -p qwen_flash_next/logs
set -o pipefail
python qwen_flash_next/src/generate_vllm.py \
  --config configs/unconditional.json \
  2>&1 | tee qwen_flash_next/logs/unconditional_10k.log
```

### DeepSeek V4 Flash

```bash
mkdir -p deepseek_v4_flash/logs
set -o pipefail
python deepseek_v4_flash/src/generate_vllm.py \
  --config configs/unconditional.json \
  2>&1 | tee deepseek_v4_flash/logs/unconditional_10k.log
```

### Ether0

```bash
mkdir -p ether0_vllm/logs
set -o pipefail
python ether0_vllm/src/generate_vllm.py \
  --config configs/unconditional.json \
  2>&1 | tee ether0_vllm/logs/unconditional_10k.log
```

Run one model at a time unless you have allocated enough separate GPU resources and memory for concurrent model instances. For long runs, use your cluster's batch scheduler or a persistent terminal session so that the generation process is not terminated when your SSH connection closes.

## 6. Where the results and logs are saved

**Generation results (JSONL)** are written to the `generation_output` path in each model's configuration. With the repository's default configurations, the files are:

| Experiment | Generated records | Run log |
|---|---|---|
| Qwen3.8 Flash Next | `qwen_flash_next/outputs/unconditional_10k.jsonl` | `qwen_flash_next/logs/unconditional_10k.log` |
| DeepSeek V4 Flash | `deepseek_v4_flash/outputs/unconditional_10k.jsonl` | `deepseek_v4_flash/logs/unconditional_10k.log` |
| Ether0 | `ether0_vllm/outputs/unconditional_10k.jsonl` | `ether0_vllm/logs/unconditional_10k.log` |

The distinction is important:

- The **`.jsonl` file** contains one structured record per generation, including the raw output, extracted SMILES, validity, molecular descriptors, seed, request parameters, and timestamp.
- The **`.log` file** contains the console output captured by `tee`, including vLLM startup messages, model-loading information, batch progress, per-job validity/SMILES summaries, errors, and the final run summary.

The Python runner does not create a `.log` file by itself. The `.log` file is created because the launch command redirects standard output and standard error through `tee`.

## 7. Monitor a run

While the process is running, open another terminal on the same filesystem and follow the log:

```bash
tail -f deepseek_v4_flash/logs/unconditional_10k.log
```

Replace the path with the Qwen or Ether0 log path when monitoring those runs.

To view the most recent log lines after a run:

```bash
tail -n 80 deepseek_v4_flash/logs/unconditional_10k.log
```

To count the records currently written to the JSONL output:

```bash
wc -l deepseek_v4_flash/outputs/unconditional_10k.jsonl
```

To check how many output records are marked valid:

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("deepseek_v4_flash/outputs/unconditional_10k.jsonl")
records = [json.loads(line) for line in path.open() if line.strip()]
valid = sum(bool(record.get("valid")) for record in records)

print("Records:", len(records))
print("Valid:", valid)
print("Invalid:", len(records) - valid)
print("Validity (%):", round(100 * valid / max(len(records), 1), 2))
PY
```

Change the JSONL path to inspect Qwen or Ether0.

## 8. Resume an interrupted generation run

The runner checks the existing output JSONL file for completed `job_id` values before starting. It skips those IDs and generates only pending jobs.

To resume, use the **same configuration, manifest, and output file**, and execute the same launch command again. For example:

```bash
set -o pipefail
python deepseek_v4_flash/src/generate_vllm.py \
  --config configs/unconditional.json \
  2>&1 | tee -a deepseek_v4_flash/logs/unconditional_10k.log
```

Use `tee -a` when resuming so that new console output is appended to the existing log rather than replacing it. The JSONL output is also append-only. Do not delete the JSONL file if you want the runner to skip already completed generations.

## 9. Change the number of generations

To change the number of molecules, edit the selected model's configuration. For example:

```json
"generation": {
  "num_generations": 10000
}
```

Set `num_generations` to the desired count, save the configuration, and rebuild that model's manifest. For example:

```bash
python build_manifest.py --model deepseek_v4_flash
```

Then launch the DeepSeek runner using the command in Section 5. Use the corresponding model name for Qwen or Ether0. Do not change the generation count, seed, or manifest while a run is in progress.

## 10. Output record fields

Each line of a model's output JSONL file is a separate JSON object. The main fields are:

- `job_id`: unique generation job identifier.
- `experiment`: generation type (`unconditional`).
- `model`: Hugging Face model ID used for generation.
- `backend`: model ID and vLLM version.
- `seed`: seed assigned to that generation.
- `messages`: system and user messages passed to the tokenizer chat template.
- `prompt`: rendered prompt sent to the model.
- `raw_output`: unmodified generated text.
- `raw_smiles`: extracted SMILES text before canonicalization.
- `smiles`: canonical SMILES when RDKit accepts the molecule.
- `valid`: whether a valid SMILES was extracted and parsed.
- `measured_properties`: LogP, TPSA, SAS, and QED for valid molecules.
- `generated_tokens`: number of generated tokens.
- `request_parameters`: sampling settings for the job.
- `timestamp`: UTC timestamp for the record.


## 11. Reproducibility

- Run each model with its own config, manifest, JSONL output, and log file.
- The default generation count is 10,000 per model.
- The default base seed is `42`; the manifest assigns `base_seed + job_index` to each job.
- Default sampling settings are temperature `1.0`, top-p `0.95`, maximum new tokens `128`, sampling enabled, and repetition penalty `1.0`.
- Keep the config, manifest, JSONL output, and log from each run together when archiving experiment results.
- Record the GPU model, NVIDIA driver/CUDA, Python, PyTorch, Transformers, RDKit, and vLLM versions used for the run.

## References

- [molecular_generation_c4](https://github.com/gotnochill815-web/molecular_generation_c4)
- [Chemberta4_new](https://github.com/Harindhar10/Chemberta4_new)
- [vLLM documentation](https://docs.vllm.ai/)
