import json
import re
import sys
from pathlib import Path
from datetime import datetime, timezone

from rdkit import Chem, RDLogger
from rdkit.Chem import (
    QED,
    Crippen,
    rdMolDescriptors,
    RDConfig,
)

RDLogger.DisableLog("rdApp.*")

# RDKit Ertl synthetic accessibility score
SA_SCORE_PATH = str(Path(RDConfig.RDContribDir) / "SA_Score")

if SA_SCORE_PATH not in sys.path:
    sys.path.append(SA_SCORE_PATH)

import sascorer


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def calculate_properties(smiles):
    if not smiles:
        return "", {}

    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return "", {}

        canonical = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )

        properties = {
            "logp": float(Crippen.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "sas": float(sascorer.calculateScore(mol)),
            "qed": float(QED.qed(mol)),
        }

        return canonical, properties

    except Exception:
        return "", {}


def extract_smiles(raw_output):
    """Extract the first RDKit-valid SMILES from model output."""

    if not raw_output:
        return "", ""

    text = str(raw_output).strip()

    # ether0 output format
    if "<|answer_start|>" in text:
        text = text.rsplit("<|answer_start|>", 1)[1]

    if "<|answer_end|>" in text:
        text = text.split("<|answer_end|>", 1)[0]

    # Remove ether0 reasoning block
    text = re.sub(
        r"<\|think_start\|>.*?<\|think_end\|>",
        "",
        text,
        flags=re.DOTALL,
    )

    # Existing SMILES extraction
    text = (
        text.replace("```smiles", "")
        .replace("```SMILES", "")
        .replace("```", "")
    )

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for line in lines:

        line = re.sub(
            r"^(smiles|molecule|output)\s*[:=]\s*",
            "",
            line,
            flags=re.IGNORECASE,
        )

        line = line.strip().strip("`'\"")

        candidates = [line]
        candidates.extend(line.split())

        for candidate in candidates:

            candidate = candidate.strip().strip("`'\";,")

            canonical, _ = calculate_properties(candidate)

            if canonical:
                return candidate, canonical

    return "", ""


def read_jsonl(path):
    path = Path(path)

    if not path.exists():
        return []

    records = []

    with path.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}, line {line_number}: {exc}"
                ) from exc

    return records


def append_jsonl(path, record):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def make_record(
    job_id,
    model_id,
    seed,
    messages,
    rendered_prompt,
    raw_output,
    backend,
    sampling_parameters,
    generated_tokens,
):

    raw_smiles, canonical = extract_smiles(raw_output)

    _, measured_properties = calculate_properties(canonical)

    return {
        "job_id": job_id,
        "experiment": "unconditional",
        "model": model_id,
        "backend": backend,
        "seed": seed,
        "messages": messages,
        "prompt": rendered_prompt,
        "raw_output": str(raw_output),
        "raw_smiles": raw_smiles,
        "smiles": canonical,
        "valid": bool(canonical),
        "measured_properties": measured_properties,
        "generated_tokens": generated_tokens,
        "request_parameters": sampling_parameters,
        "timestamp": timestamp(),
    }
