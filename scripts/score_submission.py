from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort

from kaggle_api import file_manifest, project_root, sha256_file, write_json


def find_data_dir(root: Path) -> Path:
    meta = root / "data" / "current" / "download_meta.json"
    if meta.exists():
        candidate = Path(json.loads(meta.read_text(encoding="utf-8"))["current_data_dir"])
        if candidate.exists():
            return candidate
    raw = root / "data" / "current" / "raw"
    for candidate in [raw / "neurogolf-2026", raw / "neurogolf-2026.zip", raw]:
        if candidate.is_dir() and list(candidate.glob("task001.json")):
            return candidate
    for candidate in raw.rglob("*"):
        if candidate.is_dir() and list(candidate.glob("task001.json")):
            return candidate
    raise FileNotFoundError("Could not find current downloaded task JSON files.")


def load_utils(data_dir: Path):
    util_path = data_dir / "neurogolf_utils" / "neurogolf_utils.py"
    if not util_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("current_neurogolf_utils", util_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def expected_names(task_count: int = 400) -> set[str]:
    return {f"task{i:03d}.onnx" for i in range(1, task_count + 1)}


def extract_submission(zip_path: Path, work_dir: Path) -> Path:
    out = work_dir / "submission"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    return out


def load_task_examples(task_path: Path) -> list[dict[str, Any]]:
    data = json.loads(task_path.read_text(encoding="utf-8"))
    examples = []
    for split in ["train", "test", "arc-gen"]:
        for idx, pair in enumerate(data.get(split, [])):
            if "input" in pair and "output" in pair:
                examples.append({"split": split, "pair_id": idx, "input": pair["input"], "output": pair["output"]})
    return examples


def infer_io_names(model_path: Path) -> tuple[str, str]:
    model = onnx.load(str(model_path))
    inputs = [x.name for x in model.graph.input]
    outputs = [x.name for x in model.graph.output]
    if not inputs or not outputs:
        raise ValueError("Model must have at least one input and one output.")
    return inputs[0], outputs[0]


def run_model(model_path: Path, example: dict[str, Any], official_utils) -> Any:
    if official_utils is not None and hasattr(official_utils, "convert_to_numpy"):
        benchmark = official_utils.convert_to_numpy(example)
        if benchmark is None:
            raise RuntimeError("official convert_to_numpy returned None")
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        result = sess.run(["output"], {"input": benchmark["input"]})[0]
        if hasattr(official_utils, "convert_from_numpy"):
            return official_utils.convert_from_numpy((result > 0.0).astype(float))
        return np.asarray(result).astype(int).tolist()

    input_name, output_name = infer_io_names(model_path)
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    arr = np.asarray(example["input"])
    candidates = [
        arr.astype(np.int64),
        arr.astype(np.float32),
        arr[None, None].astype(np.float32),
        arr[None].astype(np.float32),
    ]
    last_err = None
    for candidate in candidates:
        try:
            out = sess.run([output_name], {input_name: candidate})[0]
            out = np.asarray(out)
            out = np.squeeze(out)
            return out.astype(int).tolist()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(str(last_err))


def count_params(model: onnx.ModelProto) -> int:
    total = 0
    for tensor in model.graph.initializer:
        n = 1
        for dim in tensor.dims:
            n *= int(dim)
        total += n
    return int(total)


def validate_one(model_path: Path, task_path: Path, task_id: str, official_utils) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task_id": task_id,
        "model_file": model_path.name,
        "exists": model_path.exists(),
        "onnx_load": False,
        "onnx_check": False,
        "runtime_ok": False,
        "exact": False,
        "num_examples": 0,
        "num_exact": 0,
        "params": None,
        "cost": None,
        "macs": None,
        "memory": None,
        "local_task_score": None,
        "error": "",
    }
    if not model_path.exists():
        row["error"] = "missing model"
        return row
    try:
        model = onnx.load(str(model_path))
        row["onnx_load"] = True
        row["params"] = count_params(model)
        onnx.checker.check_model(model)
        row["onnx_check"] = True
        if official_utils is not None:
            for fn_name in ["score_network", "calculate_score", "score_model"]:
                fn = getattr(official_utils, fn_name, None)
                if callable(fn):
                    try:
                        row["cost"] = fn(model)
                    except Exception as exc:  # noqa: BLE001
                        row["cost"] = f"official scorer error: {exc}"
                    break
        examples = load_task_examples(task_path)
        row["num_examples"] = len(examples)
        exact = 0
        wrong = []
        start = time.time()
        for example in examples:
            pred = run_model(model_path, example, official_utils)
            ok = pred == example["output"]
            exact += int(ok)
            if not ok and len(wrong) < 3:
                wrong.append({"split": example["split"], "pair_id": example["pair_id"]})
        row["runtime_ok"] = True
        row["num_exact"] = exact
        row["exact"] = exact == len(examples) and len(examples) > 0
        row["local_task_score"] = exact / max(1, len(examples))
        row["seconds"] = round(time.time() - start, 6)
        row["fail_examples"] = wrong
    except Exception as exc:  # noqa: BLE001
        row["error"] = repr(exc)
    return row


def score_submission(zip_path: Path, label: str, start_task: int = 1, limit: int | None = None) -> dict[str, Any]:
    root = project_root()
    data_dir = find_data_dir(root)
    official_utils = load_utils(data_dir)
    out_dir = root / "experiments" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        submission_dir = extract_submission(zip_path, Path(td))
        model_files = {p.name: p for p in submission_dir.rglob("*.onnx")}
        rows = []
        end_task = 400 if limit is None else min(400, start_task + limit - 1)
        for idx in range(start_task, end_task + 1):
            name = f"task{idx:03d}.onnx"
            print(f"scoring {name}", flush=True)
            rows.append(validate_one(model_files.get(name, submission_dir / name), data_dir / f"task{idx:03d}.json", f"task{idx:03d}", official_utils))

    csv_path = out_dir / "task_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "label": label,
        "zip": str(zip_path),
        "zip_sha256": sha256_file(zip_path),
        "task_start": start_task,
        "task_end": end_task,
        "onnx_files": len([r for r in rows if r["exists"]]),
        "exact_tasks": sum(1 for r in rows if r["exact"]),
        "runtime_ok_tasks": sum(1 for r in rows if r["runtime_ok"]),
        "mean_public_pair_exactness": sum(float(r.get("local_task_score") or 0) for r in rows) / max(1, len(rows)),
        "csv": str(csv_path),
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "manifest.json", file_manifest(out_dir))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("--label", default=None)
    parser.add_argument("--start-task", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    label = args.label or args.zip.stem
    result = score_submission(args.zip, label, args.start_task, args.limit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
