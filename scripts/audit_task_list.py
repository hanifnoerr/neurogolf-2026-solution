from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime

from kaggle_api import project_root, sha256_file, write_json
from score_submission import find_data_dir


def display_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def sanitize_text(text: str) -> str:
    root = project_root()
    replacements = {
        str(root): "<WORKSPACE>",
        str(root).replace("\\", "\\\\"): "<WORKSPACE>",
        str(Path.home()): "<HOME>",
        str(Path.home()).replace("\\", "\\\\"): "<HOME>",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def load_utils(data_dir: Path):
    util_path = data_dir / "neurogolf_utils" / "neurogolf_utils.py"
    spec = importlib.util.spec_from_file_location("current_neurogolf_utils", util_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def read_tasks(tasks_arg: str | None, tasks_file: Path | None) -> list[int]:
    if tasks_file:
        text = tasks_file.read_text(encoding="utf-8")
    else:
        text = tasks_arg or ""
    tasks = []
    for part in text.replace("\n", ",").split(","):
        part = part.strip()
        if part:
            tasks.append(int(part.replace("task", "")))
    return sorted(set(tasks))


def load_examples(data_dir: Path, task_num: int) -> list[dict[str, Any]]:
    data = json.loads((data_dir / f"task{task_num:03d}.json").read_text(encoding="utf-8"))
    return data.get("train", []) + data.get("test", []) + data.get("arc-gen", [])


def audit_one(model_path: Path, task_num: int, data_dir: Path, utils, trace_dir: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "task_id": f"task{task_num:03d}",
        "model_file": model_path.name,
        "filesize": model_path.stat().st_size if model_path.exists() else "",
        "exists": model_path.exists(),
        "onnx_load": False,
        "runtime_ok": False,
        "exact": False,
        "num_examples": 0,
        "num_exact": 0,
        "memory": "",
        "params": "",
        "cost": "",
        "public_points": "",
        "seconds": "",
        "error": "",
    }
    if not model_path.exists():
        row["error"] = "missing model"
        return row
    start = time.time()
    try:
        trace_dir.mkdir(parents=True, exist_ok=True)
        model = onnx.load(str(model_path))
        row["onnx_load"] = True
        sanitized = utils.sanitize_model(model)
        if not sanitized:
            row["error"] = "sanitize_model returned None"
            return row
        options = onnxruntime.SessionOptions()
        options.enable_profiling = True
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.profile_file_prefix = str(trace_dir / f"{task_num:03d}")
        session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options, providers=["CPUExecutionProvider"])

        exact = 0
        scored_examples = 0
        examples = load_examples(data_dir, task_num)
        row["num_examples"] = len(examples)
        for example in examples:
            benchmark = utils.convert_to_numpy(example)
            if not benchmark:
                continue
            scored_examples += 1
            output = utils.run_network(session, benchmark["input"])
            exact += int(np.array_equal(output, benchmark["output"]))
        trace_path = session.end_profiling()
        memory, params = utils.score_network(sanitized, trace_path)
        row["runtime_ok"] = True
        row["num_scored_examples"] = scored_examples
        row["num_skipped_examples"] = len(examples) - scored_examples
        row["num_exact"] = exact
        row["exact"] = exact == scored_examples and scored_examples > 0
        row["memory"] = memory if memory is not None else ""
        row["params"] = params if params is not None else ""
        if memory is not None and params is not None:
            row["cost"] = memory + params
            row["public_points"] = max(1.0, 25.0 - math.log(max(1.0, memory + params))) if row["exact"] else 0.0
    except Exception:
        row["error"] = sanitize_text(traceback.format_exc(limit=5))
    row["seconds"] = round(time.time() - start, 6)
    return row


def write_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tasks", default=None, help="Comma/newline separated task ids, e.g. 1,2,347")
    parser.add_argument("--tasks-file", type=Path, default=None)
    args = parser.parse_args()

    root = project_root()
    data_dir = find_data_dir(root)
    utils = load_utils(data_dir)
    tasks = read_tasks(args.tasks, args.tasks_file)
    if not tasks:
        tasks = list(range(1, 401))

    out_dir = root / "experiments" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    csv_path = out_dir / "task_scores.csv"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        sub_dir = td_path / "submission"
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(sub_dir)
        model_files = {p.name: p for p in sub_dir.rglob("*.onnx")}
        trace_dir = td_path / "traces"
        trace_dir.mkdir()
        for idx, task_num in enumerate(tasks, 1):
            name = f"task{task_num:03d}.onnx"
            print(f"[{idx}/{len(tasks)}] auditing {name}", flush=True)
            rows.append(audit_one(model_files.get(name, sub_dir / name), task_num, data_dir, utils, trace_dir))
            write_rows(csv_path, rows)

    summary = {
        "label": args.label,
        "zip": display_path(args.zip, root),
        "zip_sha256": sha256_file(args.zip),
        "tasks": len(rows),
        "exact_tasks": sum(1 for row in rows if row.get("exact") is True),
        "runtime_ok_tasks": sum(1 for row in rows if row.get("runtime_ok") is True),
        "total_public_points": sum(float(row.get("public_points") or 0) for row in rows),
        "csv": display_path(csv_path, root),
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
