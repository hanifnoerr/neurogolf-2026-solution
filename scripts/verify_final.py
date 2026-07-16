from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    state = json.loads((ROOT / "FINAL_STATE.json").read_text(encoding="utf-8"))
    submission = ROOT / state["submission_path"]
    failures: list[str] = []

    if not submission.exists():
        failures.append(f"missing final submission: {submission}")
    else:
        actual_sha = sha256(submission)
        if actual_sha != state["submission_sha256"]:
            failures.append(f"submission SHA mismatch: {actual_sha}")
        with zipfile.ZipFile(submission) as archive:
            names = archive.namelist()
        expected = {f"task{index:03d}.onnx" for index in range(1, 401)}
        if len(names) != 400 or len(set(names)) != 400 or set(names) != expected:
            failures.append("submission does not contain exactly 400 canonical root ONNX members")
        if any(not re.fullmatch(r"task\d{3}\.onnx", name) for name in names):
            failures.append("submission contains a non-canonical member name")

    data_dir = ROOT / state["official_local_data"]
    task_files = list(data_dir.glob("task[0-9][0-9][0-9].json"))
    if len(task_files) != 400:
        failures.append(f"expected 400 task JSON files, found {len(task_files)}")
    if not (data_dir / "neurogolf_utils" / "neurogolf_utils.py").exists():
        failures.append("missing local scoring utility")
    if not (ROOT / state["dashboard"]).exists():
        failures.append("missing dashboard")

    checksum_path = ROOT / "CHECKSUMS.sha256"
    if not checksum_path.exists():
        failures.append("missing CHECKSUMS.sha256")
    else:
        for line in checksum_path.read_text(encoding="utf-8-sig").splitlines():
            expected_hash, relative_path = line.split("  ", 1)
            retained_file = ROOT / relative_path
            if not retained_file.exists():
                failures.append(f"missing retained file: {relative_path}")
            elif sha256(retained_file) != expected_hash:
                failures.append(f"checksum mismatch: {relative_path}")

    if failures:
        print("ARCHIVE INVALID")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("ARCHIVE OK")
    print(f"score={state['public_score']:.2f}")
    print(f"submission_ref={state['submission_ref']}")
    print(f"sha256={state['submission_sha256']}")
    print("members=400 canonical")
    print("task_json=400")
    print("retained_checksums=verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
