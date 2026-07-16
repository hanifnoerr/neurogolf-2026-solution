from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def patch_requests_ssl() -> None:
    """Force Kaggle SDK requests through this machine's broken CA chain."""
    import requests
    import urllib3

    old_send = requests.sessions.Session.send

    def send_no_verify(self, request, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["verify"] = False
        return old_send(self, request, **kwargs)

    requests.sessions.Session.send = send_no_verify
    urllib3.disable_warnings()


def get_api():
    patch_requests_ssl()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_manifest(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def env_python() -> Path:
    explicit = os.environ.get("NEUROGOLF_PYTHON")
    if explicit:
        return Path(explicit)
    return Path(r"<MINICONDA>\envs\neurogolf_restart\python.exe")
