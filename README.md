# NeuroGolf 2026 Solution

**🥉 Bronze Medal · 259th place**

![NeuroGolf dashboard](assets/dashboard.png)

This repository contains the final retained submission for The 2026 NeuroGolf Championship, along
with the local dashboard and the files required to verify its integrity.

## Result

| Item | Value |
| --- | ---: |
| Public score | **7414.86** |
| Private score | **7414.86** |
| Submission members | `400` canonical ONNX models |
| Submission size | `358,241` bytes (`349.84 KiB`) |
| SHA-256 | `17b11ba66f3f53b260add6100504533fd1e323be8244aebb89b345037ea199b3` |

The final artifact is [final/submission.zip](final/submission.zip). It contains one root-level model
for each task, named `task001.onnx` through `task400.onnx`.

## Repository contents

- `final/submission.zip`: leaderboard-verified final submission.
- `dashboard/dashboard.html`: standalone submission and task dashboard.
- `dashboard/task_dashboard_data.json`: neutralized dashboard data.
- [raw_data](raw_data): local task data and scoring utilities.
- `scripts/verify_final.py`: final artifact and retained-file integrity checks.
- `scripts/audit_task_list.py`: focused or full local task audit.
- `FINAL_STATE.json`: machine-readable result metadata.
- `CHECKSUMS.sha256`: SHA-256 manifest for retained files.

## Environment

The evaluation environment used these package versions:

```text
numpy==2.4.4
onnx==1.21.0
onnxruntime==1.24.4
onnx-tool==1.0.1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Verify the final artifact

```bash
python scripts/verify_final.py
```

Expected output:

```text
ARCHIVE OK
score=7414.86
sha256=17b11ba66f3f53b260add6100504533fd1e323be8244aebb89b345037ea199b3
members=400 canonical
task_json=400
retained_checksums=verified
```

## Run a local audit

Audit selected tasks:

```bash
python scripts/audit_task_list.py final/submission.zip --label selected_tasks --tasks 1,54,233
```

Audit all 400 tasks:

```bash
python scripts/audit_task_list.py final/submission.zip --label full_reaudit
```

Local task data does not reproduce hidden leaderboard evaluation. The recorded competition result is
the final public and private leaderboard score.

Additional archive details are available in [INFO.md](INFO.md).
