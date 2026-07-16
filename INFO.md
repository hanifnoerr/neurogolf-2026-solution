# NeuroGolf 2026 final information

## Authoritative result

- Competition status: finished.
- Final retained submission: `final/submission.zip`.
- Iteration label retained only as a neutral identifier: `iter192`.
- Kaggle submission reference: `54746455`.
- Public score: `7414.86`.
- Private score: `7414.86`.
- SHA-256: `17b11ba66f3f53b260add6100504533fd1e323be8244aebb89b345037ea199b3`.
- ZIP contract: exactly 400 unique root members named `task001.onnx` through `task400.onnx`.

Treat the ZIP as immutable. A byte change invalidates the recorded SHA and breaks provenance to the
verified leaderboard result.

## Runtime contract

- Python: 3.11 recommended.
- NumPy: `2.4.4`.
- ONNX: `1.21.0`.
- ONNX Runtime: `1.24.4`.
- onnx-tool: `1.0.1`.

Install with `python -m pip install -r requirements.txt`, then run
`python scripts/verify_final.py`.

## What is preserved

- The final submission ZIP.
- The final standalone dashboard and its neutralized JSON payload.
- All 400 official local task JSON files and the local scoring utilities required by the audit.
- Minimal audit/integrity scripts.
- A compact task-candidate creation guide.
- SHA-256 checksums for every retained file.

## Reproducing the retained facts

1. Run `python scripts/verify_final.py` to verify the final SHA, canonical member names, dashboard,
   and 400 task JSON files.
2. Open `dashboard/dashboard.html` to inspect the final score history and task overview.
3. Run `python scripts/audit_task_list.py final/submission.zip --label final_full_reaudit` for the
   current local exact/runtime audit. This writes new evidence under `experiments/final_full_reaudit`.
4. Do not interpret a local score as the hidden leaderboard score. The verified leaderboard result is
   the `7414.86` result recorded above.
