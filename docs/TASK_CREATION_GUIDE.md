# Creating a NeuroGolf task candidate

Use the selected task's JSON from `raw_data/taskNNN.json` as the task definition.

1. Inspect every `train`, `test`, and `arc-gen` input/output pair and state the transformation rule.
2. Extract the incumbent `taskNNN.onnx` from the current best 400-member submission.
3. Profile the incumbent's tensor memory and parameters before changing it.
4. Build a static-shape, opset-16 ONNX candidate using the workspace's supported ONNX/runtime versions.
5. Compare the candidate's raw output against the incumbent on official examples and arbitrary tensors.
6. Run the focused audit for task `NNN`; require `exact=1`, `runtime_ok=1`, and cost strictly below the incumbent.
7. Graft only the verified task into a copy of the current best archive and confirm the other 399 members are hash-identical.

Useful commands:

```powershell
python scripts/audit_task_list.py --help
python scripts/graft_submission.py --help
```

Do not replace the incumbent with a semantic approximation merely because it matches the supplied examples.
