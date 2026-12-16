# Lab 15 execution

The frozen source root on this host is `D:/Projects/rotation/mod-rot-4/outputs`. Run commands from the DSC worktree root.

```powershell
python -B metric_lab/15_data_supported_curvature/run.py prepare --source-root D:/Projects/rotation/mod-rot-4/outputs
python -B -m unittest discover -s metric_lab/15_data_supported_curvature/tests -v
python -B metric_lab/15_data_supported_curvature/run_all.py --wave DSC-00 --run-id DSC00
python -B metric_lab/15_data_supported_curvature/run_all.py --wave DSC-A --run-id DSCA01 --stage P0
python -B metric_lab/15_data_supported_curvature/collect.py --run-id DSCA01 --verify
```

Use `--resume` for interrupted work with unchanged code and manifest. The active lock records the process ID. Check that the process has exited before removing a lock left by an abrupt termination. The key ZIP omits observations and checkpoints. Its large-array index gives paths and hashes for the separate moment and rotation arrays. The Git push uses only the independent branch `lab15-data-supported-curvature`.
