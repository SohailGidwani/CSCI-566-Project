# One machine run queue

Place pending requests directly here as `*.yaml`. `done/` and `failed/` hold completed requests. `running/` holds claimed requests; inspect and log a killed run before manually retrying an interrupted request.

```yaml
config: configs/smoke.yaml
purpose: CPU smoke integration
owner: Tyler Davis
expected_wall_time: 2 minutes
task: smoke
```

Run `python3 -m scripts.run_queue --member 'Sohail Haresh Gidwani'` on Sohail's M4 Pro. Tasks are `smoke`, `audit`, `overfit`, `calibrate`; requests cannot contain shell commands. Use `--limit 1` to execute one request. Real runs require verified hardware; smoke works on any CPU. Each run records “ran by Sohail for <owner>”.
