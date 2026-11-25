# Results of the place-and-route scalability benchmark (snapshot)

Copied from the data directory of the running sweep (`$PNR_SCALING_DIR`); the sweep is not finished.

| file | content |
|---|---|
| `results.jsonl`, `layers/results.jsonl` | rows of the current flow (dfx1 v5, sweep restarted 2026-11-25 09:43) |
| `report/pnr_scaling.tex`, `report/fig/` | report generated from those rows (`make_report.py`) |
| `results_v4.jsonl`, `layers/results_v4.jsonl`, `report_v4/` | rows and report before the fix of commit 4f85523ca. Their U55C 300 MHz points on the wide-IODMA shell are bounded by a shell-to-module boundary route (WNS -1.03 ns for every model); the 100 / 200 MHz points met timing with that path included |
| `proof/proof_<board>.json` | `test_shell_time_excluded` (all 12 checks passed on both boards, flow v4) |
| `verify/*.json` | `verify_accel` of the VGG10 0.25x U55C build, flow v4 and v5 (outputs match) |
| `sweep_log.txt` | the drivers' log |

Paths inside the rows (`dir`, `partial`, ...) are those of the machine the sweep ran on.
