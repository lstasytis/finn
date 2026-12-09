# Results of the place-and-route scalability benchmark (snapshot)

Written by `fast_pnr/scripts` (`run_sweep.py`, `margin_rerun.py`, `make_report.py`); all sweeps finished on 2026-12-05.

| file | content |
|---|---|
| `results.jsonl`, `layers/results.jsonl` | rows of the current flow (dfx1 v5, sweep restarted 2026-11-25 09:43) |
| `report/pnr_scaling.tex`, `report/fig/` | report generated from those rows (`make_report.py`) |
| `results_v4.jsonl`, `layers/results_v4.jsonl`, `report_v4/` | rows and report before the fix of commit 4f85523ca. Their U55C 300 MHz points on the wide-IODMA shell are bounded by a shell-to-module boundary route (WNS -1.03 ns for every model); the 100 / 200 MHz points met timing with that path included |
| `proof/proof_<board>.json` | `test_shell_time_excluded` (all 12 checks passed on both boards, flow v4) |
| `verify/*.json` | `verify_accel` of the VGG10 0.25x U55C build, flow v4 and v5 (outputs match) |
| `sweep.log` | the drivers' log |
| `results_v80margin.jsonl`, `layers/results_v80margin.jsonl`, `NOTES_v80_margin.md` | V80 300 MHz re-runs against the static design with timing margin, and why |
| `verify/mobilenet_v1_s1_u55c_clk100.json`, `verify/resnet50_s1_v80_clk100.json`, `verify/NOTES_verify.md` | `verify_accel` of the 1x builds (outputs match) |

Paths inside the rows (`dir`, `partial`, ...) are those of the machine the sweep ran on.
