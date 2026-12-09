<!--
Copyright Advanced Micro Devices, Inc.
SPDX-License-Identifier: BSD-3-Clause
-->

# fast_pnr: place-and-route experiments of the island / DFX flows

```
fast_pnr/
  scripts/   the experiments: they build the benchmarks of tests/benchmark (and single layers)
             with the flows of src/finn/util/rwislands and time every step
  results/   what they produce: results*.jsonl, layers/, sweep.log, report/ (tex + figures),
             proof/, verify/
  env.sh     environment (tools, PYTHONPATH, build and results directories)
  AGENT_GUIDE.md   how to run things on the 128-thread machine, pitfalls, state
```

The bulky artifacts (run directories with the Vivado builds, shells, static designs, folded
models) are not here: they go to `$PNR_SCALING_DIR` (`env.sh`:
`/home/lstasytis/finn/build/finn_build/pnrscale/pnr_scaling`).

## Place-and-route scalability benchmark

How does the time from synthesis to bitstream grow with the size of a model: linearly or worse?
Every benchmark model is folded to 0.25x, 0.5x, 1x, 2x, 4x and 8x of its committed folding's
throughput and built for the **U55C** and the **V80** at **100, 200 and 300 MHz**. The time of
every step is recorded: synthesis, place, route, bitstream.

## What is measured

A point is built with the island flow in its single-partition mode
(`finn.util.rwislands.dfx1`, `PYNQBuild(dynarapid={"flow": "islands", "islands": "dfx"})`):

```
once per (board, clock, IODMA interface), cached, NOT part of any point's time:
  shell         block design (U55C: XDMA; V80: CIPS), synthesized, placed, routed, locked
  static        the shell's accelerator cell made a DFX reconfigurable partition over the rest of
                the device (grey box), placed, routed, full bitstream, locked with the partition empty
per point (timed):
  synth         out-of-context synthesis of the model's nodes (in parallel) + netlist link
  place         opt_design, place_design, phys_opt_design   (in the locked static design)
  route         route_design
  bitstream     partial bitstream of the partition
  other         the rest of that Vivado session: open the static checkpoint, read the module, reports
```

The model is one island: all of it is placed and routed in one run, as in a regular build, but
nothing of the shell is. `test_shell_time_excluded` checks that empirically (cold vs warm shell
library, same shell for another model, artifacts bit-identical afterwards, no shell synthesis
or implementation in the timed session, the steps add up to the flow's wall-clock time).

Scaling: `frontend()` runs FINN's folding search with `scale x` the committed folding's estimated
throughput as the target, without relaxation, so the design keeps growing where the model's
throughput saturates (same method as `experiments/dynarapid/run_parallelism_scaling.sh`). The
folding is clock independent; HLS / RTL generation happens per point at its clock (untimed).
Vivado default directives on both boards; 8 P&R threads; one lane of 8 cores / 16 threads per point.

## Running

```bash
source fast_pnr/env.sh               # builds under $PNR_SCALING_DIR, results in fast_pnr/results
cd fast_pnr/scripts

# 1. the proof (uses its own, fresh shell library under proof/<board>/shells)
pytest -m pnr_scaling -k "shell_time_excluded and U55C" -s .

# 2. single points
pytest -m pnr_scaling -k "point and kws and U55C and x0p25 and 100MHz" .

# 3. the sweep: scale by scale, on disjoint CPU lanes; resumable; report regenerated per point
setsid nohup python run_sweep.py > sweep.out 2>&1 &
python make_report.py               # ../results/report/pnr_scaling.tex + fig/<model>_<board>.pdf
```

`results.jsonl` has one row per run (`pnr_scaling.point_record`); the first point of a board /
clock builds the shell and is repeated automatically (`shell_status` / `static_status` say
`cached` for every row that is used).

Static design with timing margin (V80 300 MHz): the grey box of the default static design drives
the partition outputs with constants, so static paths behind them are not timed when the static
design is built, and on the V80 at 300 MHz one of them (shell reset -> IODMA register-slice clock
enables) then limits every module (-0.368 / -0.291 ns). `FINN_RWI_STATIC_MARGIN=<ns>`
(`rwislands.dfx1.static_margin`, its own static key; unset = the default) builds a variant that
times and re-routes those paths with extra uncertainty. `margin_rerun.py list | statics | run`
re-runs every point whose worst path is in the static design against it: run directories
`<point>_m0p3`, rows in `results_v80margin.jsonl` / `layers/results_v80margin.jsonl` (field
`static_variant`), a section of their own in the report; the original rows stay as they are.

## Files (`scripts/`)

| file | |
|---|---|
| `pnr_scaling.py` | models, scales, `frontend`, `build_point`, `point_record` |
| `test_pnr_scaling.py` | `test_shell_time_excluded[board]`, `test_pnr_scaling_point[...]` |
| `run_sweep.py` | lane-pinned sweep driver |
| `make_report.py` | LaTeX tables, stacked-bar figures, growth fits |
| `margin_rerun.py` | re-runs against the static design with timing margin |
| `layer_scaling.py` | single-layer points (MVAU, VVAU, Thresholding, SWG; parallelism x data width) |
| `progress.py` | progress table of the sweeps |
| `key_figures.py`, `flow_compare.json` | the report's key figures; times of the other parallel flows |
| `verify/` | gate-level `verify_accel` of a built point (`launch_verify.sh`, `watch_finish.sh`) |
| `conftest.py` | import path |
