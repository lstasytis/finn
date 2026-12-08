<!--
Copyright Advanced Micro Devices, Inc.
SPDX-License-Identifier: BSD-3-Clause
-->

# Folding benchmark: three foldings, built whole, node by node and incrementally

Task (2026-12-07): for every model of `tests/benchmark`, on the folding optimizer branch
(`feature/dev/set-folding-optimizer`), three folding methods

| method | |
|---|---|
| `manual` | the committed (maximal) folding JSON of the model's `folding_config` folder |
| `target` | folding optimizer, default flags, `target_fps` = estimated throughput of `manual` |
| `maximize` | folding optimizer, default flags, no target (maximize throughput within the board's budget) |

and for each of them, down to a bitstream: the whole model, every node alone, and the prefixes
(first 2 nodes, first 3, ..., all but the last; first node and whole model are already there).
Per build: resources (whole model: % of the device; pieces: % of the whole model), Vivado time
split into synthesis / place / route / bitstream, and the relative time divided by the relative
resources.

## How

```
fold_frontend.py        runs with the FINN of the folding branch (checkout build/wt/pr-folding, only
                        read): benchmark's configure_build + the method -> folded, FIFO-sized
                        dataflow model. Untimed, cached in $PNR_SCALING_DIR/folding/front/.
folding_bench.py        frontend(), nodes(), pieces(), piece_model() (cuts a piece out of the folded
                        model), build_piece() (pnr_scaling.build_model: one DFX island in the cached
                        static design, the timed flow of the place-and-route benchmark), valid(), best()
run_folding_bench.py    driver: frontends, then all pieces on disjoint CPU lanes, clock ladder
make_folding_report.py  results/folding/report/folding_<model>_<board>.tex (+ .json), self-contained
                        (pgfplots), regenerated after every build
```

Decisions that shape the numbers:

* **Board**: U55C for everything (the optimizer's budget is the U55C's; the manual foldings were
  written for smaller boards, which is why `maximize` can go far beyond them).
* **Node** = a node of the folded graph that is not a stream FIFO (width converters count). FIFOs
  keep the depths of the whole model and go with the node they feed, the output FIFO with the last
  node; the nodes' groups together are exactly the model.
* **Build flow**: the single-DFX-island flow of `fast_pnr` (README.md one level up): shell and
  static design are cached and not timed; timed are the module's synthesis, place, route and
  partial bitstream. Every build has its own input / output DMA and their width converters, so
  small pieces carry a fixed part (the report estimates it).
* **Pieces are cut with a transformation**: `subgraph.ExtractSubgraph(keep)` (a QONNX
  `Transformation`) removes every node but `keep`, makes the cut tensors graph inputs / outputs
  (any number of them) and clears the stale IP attributes, so the piece is a valid dataflow model.
* **Partition sized to the piece** (`FOLDING_RP_FIT=0.5`, the default; rows in
  `results_fit.jsonl`, builds in `runs_fit/`): the first run (`results.jsonl`, `FOLDING_RP_FIT=0`)
  put every piece into a partition spanning the whole U55C region, and place (>= 320 s) and the
  partial bitstream (~210 s) then cost the same for a Thresholding as for the model. Now
  `finn.util.rwislands.dfx1` (`FINN_RWI_RP_FIT`) picks the smallest rectangle of a ladder next to
  the shell that holds the piece's synthesized resources at 50 % LUT / FF and its partition pins
  one per slice, builds a static design for it (untimed, cached, ~11 min) and implements the piece
  in that partition's abstract shell. Whole kws: 966 s -> 482 s; smallest node: 701 s -> 229 s
  (of which ~105 s is Vivado's placer, whatever the size). A module that does not route gets the
  next attempt at 0.7x the fill (`rp_fit` in the row); failed static / module builds are retried
  3 times.
* **Clock validity**: a row only counts if `status == ok` and WNS >= 0 (and the run did not build
  a shell / static design). Builds start at 100 MHz and step down `CLOCKS_MHZ` (100, 80, 66, 50,
  40) while timing fails; the report takes the valid row at the highest clock.
* **FIFO sizing** in the frontend: `characterize`, the strategy the branch's folding tests use;
  if it fails (kws `maximize`: its period check trips on the pipelined Thresholding bottleneck,
  issue 026) the branch default `largefifo_rtlsim`. The report names the one used.
* **Seed**: `folding_seed=1` (FINN's default is a random seed per build).

## Running

```bash
source fast_pnr/env.sh && cd fast_pnr/scripts/folding
LANES="0-7,64-71 8-15,72-79 16-23,80-87 24-31,88-95 32-39,96-103 40-47,104-111 48-55,112-119 56-63,120-127"
setsid nohup python3 run_folding_bench.py --models kws --board U55C --lanes "$LANES" \
    > $PNR_SCALING_DIR/folding/logs/kws_driver.out 2>&1 &
tail ../../results/folding/bench.log           # progress
python3 make_folding_report.py --models kws    # the report (also regenerated by the driver)
```

The machine has 8 lanes (64 cores + SMT siblings: lane k = CPUs 8k..8k+7, 64+8k..64+8k+7); never
pass more. Resumable; `touch $PNR_SCALING_DIR/folding.stop` stops after the running builds.

Results: `fast_pnr/results/folding/results_fit.jsonl` (one row per build and clock, last one
counts; `results.jsonl`: the first run with the whole-region partition), `results_conn.jsonl`,
`splits/`, `bench.log`, `report/`. Bulky: `$PNR_SCALING_DIR/folding/{front,pieces,runs_fit,runs,runs_conn,logs}`.

## Split experiment (1-3 cuts)

`folding_bench.split_plan()` cuts the node chain of a folding into 2, 3 and 4 contiguous segments
with the smallest largest segment in LUTs (LUTs per node = differences of the incremental builds;
plan kept in `results/folding/splits/`). Two versions:

* **independent segments** (`run_folding_bench.py --split`, pieces `segAA_BB`): each segment is
  its own build with its own DMAs in its own fitted partition. Parallel wall time = the slowest
  segment. The segments are not joined into one design.
* **connected** (`run_split_connected.py`, rows in `results_conn.jsonl`): one static design with
  one partition per segment (the overlay flow of `rwislands`, `FINN_RWI_OVERLAY_TILES` /
  `FINN_RWI_OVERLAY_PLAN` give it the rectangles and the node-to-partition plan), the streams
  between segments go through pipeline registers of the static design, the partitions are placed
  and routed in parallel in their abstract shells.

`$PNR_SCALING_DIR/folding/logs/chain3.sh` is the script that ran models one after the other
(base pieces, splits, connected splits).

## Paper and compiling

`make_folding_paper.py` writes the same data as the evaluation section of a two-column paper
(`results/folding/paper/foldpnr.tex`, IEEEtran; figures first, all tables in the appendix; also
regenerated by `make_folding_report.py`). LaTeX in the container: tectonic under
`build/tools/tectonic` (installed by `docker/finn_entrypoint.sh`, not tracked):
`build/tools/tectonic/tectonic fast_pnr/results/folding/paper/foldpnr.tex --outdir <dir>`.
