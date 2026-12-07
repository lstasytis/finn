# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Frontend of the folding benchmark: a model of tests/benchmark -> folded, FIFO-sized dataflow
model, with one of three folding methods. Runs with the FINN of the folding optimizer branch
(feature/dev/set-folding-optimizer; folding_bench.frontend sets FINN_ROOT / PYTHONPATH to that
checkout), using the benchmark's own configure_build.

    manual    the committed folding JSON of the benchmark's configure_build(--config-board)
    target    the folding optimizer (folding_style="optimizer", otherwise default flags) with
              target_fps = the manual folding's estimated throughput (--target-fps)
    maximize  the folding optimizer without a target: maximize the throughput within the
              board's resource budget

    python fold_frontend.py --bench kws --board U55C --config-board AUP-ZU3_8GB \
        --method target --target-fps 1234 --out <dir>

The build stops after phase_optimize_hardware (FIFOs sized). Result:
<out>/frontend/intermediate_models/<last>.onnx copied to <out>/dataflow.onnx, <out>/frontend.json.
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg

BENCH = os.path.join(os.environ["FINN_ROOT"], "tests", "benchmark")


def load_test(bench):
    """(test module, model file, variant) of a benchmark ("bnn-pynq:<model>" for the BNN family)."""
    sub, _, which = bench.partition(":")
    d = os.path.join(BENCH, sub)
    sys.path.insert(0, d)
    sys.path.insert(0, BENCH)
    test = [f for f in os.listdir(d) if f.startswith("test_build_") and f.endswith(".py")][0]
    spec = importlib.util.spec_from_file_location(test[:-3].replace("-", "_"), os.path.join(d, test))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, (mod.get_model_file(which) if which else mod.model_file), which


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--board", required=True, help="the board the design is built for (the optimizer's budget)")
    ap.add_argument("--config-board", required=True, help="board of the benchmark's configure_build (specialize config)")
    ap.add_argument("--method", choices=("manual", "target", "maximize"), required=True)
    ap.add_argument("--target-fps", type=int, default=None)
    ap.add_argument("--clk", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=1, help="folding_seed (None in FINN = a random seed per build)")
    ap.add_argument("--fifo", default="characterize")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    args.folding_config = None
    mod, model, which = load_test(args.bench)
    front = os.path.join(args.out, "frontend")
    os.makedirs(front, exist_ok=True)
    over = dict(
        synth_clk_period_ns=args.clk,
        stop_step="phase_optimize_hardware",
        # (a non-estimate output, so that the FIFOs are sized; the build stops before it)
        generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS, build_cfg.DataflowOutputType.BITFILE],
        verify_steps=None,
        verify_input_npy=None,
        verify_expected_output_npy=None,
        enable_build_pdb_debug=False,
        save_intermediate_models=True,
        auto_fifo_depths=True,
        auto_fifo_strategy=args.fifo,
    )
    cfg = mod.configure_build(args.config_board, which, front, **over) if which else mod.configure_build(
        args.config_board, front, **over)
    # set here, not passed on: make_benchmark_cfg drops None values
    cfg.board = args.board
    # the benchmark tests leave part / shell flow to the board; the frontend never links, so the
    # platform checks of the board's own shell flow do not apply
    if hasattr(cfg, "mute_config_assertions"):
        cfg.mute_config_assertions = True
    if args.method == "manual":
        # the committed folding of configure_build(config_board)
        assert cfg.folding_config_file and os.path.isfile(cfg.folding_config_file)
        args.folding_config = cfg.folding_config_file
        cfg.target_fps = None
    else:
        cfg.folding_config_file = None
        cfg.folding_style = "optimizer"
        cfg.folding_seed = args.seed
        cfg.target_fps = args.target_fps if args.method == "target" else None
        assert (cfg.target_fps is not None) == (args.method == "target")
    t0 = time.time()
    rc = build.build_dataflow_cfg(model, cfg)
    assert rc == 0, "frontend build failed, see %s/build_dataflow.log" % front
    im = os.path.join(front, "intermediate_models")
    last = max((os.path.join(im, f) for f in os.listdir(im) if f.endswith(".onnx")), key=os.path.getmtime)
    shutil.copy(last, os.path.join(args.out, "dataflow.onnx"))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.environ["FINN_ROOT"]).decode().strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=os.environ["FINN_ROOT"]).decode().strip()
    except (OSError, subprocess.SubprocessError):
        commit = branch = None
    res = {"bench": args.bench, "board": args.board, "config_board": args.config_board, "method": args.method,
           "folding_config": args.folding_config, "target_fps": args.target_fps, "clk_ns": args.clk,
           "seed": None if args.method == "manual" else args.seed, "fifo": args.fifo, "last_model": os.path.basename(last),
           "finn_commit": commit, "finn_branch": branch, "total_s": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(args.out, "frontend.json"), "w"), indent=2)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
