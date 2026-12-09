# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Place-and-route scalability benchmark (README.md in this directory).

  test_shell_time_excluded[<board>]   the measurement contains no shell work (run this first)
  test_pnr_scaling_point[...]         one point of the sweep (run_sweep.py runs them on CPU lanes)

    pytest fast_pnr/scripts -m pnr_scaling -k "shell_time_excluded and U55C" -s
    pytest fast_pnr/scripts -m pnr_scaling -k "point and kws and U55C and x0p25 and 100MHz"
"""

import pytest

import hashlib
import json
import os
import pnr_scaling as ps
import shutil

PROOF_MODEL = os.environ.get("PNR_SCALING_PROOF_MODEL", "vgg10-radioml")
PROOF_MHZ = int(os.environ.get("PNR_SCALING_PROOF_MHZ", "100"))
WORKERS = int(os.environ.get("PNR_SCALING_WORKERS", "16"))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _static_files(rec, shells):
    """The pre-built artifacts a model build depends on: {name: path}."""
    sdir = os.path.join(shells, rec["shell_key"])
    ddir = os.path.join(shells, "dfx", rec["static_key"])
    files = {"shell_routed.dcp": os.path.join(sdir, "shell_routed.dcp"),
             "static_routed.dcp": os.path.join(ddir, "static_routed.dcp"),
             "full bitstream": rec["full_bitfile"]}
    return files


def _fingerprint(files):
    return {k: (_sha(f), os.stat(f).st_mtime_ns) for k, f in files.items()}


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.pnr_scaling
@pytest.mark.parametrize("board", ps.BOARDS)
def test_shell_time_excluded(board):
    """Empirical proof that a point's measured time is the model's own implementation and nothing
    of the shell: three builds against one fresh shell library,

      A  model at 0.25x, cold library: the shell and the static DFX design get built here
      B  the same model again: everything of the shell cached
      C  the model at 0.5x (another netlist): the same shell again

    and the checks below (written to <base>/proof/<board>/proof.json, copy in results/proof/proof_<board>.json)."""
    d = os.path.join(ps.base_dir(), "proof", board)
    shells = os.path.join(d, "shells")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    a = ps.build_point(PROOF_MODEL, board, 0.25, PROOF_MHZ, WORKERS, tag="_proofA", shells=shells)
    assert a["status"] in ("ok", "timing_failed"), a
    files = _static_files(a, shells)
    fp_a = _fingerprint(files)
    b = ps.build_point(PROOF_MODEL, board, 0.25, PROOF_MHZ, WORKERS, tag="_proofB", shells=shells)
    c = ps.build_point(PROOF_MODEL, board, 0.5, PROOF_MHZ, WORKERS, tag="_proofC", shells=shells)
    fp_c = _fingerprint(files)
    logs = {k: open(os.path.join(r["dir"], "islands", "work", "rm", "rm.log"), errors="ignore").read()
            for k, r in (("A", a), ("B", b), ("C", c))}
    checks = {}

    # 1. the cold run built the shell and the static design; the warm runs built neither
    checks["A built shell and static"] = a["shell_status"] == "built" and a["static_status"] == "built"
    checks["B, C reused shell and static (0 s)"] = all(
        r["shell_status"] == "cached" and r["static_status"] == "cached" and r["shell_s"] == 0.0 and r["static_s"] == 0.0
        for r in (b, c))
    # 2. one shell for different models: its key depends on the board, clock and IODMA interface only
    checks["same shell for another model"] = c["shell_key"] == a["shell_key"] and c["static_key"] == a["static_key"]
    # 3. the pre-built artifacts are bit-identical and untouched after two more model builds
    checks["shell artifacts unchanged (sha256, mtime)"] = fp_a == fp_c
    # 4. the timed Vivado session never synthesizes or implements shell logic: it opens the
    #    locked static checkpoint, and the static cells it loads are the same for every model while the
    #    reconfigurable module differs
    checks["no shell synthesis in the timed session"] = all(
        "synth_design" not in t and "shell_routed.dcp" not in t for t in logs.values())
    checks["timed session opens the locked static checkpoint"] = all("static_routed.dcp" in t for t in logs.values())
    # (static cells are placed and their routing fixed before the session starts: it reports the
    # number of fixed nets when the router starts)
    checks["same static cells in every build"] = a["static_cells"] == b["static_cells"] == c["static_cells"] > 0
    checks["module cells differ between models"] = b["rm_cells"] == a["rm_cells"] != c["rm_cells"]
    # 5. accounting: the measured steps explain the warm flow's wall-clock time (nothing hidden:
    #    the remainder is Vivado's start-up), and the cold run's extra time is the shell's
    hidden = b["flow_total_s"] - b["total_s"]
    checks["steps cover the warm run (<= 90 s unaccounted)"] = -5.0 <= hidden <= 90.0
    extra = a["flow_total_s"] - b["flow_total_s"]
    shell_cost = a["static_s"] + max(0.0, a["shell_s"] - a["stamps_s"]["synth_wall"])
    checks["cold run's extra time is the shell's (within 15 %)"] = abs(extra - shell_cost) <= 0.15 * shell_cost + 60.0
    # 6. the model's own steps do not depend on whether the shell was built in the same run
    pnr = lambda r: sum(r["steps_s"][k] for k in ("place", "route", "bitstream"))  # noqa: E731
    checks["P&R + bitstream time equal cold vs warm (within 20 %)"] = abs(pnr(a) - pnr(b)) <= 0.2 * pnr(b)
    # 7. the deliverable of a model build is a partial bitstream of the partition
    checks["partial bitstreams written"] = all(os.path.isfile(r["partial"]) for r in (a, b, c))

    out = {"board": board, "model": PROOF_MODEL, "mhz": PROOF_MHZ, "checks": checks,
           "shell_s": a["shell_s"], "static_s": a["static_s"], "cold_flow_s": a["flow_total_s"],
           "warm_flow_s": b["flow_total_s"], "warm_steps_total_s": b["total_s"], "unaccounted_s": round(hidden, 1),
           "cold_extra_s": round(extra, 1), "shell_cost_s": round(shell_cost, 1), "runs": {"A": a, "B": b, "C": c}}
    with open(os.path.join(d, "proof.json"), "w") as f:
        json.dump(out, f, indent=1)
    failed = [k for k, v in checks.items() if not v]
    os.makedirs(os.path.join(ps.results_dir(), "proof"), exist_ok=True)
    shutil.copy(os.path.join(d, "proof.json"), os.path.join(ps.results_dir(), "proof", "proof_%s.json" % board))
    assert not failed, "shell time is not excluded: %s (see %s)" % (failed, os.path.join(d, "proof.json"))


POINTS = [
    pytest.param(m, b, s, mhz, id="%s-%s-x%s-%dMHz" % (m, b, ps.scale_tag(s), mhz))
    for s in ps.SCALES for mhz in ps.CLOCKS_MHZ for b in ps.BOARDS for m in ps.MODELS
]


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.pnr_scaling
@pytest.mark.parametrize("model,board,scale,mhz", POINTS)
def test_pnr_scaling_point(model, board, scale, mhz):
    """One point: the model folded to `scale` x its committed folding's throughput, built as a
    single DFX island in the cached shell; its row goes to <base>/results.jsonl. A point that
    misses timing is still a measurement (status timing_failed)."""
    rec = ps.build_point(model, board, scale, mhz, WORKERS)
    ps.append_result(rec)
    assert rec["status"] in ("ok", "timing_failed"), "%s (see %s)" % (rec["status"], rec["dir"])
    assert rec["shell_status"] == "cached" and rec["static_status"] == "cached", (
        "the shell was built during this run: repeat the point for a clean synthesis time")
    assert all(rec["steps_s"][k] > 0 for k in ("synth", "place", "route", "bitstream")), rec["steps_s"]
