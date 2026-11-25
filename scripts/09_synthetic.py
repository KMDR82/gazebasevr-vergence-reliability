#!/usr/bin/env python3
"""Synthetic validation of descriptive vs model-based measures (stage 09).

Full factorial design: generator (G1 first-order, G2 second-order, G3 two-component)
x step amplitude (2, 5, 10, 15 deg) x noise scale (1, 2) x true reliability rho
(0.6, 0.8) x blink-threshold mode (fixed 60 deg/s, scaled max(60, 30*step)) x
replicate. The scaled mode is skipped at 2 deg, where it equals the fixed mode.
Each condition uses the 316 real within-round session pairs (632 recordings).
Common random numbers: within a replicate, every condition uses the same observers.

Inputs : <out>/noise_bank/noise_bank.npz, noise_bank_meta.csv (stage 08)
Outputs: <out>/synthetic/runs/*.csv (one per condition, resumable),
         <out>/synthetic/sim_summary_by_run.csv, <out>/synthetic/sim_table_main.csv
"""
import argparse, glob, itertools, os, warnings
from multiprocessing import Pool
import pandas as pd
import _bootstrap  # noqa: F401
from src.synthetic import load_bank, run_condition, summarise

warnings.filterwarnings("ignore")
GENS, STEPS, NOISE, RHOS, VMAX = ["G1", "G2", "G3"], [2.0, 5.0, 10.0, 15.0], [1.0, 2.0], [0.6, 0.8], ["fixed", "scaled"]
_BANK = _PAIRS = _RUNDIR = None


def _init(npz, meta, rundir):
    global _BANK, _PAIRS, _RUNDIR
    _BANK, _PAIRS = load_bank(npz, meta)
    _RUNDIR = rundir


def _job(c):
    gen, st, nz, rho, vm, rep = c
    fn = os.path.join(_RUNDIR, f"{gen}_s{int(st)}_n{nz:g}_r{rho:g}_{vm}_rep{rep}.csv")
    if os.path.exists(fn) or (vm == "scaled" and st <= 2.0):
        return fn
    seed = 1000 * rep + int(round(rho * 10))          # common random numbers across conditions
    df = run_condition(_BANK, _PAIRS, gen, st, nz, rho, vm, seed)
    df["rep"] = rep
    df.to_csv(fn, index=False)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    bank = os.path.join(a.out, "noise_bank")
    sdir = os.path.join(a.out, "synthetic"); rundir = os.path.join(sdir, "runs")
    os.makedirs(rundir, exist_ok=True)
    conds = list(itertools.product(GENS, STEPS, NOISE, RHOS, VMAX, range(a.reps)))
    args = (os.path.join(bank, "noise_bank.npz"), os.path.join(bank, "noise_bank_meta.csv"), rundir)
    with Pool(a.workers, initializer=_init, initargs=args) as p:
        for i, _ in enumerate(p.imap_unordered(_job, conds)):
            if (i + 1) % 24 == 0:
                print(f"{i + 1}/{len(conds)} conditions", flush=True)

    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(rundir, "*.csv"))], ignore_index=True)
    s = summarise(df)
    s.to_csv(os.path.join(sdir, "sim_summary_by_run.csv"), index=False)
    main_cond = s[(s.noise_scale == 1) & ((s.step_deg <= 2) | (s.vmax_mode == "scaled"))]
    cols = ["icc_true", "icc_d", "icc_m", "att_d", "att_m", "rho_true_d", "rho_true_m",
            "rho_err_q_d", "rho_err_q_m", "medratio_d", "medratio_m"]
    t = main_cond.groupby(["measure", "gen", "step_deg"])[cols].mean().round(3)
    t.to_csv(os.path.join(sdir, "sim_table_main.csv"))
    pd.set_option("display.width", 220)
    print(t.loc["pv"].round(2).to_string())


if __name__ == "__main__":
    main()
