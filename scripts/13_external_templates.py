#!/usr/bin/env python3
"""Template-based split-half check on the Arefin et al. (2025) dataset (stage 13).

Mirrors the main method: measures are taken from median templates, not single trials.
For every cell (participant x environment x depth transition, six repetitions), the
repetitions are split by occurrence order into odd (1, 3, 5) and even (2, 4, 6) halves.
A median template is built from each half (at least two usable trials per half) and
descriptive and model-based peak velocity and latency are computed with the unchanged
functions. Agreement between halves is the outcome:
  * |log(PV_odd / PV_even)| per cell, compared between methods by depth pair;
  * ICC(2,1) between halves across cells, per depth pair (raw and log PV).
The full six-trial template is used to report fit quality (R2, parameters at bounds).

Decision rule fixed before the results were seen: the external arm supports the main
finding only if the model-based measure agrees better between halves than the
descriptive one; otherwise the result is reported as a limitation.

Outputs (in <out>/external): template_cells.csv, template_by_pair_<set>.csv,
template_mixed_<set>.txt, template_summary.txt
"""
import argparse, glob, os, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import statsmodels.formula.api as smf
import _bootstrap  # noqa: F401
from src.external_arefin import file_segments, template_measures, EXCLUDED_BY_AUTHORS
from src.reliability import icc21

warnings.filterwarnings("ignore")
MIN_PER_HALF = 2
N_BOOT, SEED = 2000, 20261126
TAU_BOUNDS, LAT_BOUNDS = (20.5, 1990.0), (1.0, 999.0)


def build_cells(raw, out):
    fn = os.path.join(out, "template_cells.csv")
    if os.path.exists(fn):
        return pd.read_csv(fn)
    rows = []
    files = sorted(glob.glob(os.path.join(raw, "**", "*_gaze_*.csv"), recursive=True))
    for i, f in enumerate(files):
        segs = pd.DataFrame(file_segments(f))
        for (subj, env, s, e), g in segs.groupby(["subject", "env", "start", "end"]):
            dn, step = g.direction.iloc[0], g.step_dem.iloc[0]
            odd = [r for r, k in zip(g.resp, g.rep) if k % 2 == 1 and r is not None]
            even = [r for r, k in zip(g.resp, g.rep) if k % 2 == 0 and r is not None]
            row = dict(subject=subj, env=env, start=s, end=e, direction=dn, step_dem=step,
                       n_odd=len(odd), n_even=len(even))
            if len(odd) >= MIN_PER_HALF and len(even) >= MIN_PER_HALF:
                for lab, segl in (("odd", odd), ("even", even), ("all", odd + even)):
                    row.update({f"{k}_{lab}": v for k, v in template_measures(segl, dn, step).items()})
            rows.append(row)
        print(f"{i + 1}/{len(files)} {os.path.basename(f)}", flush=True)
    c = pd.DataFrame(rows)
    c["excluded_by_authors"] = c.subject.isin(EXCLUDED_BY_AUTHORS)
    c.to_csv(fn, index=False)
    return c


def analyse(c, rng):
    c = c.copy()
    c["pair"] = np.minimum(c.start, c.end).astype(str) + "-" + np.maximum(c.start, c.end).astype(str)
    ok = c.dropna(subset=["pv_d_odd", "pv_d_even", "pv_m_odd", "pv_m_even"])
    ok = ok[(ok[["pv_d_odd", "pv_d_even", "pv_m_odd", "pv_m_even"]] > 0).all(1)].copy()
    ok["dis_d"] = np.abs(np.log(ok.pv_d_odd / ok.pv_d_even))
    ok["dis_m"] = np.abs(np.log(ok.pv_m_odd / ok.pv_m_even))
    rows = []
    for pair, g in ok.groupby("pair"):
        diff = (g.dis_d - g.dis_m).to_numpy()
        subj = g.subject.to_numpy(); uniq = np.unique(subj)
        idx = {s: np.where(subj == s)[0] for s in uniq}
        boots = [np.median(diff[np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])]) for _ in range(N_BOOT)]
        allfit = g.dropna(subset=["tau_m_all"])
        at_bound = ((allfit.tau_m_all <= TAU_BOUNDS[0]) | (allfit.tau_m_all >= TAU_BOUNDS[1])
                    | (allfit.lat_m_all <= LAT_BOUNDS[0]) | (allfit.lat_m_all >= LAT_BOUNDS[1])).mean()
        rows.append(dict(
            pair=pair, step_dem=g.step_dem.median(), n_cells=len(g),
            dis_d=g.dis_d.median(), dis_m=g.dis_m.median(), diff=np.median(diff),
            diff_lo=np.percentile(boots, 2.5), diff_hi=np.percentile(boots, 97.5),
            wilcoxon_p=wilcoxon(diff).pvalue if len(g) > 10 else np.nan,
            icc_d=icc21(g[["pv_d_odd", "pv_d_even"]].to_numpy(float)),
            icc_m=icc21(g[["pv_m_odd", "pv_m_even"]].to_numpy(float)),
            icc_d_log=icc21(np.log(g[["pv_d_odd", "pv_d_even"]].to_numpy(float))),
            icc_m_log=icc21(np.log(g[["pv_m_odd", "pv_m_even"]].to_numpy(float))),
            pv_d_all=g.pv_d_all.median(), pv_m_all=g.pv_m_all.median(),
            r2_all=g.r2_m_all.median(), fit_at_bound=at_bound))
    by_pair = pd.DataFrame(rows).sort_values("step_dem")
    long = pd.concat([ok.assign(method="descriptive", dis=ok.dis_d), ok.assign(method="model", dis=ok.dis_m)])
    long["log_dis"] = np.log(long.dis + 1e-3)
    long["log_step"] = np.log(long.step_dem)
    mm = smf.mixedlm("log_dis ~ method * log_step + C(env) + C(direction)", long, groups=long["subject"]).fit()
    lat = ok.dropna(subset=["lat_d_odd", "lat_d_even", "lat_m_odd", "lat_m_even"])
    lat_line = (f"Latency |odd - even| (ms), median: descriptive {np.median(np.abs(lat.lat_d_odd - lat.lat_d_even)):.1f}, "
                f"model {np.median(np.abs(lat.lat_m_odd - lat.lat_m_even)):.1f}, cells {len(lat)}, Wilcoxon p = "
                f"{wilcoxon(np.abs(lat.lat_d_odd - lat.lat_d_even) - np.abs(lat.lat_m_odd - lat.lat_m_even)).pvalue:.2g}")
    env_lines = [f"  env {e}: median |log ratio| descriptive {g.dis_d.median():.3f}, model {g.dis_m.median():.3f}, cells {len(g)}"
                 for e, g in ok.groupby("env")]
    return ok, by_pair, mm, lat_line, env_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = os.path.join(a.out, "external"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    c = build_cells(a.raw, out)
    lines = []
    for label, sub in (("main (13 participants)", c[~c.excluded_by_authors]), ("all 16 participants", c)):
        tag = "main" if label.startswith("main") else "all16"
        ok, by_pair, mm, lat_line, env_lines = analyse(sub, rng)
        lines += [f"=== {label} ===",
                  f"cells: {len(sub)}, with >= {MIN_PER_HALF} usable trials in both halves: {len(ok)}; "
                  f"participants: {sub.subject.nunique()}",
                  f"full-template fit R2 median: {ok.r2_m_all.median():.3f}",
                  "", "Split-half agreement of peak velocity by depth pair (dis = |log(odd/even)|):",
                  by_pair.round(3).to_string(index=False), *env_lines, lat_line,
                  "", "Mixed model, log |log ratio|:", str(mm.summary().tables[1]), ""]
        by_pair.to_csv(os.path.join(out, f"template_by_pair_{tag}.csv"), index=False)
        with open(os.path.join(out, f"template_mixed_{tag}.txt"), "w") as fh:
            fh.write(str(mm.summary()))
    txt = "\n".join(lines)
    with open(os.path.join(out, "template_summary.txt"), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
