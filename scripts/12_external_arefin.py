#!/usr/bin/env python3
"""External check on the Arefin et al. (2025) dataset (stage 12).

Data: raw gaze files from the OSF project of Arefin, Swan, Cohen Hoffing and Thurman,
"Measuring eye vergence angle in extended reality", PLOS ONE 20(11): e0333043 (2025).
The raw data are not redistributed with this repository.

Per trial (one depth step; 12 depth pairs x 6 repetitions x 3 environments), descriptive
and model-based peak velocity and latency are computed with the unchanged functions of the
main pipeline. Each participant has a single session, so test-retest reliability is
replaced by two trial-level analyses:
  A  repeatability: SD of log peak velocity across the repetitions of the same depth pair
     (cell = participant x environment x depth pair), as a function of step amplitude;
  B  data quality: deviation of a trial from its cell median versus the trial's valid-sample
     fraction.
Main set: the 13 participants analysed by the authors; sensitivity: all 16.

Outputs (in <out>/external): trials.csv, repeat_by_amplitude_<set>.csv, repeat_cells_<set>.csv,
repeat_mixed_<set>.txt, quality_<set>.csv, summary.txt
"""
import argparse, glob, os, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
import statsmodels.formula.api as smf
import _bootstrap  # noqa: F401
from src.external_arefin import process_file

warnings.filterwarnings("ignore")
MIN_REPS = 3
N_BOOT, SEED = 2000, 20261126


def build_trials(raw, out):
    fn = os.path.join(out, "trials.csv")
    if os.path.exists(fn):
        return pd.read_csv(fn)
    files = sorted(glob.glob(os.path.join(raw, "**", "*_gaze_*.csv"), recursive=True))
    parts = []
    for i, f in enumerate(files):
        parts.append(process_file(f))
        print(f"{i + 1}/{len(files)} {os.path.basename(f)}", flush=True)
    tr = pd.concat(parts, ignore_index=True)
    tr.to_csv(fn, index=False)
    return tr


def cell_sd(tr, measure, log=True):
    """Within-cell SD across repetitions, using trials valid for both methods."""
    a, b = f"{measure}_d", f"{measure}_m"
    x = tr.dropna(subset=[a, b]).copy()
    if log:
        x = x[(x[a] > 0) & (x[b] > 0)]
        x[a], x[b] = np.log(x[a]), np.log(x[b])
    g = x.groupby(["subject", "env", "start", "end", "direction"])
    c = g.agg(n=(a, "size"), sd_d=(a, "std"), sd_m=(b, "std"), step_dem=("step_dem", "median"),
              step_meas=("step_meas", lambda s: np.nanmedian(np.abs(s)))).reset_index()
    return c[c.n >= MIN_REPS]


def by_amplitude(c, rng):
    rows = []
    c = c.assign(pair=c[["start", "end"]].min(1).astype(str) + "-" + c[["start", "end"]].max(1).astype(str))
    for pair, g in c.groupby("pair"):
        diff = (g.sd_d - g.sd_m).to_numpy()
        subj = g.subject.to_numpy()
        uniq = np.unique(subj)
        idx = {s: np.where(subj == s)[0] for s in uniq}
        boots = []
        for _ in range(N_BOOT):
            pick = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])
            boots.append(np.median(diff[pick]))
        rows.append(dict(pair=pair, step_dem=g.step_dem.median(), step_meas=g.step_meas.median(), n_cells=len(g),
                         sd_d=g.sd_d.median(), sd_m=g.sd_m.median(), ratio=g.sd_d.median() / g.sd_m.median(),
                         diff=np.median(diff), diff_lo=np.percentile(boots, 2.5), diff_hi=np.percentile(boots, 97.5),
                         wilcoxon_p=wilcoxon(diff).pvalue if len(g) > 10 else np.nan))
    return pd.DataFrame(rows).sort_values("step_dem")


def mixed(c):
    long = pd.concat([c.assign(method="descriptive", sd=c.sd_d), c.assign(method="model", sd=c.sd_m)])
    long = long[long.sd > 0].copy()
    long["log_sd"], long["log_step"] = np.log(long.sd), np.log(long.step_dem)
    return smf.mixedlm("log_sd ~ method * log_step + C(env) + C(direction)", long, groups=long["subject"]).fit()


def quality(tr):
    rows = []
    for meas in ("pv", "lat"):
        for mth in ("d", "m"):
            col = f"{meas}_{mth}"
            x = tr.dropna(subset=[col, "valid_frac"]).copy()
            if meas == "pv":
                x = x[x[col] > 0]; x["val"] = np.log(x[col])
            else:
                x["val"] = x[col]
            x["dev"] = x.val - x.groupby(["subject", "env", "start", "end"]).val.transform("median")
            for env, g in [("all", x)] + list(x.groupby("env")):
                r1, p1 = spearmanr(g.dev, g.valid_frac)
                r2, p2 = spearmanr(g.dev.abs(), g.valid_frac)
                rows.append(dict(measure=meas, method="descriptive" if mth == "d" else "model", env=env, n=len(g),
                                 rho_signed=r1, p_signed=p1, rho_abs=r2, p_abs=p2))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with <s>_gaze_<env>.csv files")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = os.path.join(a.out, "external"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tr = build_trials(a.raw, out)
    lines = []
    for label, sub in (("main (13 participants)", tr[~tr.excluded_by_authors]), ("all 16 participants", tr)):
        tag = "main" if label.startswith("main") else "all16"
        ok = sub.dropna(subset=["pv_d", "pv_m"])
        lines += [f"=== {label} ===", f"trials: {len(sub)}, valid for both methods: {len(ok)} "
                  f"({len(ok) / len(sub):.1%}); participants: {sub.subject.nunique()}",
                  f"model fit R2 median: {sub.r2_m.median():.3f}",
                  f"|measured step| / demanded step, median: {(sub.step_meas.abs() / sub.step_dem).median():.3f}"]
        c = cell_sd(sub, "pv")
        amp = by_amplitude(c, rng)
        lines += ["", "Within-cell SD of log peak velocity by depth pair:", amp.round(3).to_string(index=False)]
        for env, g in c.groupby("env"):
            lines.append(f"  env {env}: median SD descriptive {g.sd_d.median():.3f}, model {g.sd_m.median():.3f}, cells {len(g)}")
        cl = cell_sd(sub, "lat", log=False)
        lines.append(f"Latency within-cell SD (ms): descriptive {cl.sd_d.median():.1f}, model {cl.sd_m.median():.1f}, "
                     f"Wilcoxon p = {wilcoxon(cl.sd_d - cl.sd_m).pvalue:.2g}, cells {len(cl)}")
        try:
            m = mixed(c)
            lines += ["", "Mixed model, log within-cell SD of log PV:", str(m.summary().tables[1])]
            with open(os.path.join(out, f"repeat_mixed_{tag}.txt"), "w") as fh:
                fh.write(str(m.summary()))
        except Exception as e:
            lines.append(f"mixed model failed: {e}")
        q = quality(sub)
        lines += ["", "Deviation from cell median vs valid-sample fraction (Spearman):", q.round(4).to_string(index=False), ""]
        amp.to_csv(os.path.join(out, f"repeat_by_amplitude_{tag}.csv"), index=False)
        c.to_csv(os.path.join(out, f"repeat_cells_{tag}.csv"), index=False)
        q.to_csv(os.path.join(out, f"quality_{tag}.csv"), index=False)
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
