#!/usr/bin/env python3
"""Steady-state vergence offset at the near and far targets (stage 07).

For every recording, the cleaned measured vergence and the geometric demanded
vergence are compared on the steady part of each fixation plateau (from
PLATEAU_START_S after a depth step to the next step). The output separates

  * the mean offset   (measured - demanded, averaged over both depths), which
    is shared by both targets and cancels in every baseline-referenced measure;
  * the depth-dependent offset (near offset - far offset), which equals the
    measured step minus the demanded step and therefore enters the gain.

The offset combines eye-tracker calibration error in absolute vergence with
true vergence error, including any effect of the vergence-accommodation
conflict. The two cannot be separated with these data.

Outputs (in --out):
  vac_offset_table.csv     one row per recording
  vac_offset_summary.csv   distribution, test against zero, ICC(2,1) on the QC subset
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
import _bootstrap  # noqa: F401
from src.config import FS
from src.io_gazebasevr import remap_paths
from src.signal_processing import measured_vergence, demanded_vergence, clean
from src.segmentation import transitions
from src.biomarkers import apply_qc
from src.reliability import short_term_icc, long_term_icc

PLATEAU_START_S = 1.0     # skip the transient; steps are 2-3 s apart
MIN_PLATEAU_FINITE = 0.60  # keep a plateau only if >60% of its steady samples are finite
MIN_PLATEAUS = 4           # per depth, per recording


def plateau_offsets(path: str) -> dict:
    d = pd.read_csv(path)
    vf, _ = clean(measured_vergence(d))
    vd = demanded_vergence(d)
    zT = d["zT"].to_numpy(float)
    eye_l = d[["clx", "cly", "clz"]].to_numpy(float)
    eye_r = d[["crx", "cry", "crz"]].to_numpy(float)
    ipd_mm = 1000 * float(np.nanmedian(np.linalg.norm(eye_l - eye_r, axis=1)))

    tr = transitions(zT)
    out = dict(ipd_mm=ipd_mm)
    if len(tr) < 4:
        return out
    z_mid = 0.5 * (np.nanmin(zT) + np.nanmax(zT))
    rows = []
    for k in range(len(tr) - 1):
        i0 = tr[k] + int(PLATEAU_START_S * FS)
        i1 = tr[k + 1]
        if i1 - i0 < int(0.3 * FS):
            continue
        m, dm = vf[i0:i1], vd[i0:i1]
        if np.isfinite(m).mean() < MIN_PLATEAU_FINITE:
            continue
        rows.append(dict(depth="near" if np.nanmedian(zT[i0:i1]) < z_mid else "far",
                         measured=np.nanmedian(m), demanded=np.nanmedian(dm)))
    p = pd.DataFrame(rows)
    if p.empty:
        return out
    for depth in ("near", "far"):
        s = p[p.depth == depth]
        out[f"n_{depth}"] = len(s)
        if len(s) >= MIN_PLATEAUS:
            out[f"meas_{depth}_deg"] = float(s.measured.median())
            out[f"dem_{depth}_deg"] = float(s.demanded.median())
            out[f"offset_{depth}_deg"] = float((s.measured - s.demanded).median())
    if all(f"offset_{d_}_deg" in out for d_ in ("near", "far")):
        out["offset_mean_deg"] = 0.5 * (out["offset_near_deg"] + out["offset_far_deg"])
        out["offset_depthdep_deg"] = out["offset_near_deg"] - out["offset_far_deg"]
        out["step_meas_deg"] = out["meas_near_deg"] - out["meas_far_deg"]
        out["step_dem_deg"] = out["dem_near_deg"] - out["dem_far_deg"]
        out["step_ratio"] = out["step_meas_deg"] / out["step_dem_deg"]
    return out


def describe(x: pd.Series) -> dict:
    x = x.dropna()
    stat = wilcoxon(x) if len(x) > 10 else None
    return dict(n=len(x), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75),
                mean=x.mean(), sd=x.std(), frac_negative=(x < 0).mean(),
                wilcoxon_p=(stat.pvalue if stat else np.nan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    man = remap_paths(pd.read_csv(os.path.join(a.out, "vrg_manifest.csv")), a.raw)
    rows = []
    for i, r in man.iterrows():
        try:
            rec = plateau_offsets(r["path"])
        except Exception as e:
            rec = {"error": str(e)[:60]}
        rec.update(dict(subject=r["subject"], round=r["round"], session=r["session"], file=r["file"]))
        rows.append(rec)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(man)}")
    vt = pd.DataFrame(rows)
    vt.to_csv(os.path.join(a.out, "vac_offset_table.csv"), index=False)

    # QC subset identical to the main analysis
    bt = pd.read_csv(os.path.join(a.out, "biomarker_table.csv"))
    q = apply_qc(bt)[["file", "valid_frac", "conv_gain", "div_gain"]].merge(vt, on="file")
    print(f"QC recordings with offsets: {q['offset_mean_deg'].notna().sum()} / {len(q)}")

    feats = ["ipd_mm", "offset_near_deg", "offset_far_deg", "offset_mean_deg",
             "offset_depthdep_deg", "step_meas_deg", "step_dem_deg", "step_ratio"]
    summ = []
    for f in feats:
        row = dict(feature=f, **describe(q[f]))
        s = short_term_icc(q, f); l = long_term_icc(q, f)
        row.update(ICC_short=s["icc"], ICC_short_lo=s["ci"][0], ICC_short_hi=s["ci"][1],
                   n_pairs=s["n"], ICC_long=l["icc"], n_long=l["n"])
        summ.append(row)
    summ = pd.DataFrame(summ)

    # Sanity and confound checks
    checks = []
    for x, y in [("step_ratio", "conv_gain"), ("step_ratio", "div_gain"),
                 ("offset_mean_deg", "valid_frac"), ("offset_depthdep_deg", "valid_frac"),
                 ("offset_mean_deg", "ipd_mm")]:
        g = q[[x, y]].dropna()
        rho, p = spearmanr(g[x], g[y])
        checks.append(dict(feature=f"spearman {x} ~ {y}", n=len(g), median=rho, wilcoxon_p=p))
    summ = pd.concat([summ, pd.DataFrame(checks)], ignore_index=True)
    summ.to_csv(os.path.join(a.out, "vac_offset_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
