#!/usr/bin/env python3
"""Sensitivity of the reliability results (stage 10).

1. Non-independence: 316 within-round pairs come from 274 observers. ICCs are
   recomputed (a) with observer-level (cluster) bootstrap CIs and (b) keeping one
   randomly chosen pair per observer, repeated N_DRAWS times.
2. Round imbalance: ICC for round 1 only and for rounds 2-3 only.
3. Stricter quality control: valid-sample fraction, measured-demanded correlation
   and minimum number of responses per direction raised above the main thresholds.
   (Looser thresholds would need refitting the model on recordings outside the
   current QC set and are not covered here.)

Inputs: biomarker_table.csv, model_biomarker_table.csv in --tables.
Outputs (in --out): sens_independence.csv, sens_rounds.csv, sens_qc.csv
"""
import argparse, itertools, os
import numpy as np, pandas as pd
import _bootstrap  # noqa: F401
from src.biomarkers import apply_qc
from src.reliability import icc21

PAIRS = [("PV conv", "conv_peakvel", "conv_pv_m"), ("PV div", "div_peakvel", "div_pv_m"),
         ("Latency div", "div_latency_ms", "div_lat_m"), ("Settle/tau div", "div_settle_ms", "div_tau_m")]
N_BOOT, N_DRAWS, SEED = 2000, 1000, 20261125


def paired(q, mb, fd, fm):
    """Aligned (n x 2) arrays for descriptive and model features plus the pair index."""
    a = q.pivot_table(index=["subject", "round"], columns="session", values=fd).dropna()
    b = mb.pivot_table(index=["subject", "round"], columns="session", values=fm).dropna()
    idx = a.index.intersection(b.index)
    return a.loc[idx].values.astype(float), b.loc[idx].values.astype(float), idx


def cluster_boot(Xd, Xm, idx, rng):
    subj = np.array(idx.get_level_values(0))
    groups = {s: np.where(subj == s)[0] for s in np.unique(subj)}
    keys = np.array(list(groups))
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([groups[s] for s in rng.choice(keys, len(keys))])
        d, m = icc21(Xd[pick]), icc21(Xm[pick])
        vals.append((d, m, m - d))
    return np.nanpercentile(np.array(vals), [2.5, 97.5], axis=0)


def one_pair_per_subject(Xd, Xm, idx, rng):
    subj = np.array(idx.get_level_values(0))
    groups = [np.where(subj == s)[0] for s in np.unique(subj)]
    vals = []
    for _ in range(N_DRAWS):
        pick = np.array([rng.choice(g) for g in groups])
        vals.append((icc21(Xd[pick]), icc21(Xm[pick])))
    v = np.array(vals)
    return v.mean(0), np.percentile(v, [2.5, 97.5], axis=0), len(groups)


def qc_custom(bt, vf, cr, nmin):
    return bt[(bt.valid_frac >= vf) & (bt["corr"] >= cr) & (bt.n_conv >= nmin) & (bt.n_div >= nmin)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="data/csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    bt = pd.read_csv(os.path.join(a.tables, "biomarker_table.csv"))
    mb = pd.read_csv(os.path.join(a.tables, "model_biomarker_table.csv"))
    q = apply_qc(bt)

    # 1. independence
    rows = []
    for name, fd, fm in PAIRS:
        Xd, Xm, idx = paired(q, mb, fd, fm)
        ci = cluster_boot(Xd, Xm, idx, rng)
        mean1, ci1, nsub = one_pair_per_subject(Xd, Xm, idx, rng)
        rows.append(dict(metric=name, n_pairs=len(idx), n_subjects=nsub,
                         icc_desc=icc21(Xd), icc_model=icc21(Xm), delta=icc21(Xm) - icc21(Xd),
                         desc_lo=ci[0, 0], desc_hi=ci[1, 0], model_lo=ci[0, 1], model_hi=ci[1, 1],
                         delta_lo=ci[0, 2], delta_hi=ci[1, 2],
                         onepair_desc=mean1[0], onepair_desc_lo=ci1[0, 0], onepair_desc_hi=ci1[1, 0],
                         onepair_model=mean1[1], onepair_model_lo=ci1[0, 1], onepair_model_hi=ci1[1, 1]))
    ind = pd.DataFrame(rows); ind.to_csv(os.path.join(a.out, "sens_independence.csv"), index=False)

    # 2. rounds
    rows = []
    for name, fd, fm in PAIRS:
        Xd, Xm, idx = paired(q, mb, fd, fm)
        rnd = np.array(idx.get_level_values(1))
        for lab, mask in (("all", rnd > 0), ("round 1", rnd == 1), ("rounds 2-3", rnd >= 2)):
            rows.append(dict(metric=name, subset=lab, n_pairs=int(mask.sum()),
                             icc_desc=icc21(Xd[mask]), icc_model=icc21(Xm[mask])))
    rnd_df = pd.DataFrame(rows); rnd_df.to_csv(os.path.join(a.out, "sens_rounds.csv"), index=False)

    # 3. stricter QC
    rows = []
    for vf, cr, nmin in itertools.product([0.80, 0.85, 0.90, 0.95], [0.50, 0.60, 0.70], [6, 8, 10]):
        qq = qc_custom(bt, vf, cr, nmin)
        for name, fd, fm in PAIRS:
            Xd, Xm, idx = paired(qq, mb, fd, fm)
            if len(idx) < 20:
                continue
            rows.append(dict(valid_frac=vf, corr=cr, n_min=nmin, metric=name, n_pairs=len(idx),
                             icc_desc=icc21(Xd), icc_model=icc21(Xm), delta=icc21(Xm) - icc21(Xd)))
    qc_df = pd.DataFrame(rows); qc_df.to_csv(os.path.join(a.out, "sens_qc.csv"), index=False)

    pd.set_option("display.width", 220)
    print(ind.round(2).to_string(index=False)); print()
    print(rnd_df.round(2).to_string(index=False)); print()
    print(qc_df.groupby("metric")[["icc_desc", "icc_model", "delta", "n_pairs"]].agg(["min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
