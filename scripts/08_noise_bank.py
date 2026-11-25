#!/usr/bin/env python3
"""Real noise-and-gap bank for the synthetic validation (stage 08).

For every QC recording this stores, at the original 250 Hz timing, the real stimulus
schedule and a noise track: the raw measured vergence minus its plateau level, with
the recording's own missing samples kept where they occurred. Inside the first
PLATEAU_START_S after each step the true response is unknown, so the values there are
filled with plateau residuals drawn from the same recording; the real NaN pattern of
that window is preserved.

Outputs: <out>/noise_bank/noise_bank.npz, <out>/noise_bank/noise_bank_meta.csv
"""
import argparse, glob, os
from pathlib import Path
import numpy as np, pandas as pd

FS, ZT_EPS, PLATEAU_START_S = 250.0, 1e-6, 1.0
QC = dict(valid_frac=0.80, corr=0.50, n_conv=6, n_div=6)
SEED = 20261125


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    OUT_DIR = os.path.join(a.out, "noise_bank")
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    bt = pd.read_csv(os.path.join(a.out, "biomarker_table.csv"))
    q = bt[(bt.valid_frac >= QC["valid_frac"]) & (bt["corr"] >= QC["corr"])
           & (bt.n_conv >= QC["n_conv"]) & (bt.n_div >= QC["n_div"])]
    paths = {Path(p).name: p for p in glob.glob(f"{a.raw}/**/*.csv", recursive=True)}
    print("QC recordings:", len(q), "| found on disk:", q.file.isin(paths).sum())

    tracks, meta = {}, []
    for i, r in enumerate(q.itertuples()):
        d = pd.read_csv(paths[r.file])
        raw = (d["lx"] - d["rx"]).to_numpy(float)          # unfiltered measured vergence
        zT = d["zT"].to_numpy(float)
        tr = np.where(np.abs(np.diff(zT)) > ZT_EPS)[0] + 1
        bounds = np.r_[0, tr, len(raw)]
        noise = np.full_like(raw, np.nan)
        resid_pool = []
        for k in range(len(bounds) - 1):                    # plateau residuals
            a, b = bounds[k], bounds[k + 1]
            s = a + (int(PLATEAU_START_S * FS) if k > 0 else 0)
            if b - s < int(0.3 * FS):
                continue
            seg = raw[s:b]
            if np.isfinite(seg).sum() < 10:
                continue
            noise[s:b] = seg - np.nanmedian(seg)
            resid_pool.append(noise[s:b])
        pool = np.concatenate(resid_pool) if resid_pool else np.array([0.0])
        pool = pool[np.isfinite(pool)]
        for t in tr:                                        # fill transient windows
            a, b = t, min(t + int(PLATEAU_START_S * FS), len(raw))
            start = rng.integers(0, max(len(pool) - (b - a), 1))
            fill = pool[start:start + (b - a)]
            if len(fill) < b - a:
                fill = np.resize(pool, b - a)
            noise[a:b] = fill
        noise[~np.isfinite(raw)] = np.nan                   # restore real data loss exactly
        key = Path(r.file).stem
        tracks[f"noise__{key}"] = noise.astype(np.float32)
        tracks[f"tr__{key}"] = tr.astype(np.int32)
        tracks[f"zafter__{key}"] = zT[tr].astype(np.float32)
        meta.append(dict(key=key, file=r.file, subject=r.subject, round=r.round, session=r.session,
                         n=len(raw), n_trans=len(tr), valid_frac_raw=float(np.isfinite(raw).mean()),
                         valid_frac=r.valid_frac, noise_sd=float(np.nanstd(noise)),
                         noise_mad=float(np.nanmedian(np.abs(noise - np.nanmedian(noise))))))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(q)}")

    np.savez_compressed(f"{OUT_DIR}/noise_bank.npz", **tracks)
    meta = pd.DataFrame(meta)
    meta.to_csv(f"{OUT_DIR}/noise_bank_meta.csv", index=False)
    print(meta[["n", "n_trans", "valid_frac_raw", "valid_frac", "noise_sd", "noise_mad"]]
          .describe(percentiles=[.1, .5, .9]).round(3).to_string())
    print("Saved:", OUT_DIR, "| size MB:", round(os.path.getsize(f"{OUT_DIR}/noise_bank.npz") / 1e6, 1))


if __name__ == "__main__":
    main()
