"""External check on the Arefin et al. (2025) PLOS ONE dataset (OSF sn4gh).

Raw files: <s>_gaze_<env>.csv, no header. Column meaning (0-based) follows the
authors' MATLAB code (Verg_data_real_AR_VR_func.m):
  0 subject, 1 environment label (unreliable; environment is taken from the file name),
  2 phase, 3 target depth index 1-4 (a change marks a new stimulus), 5 inter-trial
  interval, 6 button, 7 timestamp (s), 8 confidence,
  9-11 binocular gaze direction, 12-14 3-D gaze point (m),
  15-17 gaze normal eye 0, 18-20 eye centre eye 0 (m),
  21-26 copy of 9-14,
  27-29 gaze normal eye 1, 30-32 eye centre eye 1 (m).
Vergence follows the authors' definition: the angle between the vectors from each
eye centre to the 3-D gaze point.

Rows whose gaze vectors are all zero carry no binocular sample (and are the only rows
with out-of-order timestamps); they are dropped together with rows of confidence < 0.75.
The remaining samples are resampled to a uniform 250 Hz grid; grid points inside gaps
longer than MAX_GAP_S are left missing.
"""
from __future__ import annotations
import os, re, warnings
import numpy as np, pandas as pd

from . import models as _models
from .config import M1_BOUNDS
from .signal_processing import clean
from .biomarkers import descriptive_biomarkers
from .models import fit_first_order

FS = 250.0
DEPTHS_M = {1: 0.25, 2: 0.75, 3: 1.5, 4: 4.0}
CONF_MIN = 0.75
MAX_GAP_S = 0.020
PRE_S, POST_S = 0.20, 3.0
MIN_VALID_TRIAL = 0.50            # authors' trial criterion: at most 50 % invalid samples
EXCLUDED_BY_AUTHORS = {"s8", "s10", "s14"}
FNAME = re.compile(r"(s\d+)_gaze_(real|AR|VR)\.csv$", re.I)


def load_recording(path):
    d = pd.read_csv(path, header=None, low_memory=False)
    num = d.iloc[:, 3:33].apply(pd.to_numeric, errors="coerce")
    num.columns = range(3, 33)
    vec = num.loc[:, 9:32].to_numpy(float)
    valid = np.isfinite(vec).all(1) & ~np.all(vec == 0, axis=1) & (num[8].to_numpy() >= CONF_MIN)
    gp = num.loc[:, 12:14].to_numpy(float).copy()
    gp[np.abs(gp) > 1] = np.nan                                # as in the authors' code
    e0, e1 = num.loc[:, 18:20].to_numpy(float), num.loc[:, 30:32].to_numpy(float)
    r, l = e0 - gp, e1 - gp
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = np.sum(r * l, 1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(l, axis=1))
    verg = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    ipd = np.linalg.norm(e0 - e1, axis=1)
    t = num[7].to_numpy(float)
    ok = valid & np.isfinite(verg) & np.isfinite(t)
    samples = pd.DataFrame(dict(t=t[ok], verg=verg[ok])).sort_values("t").drop_duplicates("t")
    ipd_m = float(np.nanmedian(ipd[ok]))

    # stimulus onsets: change of the target-depth index; time = first valid sample at/after the change
    dep = num[3].fillna(0).to_numpy()
    prev = np.r_[0, dep[:-1]]
    idx = np.where((dep != prev) & (dep > 0))[0]
    valid_idx = np.where(ok)[0]
    onsets = []
    for i in idx:
        k = np.searchsorted(valid_idx, i)
        if k < len(valid_idx):
            onsets.append((t[valid_idx[k]], int(dep[i])))
    return samples, onsets, ipd_m


def resample(samples, fs=FS, max_gap=MAX_GAP_S):
    t, v = samples.t.to_numpy(), samples.verg.to_numpy()
    grid = np.arange(t[0], t[-1], 1 / fs)
    vi = np.interp(grid, t, v)
    k = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gap = t[k] - t[k - 1]
    vi[gap > max_gap] = np.nan
    return grid, vi


def demanded(ipd_m, depth_m):
    return np.degrees(2 * np.arctan(ipd_m / 2 / depth_m))


def trial_measures(grid, v, onset_t, start_idx, end_idx, ipd_m):
    """Descriptive and model-based measures for one depth step (baseline-referenced)."""
    dem0, dem1 = demanded(ipd_m, DEPTHS_M[start_idx]), demanded(ipd_m, DEPTHS_M[end_idx])
    step = abs(dem1 - dem0)
    dn = "conv" if dem1 > dem0 else "div"
    i0 = int(np.searchsorted(grid, onset_t))
    a, b = i0 - int(PRE_S * FS), i0 + int(POST_S * FS)
    out = dict(start=start_idx, end=end_idx, direction=dn, step_dem=step)
    if a < 0 or b > len(v):
        return out
    seg = v[a:b].copy()
    vmax = max(60.0, 30.0 * step)                         # blink threshold scaled with step size
    if np.isfinite(seg).sum() < 20:
        out["valid_frac"] = float(np.isfinite(seg).mean()); return out
    segc, _ = clean(seg, vmax=vmax)
    out["valid_frac"] = float(np.isfinite(segc[int(PRE_S * FS):]).mean())
    if out["valid_frac"] < MIN_VALID_TRIAL:
        return out
    pre = segc[:int(PRE_S * FS)]
    base = np.nanmedian(pre) if np.isfinite(pre).any() else np.nan
    if not np.isfinite(base):
        return out
    resp = segc[int(PRE_S * FS):] - base
    out["step_meas"] = float(np.nanmedian(resp[int(0.8 * len(resp)):]))
    d = descriptive_biomarkers(resp, dn, step)
    out.update(pv_d=d["peakvel"], lat_d=d["latency_ms"], gain_d=d["gain"])
    lo, hi = M1_BOUNDS
    _models.M1_BOUNDS = (lo, [hi[0], hi[1], max(10.0, 3.0 * step)])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = fit_first_order(resp, dn)
        out.update(pv_m=m["peakvel"], lat_m=m["latency_ms"], tau_m=m["tau_ms"], A_m=m["A"], r2_m=m["r2"])
    except Exception:
        pass
    finally:
        _models.M1_BOUNDS = M1_BOUNDS
    return out


def process_file(path):
    m = FNAME.search(os.path.basename(path))
    subj, env = m.group(1).lower(), m.group(2).lower()
    samples, onsets, ipd_m = load_recording(path)
    grid, v = resample(samples)
    rows = []
    for k in range(1, len(onsets)):                       # first onset has no known start depth
        t_on, end_idx = onsets[k]
        start_idx = onsets[k - 1][1]
        if start_idx == end_idx:
            continue
        r = trial_measures(grid, v, t_on, start_idx, end_idx, ipd_m)
        r.update(subject=subj, env=env, trial=k, ipd_mm=1000 * ipd_m,
                 excluded_by_authors=subj in EXCLUDED_BY_AUTHORS)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- template-based split-half analysis
def trial_segment(grid, v, onset_t, start_idx, end_idx, ipd_m):
    """Baseline-referenced, cleaned response (POST_S long) for one depth step, or None."""
    dem0, dem1 = demanded(ipd_m, DEPTHS_M[start_idx]), demanded(ipd_m, DEPTHS_M[end_idx])
    step = abs(dem1 - dem0)
    i0 = int(np.searchsorted(grid, onset_t))
    a, b = i0 - int(PRE_S * FS), i0 + int(POST_S * FS)
    if a < 0 or b > len(v):
        return None, step
    seg = v[a:b].copy()
    if np.isfinite(seg).sum() < 20:
        return None, step
    segc, _ = clean(seg, vmax=max(60.0, 30.0 * step))
    if np.isfinite(segc[int(PRE_S * FS):]).mean() < MIN_VALID_TRIAL:
        return None, step
    pre = segc[:int(PRE_S * FS)]
    if not np.isfinite(pre).any():
        return None, step
    return segc[int(PRE_S * FS):] - np.nanmedian(pre), step


def file_segments(path):
    """All usable trial segments of one file with cell keys and repetition order."""
    m = FNAME.search(os.path.basename(path))
    subj, env = m.group(1).lower(), m.group(2).lower()
    samples, onsets, ipd_m = load_recording(path)
    grid, v = resample(samples)
    out, seen = [], {}
    for k in range(1, len(onsets)):
        t_on, end_idx = onsets[k]
        start_idx = onsets[k - 1][1]
        if start_idx == end_idx:
            continue
        rep = seen.get((start_idx, end_idx), 0) + 1          # occurrence order of this transition
        seen[(start_idx, end_idx)] = rep
        resp, step = trial_segment(grid, v, t_on, start_idx, end_idx, ipd_m)
        out.append(dict(subject=subj, env=env, start=start_idx, end=end_idx, rep=rep, step_dem=step,
                        direction="conv" if end_idx < start_idx else "div", resp=resp))
    return out


def template_measures(segs, direction, step):
    """Median template of a list of responses -> descriptive and model-based measures."""
    arr = np.array([s for s in segs if s is not None])
    if len(arr) == 0:
        return {}
    tpl = np.nanmedian(arr, axis=0)
    out = dict(n_trials=len(arr))
    d = descriptive_biomarkers(tpl, direction, step)
    out.update(pv_d=d["peakvel"], lat_d=d["latency_ms"])
    lo, hi = M1_BOUNDS
    _models.M1_BOUNDS = (lo, [hi[0], hi[1], max(10.0, 3.0 * step)])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = fit_first_order(tpl, direction)
        out.update(pv_m=m["peakvel"], lat_m=m["latency_ms"], tau_m=m["tau_ms"], A_m=m["A"], r2_m=m["r2"])
    except Exception:
        pass
    finally:
        _models.M1_BOUNDS = M1_BOUNDS
    return out
