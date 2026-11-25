"""Synthetic validation of descriptive vs model-based vergence measures.

Each synthetic recording = real stimulus schedule + known vergence response + the real
noise-and-gap track of one GazeBaseVR recording (noise_bank.npz). The unchanged
repository pipeline (clean -> templates -> descriptive_biomarkers / fit_first_order)
is applied. Two sessions of a synthetic observer use the noise tracks of the two
sessions of one real observer (316 real within-round pairs).

Ground truth per session and direction:
  PV_true  = A / tau    (all generators are scaled so that this holds)
  lat_true = t0
  tau_true = tau        (first-order generator only)
"""
from __future__ import annotations
import warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr

from . import models as _models
from .signal_processing import clean
from .segmentation import templates, demanded_step_abs
from .biomarkers import descriptive_biomarkers
from .models import fit_first_order
from .reliability import icc21

FS = 250.0
Z_NEAR, Z_FAR = 0.3543, 0.4433

# ---- trait distributions, from the real first-order fits (model_biomarker_table.csv, n = 740)
# log-normal for tau, normal for t0, log-normal for gain; centre = median, spread = robust SD
PARAMS = {
    "conv": dict(t0_med=0.2191, t0_sd=0.0306, tau_med=0.1217, tau_lsd=0.433),
    "div":  dict(t0_med=0.2144, t0_sd=0.0283, tau_med=0.1027, tau_lsd=0.395),
}
# one gain per observer-session, shared by both directions (real conv/div gains: Spearman 0.91)
GAIN_MED, GAIN_LSD = 1.118, 0.153
ZETA_RANGE = (0.45, 0.99)          # second-order damping, inner range of the real fits
G3_FAST_FRAC, G3_SLOW_RATIO = 0.7, 6.0
TRIAL_T0_SD, TRIAL_TAU_LSD = 0.015, 0.10   # trial-to-trial jitter within a recording


def robust_sd_log(x):
    x = np.log(np.asarray(x, float)); return 1.4826 * np.median(np.abs(x - np.median(x)))


# ---------------------------------------------------------------- unit step responses
def unit_response(gen, t, tau, zeta=None):
    """Unit-amplitude response for t >= 0 (zero before), scaled so max slope = 1/tau."""
    t = np.maximum(t, 0.0)
    if gen == "G1":
        return 1 - np.exp(-t / tau)
    if gen == "G2":
        # find wn so that peak slope of the 2nd-order response equals 1/tau
        tt = np.linspace(0, 20, 20001)
        wd = np.sqrt(1 - zeta ** 2)
        y = 1 - np.exp(-zeta * tt) * (np.cos(wd * tt) + zeta / wd * np.sin(wd * tt))
        pmax = np.max(np.gradient(y, tt))                     # peak slope for wn = 1
        wn = 1.0 / (tau * pmax)
        wdn = wn * wd
        return 1 - np.exp(-zeta * wn * t) * (np.cos(wdn * t) + zeta * wn / wdn * np.sin(wdn * t))
    if gen == "G3":
        f, r = G3_FAST_FRAC, G3_SLOW_RATIO
        tf = tau * (f + (1 - f) / r)                          # peak slope f/tf + (1-f)/(r tf) = 1/tau
        return f * (1 - np.exp(-t / tf)) + (1 - f) * (1 - np.exp(-t / (r * tf)))
    raise ValueError(gen)


# ---------------------------------------------------------------- observers and sessions
def draw_observers(n, rho, rng):
    """Trait + session values for each direction. rho = share of trait variance."""
    out = []
    for i in range(n):
        obs = {}
        zg = rng.standard_normal()
        gains = {s: GAIN_MED * np.exp(GAIN_LSD * (np.sqrt(rho) * zg + np.sqrt(1 - rho) * rng.standard_normal()))
                 for s in (1, 2)}
        for dn, p in PARAMS.items():
            zt = rng.standard_normal(2)
            for s in (1, 2):
                mix = np.sqrt(rho) * zt + np.sqrt(1 - rho) * rng.standard_normal(2)
                obs[(dn, s)] = dict(t0=p["t0_med"] + p["t0_sd"] * mix[0],
                                    tau=p["tau_med"] * np.exp(p["tau_lsd"] * mix[1]),
                                    gain=gains[s])
            obs[(dn, "zeta")] = rng.uniform(*ZETA_RANGE)
        out.append(obs)
    return out


def build_recording(gen, step_deg, sess, zeta, tr, zafter, n, rng):
    """Noise-free vergence, demanded vergence and zT for one recording."""
    zT = np.empty(n)
    z_first = Z_FAR if np.isclose(zafter[0], Z_NEAR, atol=0.02) else Z_NEAR
    bounds = np.r_[0, tr, n]
    levels = np.r_[z_first, zafter]
    for k in range(len(bounds) - 1):
        zT[bounds[k]:bounds[k + 1]] = levels[k]
    near = zT < 0.5 * (Z_NEAR + Z_FAR)
    vd = np.where(near, 8.0 + step_deg, 8.0)                  # demanded vergence (deg)
    t = np.arange(n) / FS
    v = np.where(near[0], 8.0 + step_deg, 8.0) * np.ones(n)
    cur = v[0]
    for k, i0 in enumerate(tr):
        dn = "conv" if near[i0] else "div"
        p = sess[dn]
        t0 = p["t0"] + TRIAL_T0_SD * rng.standard_normal()
        tau = p["tau"] * np.exp(TRIAL_TAU_LSD * rng.standard_normal())
        target = (8.0 + step_deg * p["gain"]) if dn == "conv" else 8.0
        delta = target - cur
        v += delta * unit_response(gen, t - (i0 / FS + t0), tau, zeta[dn]) * (t >= i0 / FS + t0)
        cur = target
    return v, vd, zT


def measure(v_obs, vd, zT, vmax):
    vf, _ = clean(v_obs, vmax=vmax)
    tpl = templates(vf, vd, zT)
    ddem = demanded_step_abs(vd)
    out = dict(valid_frac=float(np.isfinite(vf).mean()))
    for dn in ("conv", "div"):
        tp = tpl.get(dn)
        if tp is None:
            continue
        d = descriptive_biomarkers(tp, dn, ddem)
        out[f"{dn}_pv_d"], out[f"{dn}_lat_d"], out[f"{dn}_gain_d"] = d["peakvel"], d["latency_ms"], d["gain"]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = fit_first_order(tp, dn)
            out[f"{dn}_pv_m"], out[f"{dn}_lat_m"], out[f"{dn}_tau_m"] = m["peakvel"], m["latency_ms"], m["tau_ms"]
        except Exception:
            pass
    return out


def set_amplitude_bounds(step_deg):
    """Repository bounds cap A at 10 deg (set for 2-deg steps); scale the cap with the step."""
    from .config import M1_BOUNDS
    lo, hi = M1_BOUNDS
    _models.M1_BOUNDS = (lo, [hi[0], hi[1], max(10.0, 3.0 * step_deg)])


def run_condition(bank, pairs, gen, step_deg, noise_scale, rho, vmax_mode, seed):
    set_amplitude_bounds(step_deg)
    rng = np.random.default_rng(seed)
    obs = draw_observers(len(pairs), rho, rng)
    vmax = 60.0 if vmax_mode == "fixed" else max(60.0, 30.0 * step_deg)
    rows = []
    for i, (subj, rnd, k1, k2) in enumerate(pairs):
        zeta = {dn: obs[i][(dn, "zeta")] for dn in ("conv", "div")}
        for s, key in ((1, k1), (2, k2)):
            noise = bank["noise__" + key].astype(float)
            tr, za = bank["tr__" + key], bank["zafter__" + key]
            sess = {dn: obs[i][(dn, s)] for dn in ("conv", "div")}
            v, vd, zT = build_recording(gen, step_deg, sess, zeta, tr, za, len(noise), rng)
            v_obs = v + noise_scale * noise                   # NaNs of the real track are kept
            row = dict(obs=i, real_subject=subj, real_round=rnd, session=s, key=key)
            for dn in ("conv", "div"):
                p = sess[dn]
                row.update({f"{dn}_pv_true": step_deg * p["gain"] / p["tau"],
                            f"{dn}_lat_true": 1000 * p["t0"], f"{dn}_tau_true": 1000 * p["tau"]})
            row.update(measure(v_obs, vd, zT, vmax))
            rows.append(row)
    df = pd.DataFrame(rows)
    df["gen"], df["step_deg"], df["noise_scale"], df["rho"], df["vmax_mode"], df["seed"] = \
        gen, step_deg, noise_scale, rho, vmax_mode, seed
    return df


def load_bank(path_npz, path_meta):
    bank = np.load(path_npz)
    meta = pd.read_csv(path_meta)
    p = meta.pivot_table(index=["subject", "round"], columns="session", values="key", aggfunc="first").dropna()
    pairs = [(s, r, row[1], row[2]) for (s, r), row in p.iterrows()]
    return {k: bank[k] for k in bank.files}, pairs


# ---------------------------------------------------------------- summary statistics
def _pair_icc(df, col):
    p = df.pivot_table(index="obs", columns="session", values=col).dropna()
    return (icc21(p.values.astype(float)) if len(p) > 10 else np.nan), len(p)


def summarise(df):
    """One row per run x direction x measure: true ICC, estimated ICCs, accuracy, quality dependence."""
    out = []
    keys = ["gen", "step_deg", "noise_scale", "rho", "vmax_mode", "rep"]
    for kv, g in df.groupby(keys):
        for dn in ("conv", "div"):
            for meas, true in (("pv", "pv_true"), ("lat", "lat_true")):
                row = dict(zip(keys, kv), dir=dn, measure=meas)
                tcol = f"{dn}_{true}"
                row["icc_true"], _ = _pair_icc(g, tcol)
                for m in ("d", "m"):
                    c = f"{dn}_{meas}_{m}"
                    if c not in g:
                        continue
                    x = g[[c, tcol, "valid_frac"]].dropna()
                    row[f"fail_{m}"] = 1 - len(x) / len(g)
                    row[f"icc_{m}"], row["n_pairs"] = _pair_icc(g, c)
                    row[f"rho_true_{m}"] = spearmanr(x[c], x[tcol])[0]
                    rel = x[c] / x[tcol]
                    row[f"medratio_{m}"] = rel.median()
                    row[f"rho_err_q_{m}"] = spearmanr(np.log(rel.clip(1e-6)), x["valid_frac"])[0]
                out.append(row)
    s = pd.DataFrame(out)
    s["att_d"], s["att_m"] = s.icc_d / s.icc_true, s.icc_m / s.icc_true
    return s
