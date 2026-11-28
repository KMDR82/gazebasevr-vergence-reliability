"""The six manuscript figures (300 dpi, no titles, English labels).

Each figure is written as PNG and vector PDF, with the plotted data in a CSV
of the same name (figure rules of the manuscript).

Plotting functions take already-prepared tables/arrays; the data preparation
(recomputing templates and the model table from raw recordings) lives in
scripts/06_make_figures.py, mirroring the notebook.

Manuscript mapping:
  figure01 = dataset_overview     figure02 = vergence_paradigm
  figure03 = grand_average_fit    figure04 = testretest_scatter
  figure05 = data_quality_confound figure06 = agreement_and_variance
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from .config import FS, M1_BOUNDS, QC
from .models import first_order
from .reliability import icc21

plt.rcParams.update({"savefig.dpi": 300, "figure.dpi": 110, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

BLUE, RED, GREY = "#4C72B0", "#C44E52", "#B0B0B0"
PE, MB = "point estimate", "model-based"


def save(fig, path, data=None):
    """Write PNG + PDF (and CSV of the plotted data) next to each other."""
    import os
    stem = os.path.splitext(path)[0]
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    if data is not None:
        (data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)).to_csv(f"{stem}.csv", index=False)


def panels(axs, labels=None):
    """Centred bold panel letters below each axes."""
    axs = np.ravel(axs)
    labels = labels or [f"({c})" for c in "abcdefgh"]
    for ax, lab in zip(axs, labels):
        ax.annotate(lab, xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -36),
                    textcoords="offset points", ha="center", va="top",
                    fontweight="bold", fontsize=12, annotation_clip=False)


def fig_dataset_overview(meta, bt, task_counts, age, gender, nrounds, path):
    order = ["VRG", "PUR", "VID", "TEX", "RAN"]
    vals = [int(task_counts.get(t, 0)) for t in order]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    bb = ax[0, 0].bar(order, vals, color=BLUE)
    ax[0, 0].set_ylabel("Recordings"); ax[0, 0].set_ylim(0, max(vals) * 1.30)
    for r, v in zip(bb, vals):
        ax[0, 0].text(r.get_x() + r.get_width() / 2, v + 15, str(v), ha="center", fontsize=9)
    ax[0, 0].text(0.98, 0.96, f"total {sum(vals)}", transform=ax[0, 0].transAxes,
                  ha="right", va="top", fontsize=9)
    rc = nrounds.value_counts().sort_index()
    bb = ax[0, 1].bar(rc.index.astype(int).astype(str), rc.values, color="#55A868")
    ax[0, 1].set_xlabel("Number of rounds"); ax[0, 1].set_ylabel("Observers")
    for r, v in zip(bb, rc.values):
        ax[0, 1].text(r.get_x() + r.get_width() / 2, v + 3, str(int(v)), ha="center", fontsize=9)
    ax[0, 2].hist(age.dropna(), bins=20, color=RED, edgecolor="white")
    ax[0, 2].set_xlabel("Age (years)"); ax[0, 2].set_ylabel("Observers")
    ax[0, 2].text(0.97, 0.96, f"{age.mean():.1f}±{age.std():.1f}\n[{int(age.min())}-{int(age.max())}]",
                  transform=ax[0, 2].transAxes, ha="right", va="top", fontsize=9)
    g = gender.value_counts()
    bb = ax[1, 0].bar(g.index.astype(str), g.values, color="#8172B3")
    ax[1, 0].set_ylabel("Observers")
    for r, v in zip(bb, g.values):
        ax[1, 0].text(r.get_x() + r.get_width() / 2, v + 3, str(int(v)), ha="center", fontsize=9)
    ax[1, 1].hist(bt["valid_frac"].dropna(), bins=25, color="#CCB974", edgecolor="white")
    ax[1, 1].set_xlabel("Valid-sample fraction"); ax[1, 1].set_ylabel("Recordings")
    ax[1, 1].axvline(bt["valid_frac"].median(), color="k", ls="--", lw=1)
    ax[1, 2].hist(bt["corr"].dropna(), bins=25, color="#64B5CD", edgecolor="white")
    ax[1, 2].set_xlabel("Measured-demanded correlation"); ax[1, 2].set_ylabel("Recordings")
    ax[1, 2].axvline(bt["corr"].median(), color="k", ls="--", lw=1)
    fig.subplots_adjust(left=.07, right=.98, top=.97, bottom=.15, wspace=.32, hspace=.62)
    panels(ax)
    save(fig, path, dict(item=["recordings_" + t for t in order] + ["rounds_" + str(k) for k in rc.index]
                         + ["age_mean", "age_sd", "valid_frac_median", "corr_median"],
                         value=vals + list(rc.values) + [age.mean(), age.std(),
                                                         bt["valid_frac"].median(), bt["corr"].median()]))


def fig_paradigm(vf, vd, zT, path):
    t = np.arange(len(vf)) / FS
    tr = np.where(np.abs(np.diff(zT)) > 1e-6)[0] + 1
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(t, vf, lw=.7, color=BLUE, label="Measured vergence")
    ax.plot(t, vd, lw=1.3, color=RED, alpha=.8, label="Demanded vergence (geometry)")
    for x in t[tr]:
        ax.axvline(x, color="grey", lw=.4, alpha=.4)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Vergence (deg)")
    lo = np.nanmin([np.nanpercentile(vf, 1), np.nanmin(vd)]) - 1
    hi = np.nanmax([np.nanpercentile(vf, 99), np.nanmax(vd)]) + 1
    ax.set_ylim(lo, hi)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9, frameon=False)
    fig.subplots_adjust(left=.07, right=.98, top=.88, bottom=.16)
    save(fig, path, dict(time_s=t, measured_deg=vf, demanded_deg=vd, target_z=zT))


def fig_grand_average(Tc, Td, path):
    L = Tc.shape[1]; tau = np.arange(L) / FS
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, A, dn, clr in [(ax[0], Tc, "conv", BLUE), (ax[1], Td, "div", RED)]:
        m = np.nanmean(A, 0); sd = np.nanstd(A, 0)
        a_.plot(tau, m, color=clr, lw=2, label="Grand average")
        a_.fill_between(tau, m - sd, m + sd, color=clr, alpha=.15)
        sgn = 1 if dn == "conv" else -1
        y = sgn * m; gg = np.isfinite(y)
        pr, _ = curve_fit(first_order, tau[gg], y[gg],
                          p0=[.15, .2, max(np.nanmedian(y[-30:]), .5)],
                          bounds=M1_BOUNDS, maxfev=8000)
        r2 = 1 - np.nansum((y[gg] - first_order(tau, *pr)[gg]) ** 2) / np.nansum((y[gg] - np.nanmean(y[gg])) ** 2)
        a_.plot(tau, sgn * first_order(tau, *pr), "k--", lw=1.4,
                label=f"First-order model ($R^2$ = {r2:.2f})")
        a_.axhline(0, color="grey", lw=.5)
        a_.set_xlabel("Time after depth step (s)"); a_.set_ylabel("Δ vergence (deg)")
        a_.legend(fontsize=8, frameon=False)
    fig.subplots_adjust(left=.07, right=.98, top=.97, bottom=.2, wspace=.28)
    panels(ax)
    save(fig, path, dict(time_s=tau, conv_mean=np.nanmean(Tc, 0), conv_sd=np.nanstd(Tc, 0),
                         div_mean=np.nanmean(Td, 0), div_sd=np.nanstd(Td, 0)))


def fig_testretest_scatter(bt_qc, mtab, path):
    """Session-1 vs session-2 divergence peak velocity, coloured by quality."""
    vfp = bt_qc.pivot_table(index=["subject", "round"], columns="session",
                            values="valid_frac").dropna()

    def pair_xy(piv):
        piv = piv.dropna()
        j = piv.join(vfp.mean(axis=1).rename("vfm")).dropna()
        cols = list(piv.columns)
        return j[cols[0]].values.astype(float), j[cols[1]].values.astype(float), j["vfm"].values

    xd, yd, cd = pair_xy(bt_qc.pivot_table(index=["subject", "round"], columns="session", values="div_peakvel"))
    xm, ym, cm = pair_xy(mtab.pivot_table(index=["subject", "round"], columns="session", values="div_pv_m"))
    norm = Normalize(vmin=0.80, vmax=1.00); cmap = "viridis"
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.0))
    for a_, X, Y, C in [(ax[0], xd, yd, cd), (ax[1], xm, ym, cm)]:
        icc = icc21(np.column_stack([X, Y])); r = stats.spearmanr(X, Y)[0]
        lo = min(X.min(), Y.min()); hi = max(X.max(), Y.max()); pad = 0.05 * (hi - lo)
        lim = [lo - pad, hi + pad]
        a_.plot(lim, lim, "--", color="0.4", lw=1, zorder=1)
        a_.scatter(X, Y, c=C, cmap=cmap, norm=norm, s=22, alpha=.85,
                   edgecolor="white", lw=.3, zorder=2)
        a_.set_xlim(lim); a_.set_ylim(lim); a_.set_aspect("equal", "box"); a_.grid(alpha=.25, lw=.5)
        a_.set_xlabel("Session 1 (deg/s)"); a_.set_ylabel("Session 2 (deg/s)")
        a_.text(0.04, 0.96, f"ICC = {icc:.2f}\n$\\rho$ = {r:.2f}\nn = {len(X)}",
                transform=a_.transAxes, va="top", ha="left", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=.9))
    panels(ax)
    fig.subplots_adjust(left=.08, right=.88, top=.97, bottom=.18, wspace=.28)
    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cax = fig.add_axes([0.90, 0.22, 0.02, 0.62])
    fig.colorbar(sm, cax=cax).set_label("Valid-sample fraction")
    n = max(len(xd), len(xm))
    pad_ = lambda v: np.r_[v, np.full(n - len(v), np.nan)]
    save(fig, path, dict(pe_s1=pad_(xd), pe_s2=pad_(yd), pe_valid=pad_(cd),
                         mb_s1=pad_(xm), mb_s2=pad_(ym), mb_valid=pad_(cm)))


def fig_quality_confound(bt_qc, mtab, gmap, path):
    agg = bt_qc.groupby("subject").agg(vf=("valid_frac", "mean"), pv_desc=("div_peakvel", "mean"))
    aggm = mtab.groupby("subject").agg(pv_mod=("div_pv_m", "mean"))
    A = agg.join(aggm).join(gmap)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(A["vf"], A["pv_desc"], s=10, alpha=.4, color=GREY, label=PE.capitalize())
    ax[0].scatter(A["vf"], A["pv_mod"], s=10, alpha=.4, color=BLUE, label=MB.capitalize())
    rd = stats.spearmanr(A["vf"], A["pv_desc"], nan_policy="omit")[0]
    rm = stats.spearmanr(A["vf"], A["pv_mod"], nan_policy="omit")[0]
    ax[0].set_xlabel("Valid-sample fraction"); ax[0].set_ylabel("Divergence peak velocity (deg/s)")
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].text(0.03, 0.97, f"{PE}: $\\rho$ = {rd:.2f}\n{MB}: $\\rho$ = {rm:.2f}",
               transform=ax[0].transAxes, va="top", fontsize=9)

    def cohend(a, b):
        s = np.sqrt(((len(a) - 1) * a.std() ** 2 + (len(b) - 1) * b.std() ** 2) / (len(a) + len(b) - 2))
        return (b.mean() - a.mean()) / s

    AB = A[A["gender"].isin(["Male", "Female"])]
    ds, ps, labs = [], [], [PE.capitalize(), MB.capitalize()]
    for c in ["pv_desc", "pv_mod"]:
        m_ = AB[AB.gender == "Male"][c].dropna(); f_ = AB[AB.gender == "Female"][c].dropna()
        ds.append(cohend(m_, f_)); ps.append(stats.mannwhitneyu(m_, f_)[1])
    bb = ax[1].bar(labs, ds, color=[GREY, BLUE]); ax[1].axhline(0, color="k", lw=.6)
    ax[1].set_ylabel("Cohen's d (women - men)")
    for r, dv, pv in zip(bb, ds, ps):
        ax[1].text(r.get_x() + r.get_width() / 2, dv + (0.02 if dv >= 0 else -0.04),
                   f"d = {dv:.2f}\n" + ("p < 0.001" if pv < 0.001 else f"p = {pv:.3f}"), ha="center",
                   va="bottom" if dv >= 0 else "top", fontsize=9)
    fig.subplots_adjust(left=.08, right=.98, top=.97, bottom=.2, wspace=.3)
    panels(ax)
    out = A.reset_index()[["subject", "vf", "pv_desc", "pv_mod", "gender"]].rename(
        columns={"pv_desc": "pv_point_estimate", "pv_mod": "pv_model_based"})
    out.loc[len(out)] = ["_cohen_d", np.nan, ds[0], ds[1], "p=" + ";".join(f"{v:.4g}" for v in ps)]
    save(fig, path, out)


def fig_agreement_and_variance(bt_qc, mtab, feats, labels, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    pvt = mtab.pivot_table(index=["subject", "round"], columns="session",
                           values="div_pv_m").dropna().values.astype(float)
    mn = pvt.mean(1); dfr = pvt[:, 0] - pvt[:, 1]; bias = dfr.mean(); loa = 1.96 * dfr.std(ddof=1)
    ax[0].scatter(mn, dfr, s=10, alpha=.4, color=BLUE)
    ax[0].axhline(bias, color="k"); ax[0].axhline(bias + loa, color=RED, ls="--")
    ax[0].axhline(bias - loa, color=RED, ls="--")
    ax[0].set_xlabel("Mean of S1 and S2, divergence peak velocity (deg/s)"); ax[0].set_ylabel("S1 - S2 (deg/s)")
    ax[0].text(0.03, 0.97, f"Bias = {bias:.2f} deg/s\nLoA = ±{loa:.1f} deg/s",
               transform=ax[0].transAxes, va="top", fontsize=9)
    # error SD relative to between-observer SD: unitless, so all measures share one axis
    bsd = [np.sqrt(bt_qc.groupby("subject")[f].mean().var(ddof=1)) for f in feats]
    esd = [np.sqrt(bt_qc.groupby("subject")[f].var(ddof=1).mean()) for f in feats]
    ratio = np.array(esd) / np.array(bsd)
    y = np.arange(len(feats))
    ax[1].barh(y, ratio, 0.6, color=GREY)
    ax[1].axvline(1.0, color="k", lw=.8, ls=":")
    for yi, r in zip(y, ratio):
        ax[1].text(r + 0.03, yi, f"{r:.2f}", va="center", fontsize=8,
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax[1].set_yticks(y); ax[1].set_yticklabels(labels, fontsize=8)
    ax[1].set_xlim(0, max(1.25, ratio.max() * 1.2))
    ax[1].set_xlabel("Error SD / between-observer SD")
    fig.subplots_adjust(left=.1, right=.98, top=.97, bottom=.2, wspace=.35)
    panels(ax)
    n = max(len(mn), len(feats))
    pad_ = lambda v: list(v) + [np.nan] * (n - len(v))
    save(fig, path, dict(ba_mean=pad_(mn), ba_diff=pad_(dfr), measure=pad_(labels),
                         between_sd=pad_(bsd), error_sd=pad_(esd), ratio=pad_(ratio)))
