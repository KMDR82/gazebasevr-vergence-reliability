#!/usr/bin/env python3
"""Additional figures: VAC geometry, synthetic study and second dataset (stage 11).

fig_vac_geometry       vergence-accommodation conflict vs assumed focal power (geometry only)
fig_sim_icc_recovery   synthetic study: estimated/true ICC vs step amplitude (needs stage 09)
fig_sim_quality        synthetic study: error vs data quality, rank agreement with truth
fig_external           Arefin et al. (2025) data: split-half agreement and plausibility of template PV (needs stage 13)

Every figure is saved as PNG and PDF (300 dpi) with its data in a CSV of the same name.
No titles inside figures; panel labels centred below the x axis.
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Z_NEAR, Z_FAR = 0.3543, 0.4433            # Lohr et al. (2023), Sci Data 10:177
C_D, C_M, C_NEAR, C_FAR = "#f47230", "#257de0", "#257de0", "#f47230"
GEN_LABEL = {"G1": "First-order generator", "G2": "Second-order generator", "G3": "Two-component generator"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, figdir, name, data):
    data.round(5).to_csv(os.path.join(figdir, f"{name}.csv"), index=False)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def fig_vac(figdir):
    d_near, d_far = 1 / Z_NEAR, 1 / Z_FAR
    step = d_near - d_far
    F = np.linspace(0, 1 / 0.65, 200)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.fill_between(F, d_far - F, d_near - F, color=C_NEAR, alpha=0.12, linewidth=0)
    ax.plot(F, d_near - F, color=C_NEAR, lw=2, label=f"Near target ({Z_NEAR} m)")
    ax.plot(F, d_far - F, color=C_FAR, lw=2, label=f"Far target ({Z_FAR} m)")
    for name, f in [("0.65 m", 0.65), ("1.0 m", 1.0), ("1.5 m", 1.5), ("∞", np.inf)]:
        x = 0 if np.isinf(f) else 1 / f
        ax.axvline(x, color="#9c9c9c", lw=0.8, ls=":")
        ax.text(x + (0.03 if x == 0 else -0.01), 0.12, name, rotation=90,
                ha="left" if x == 0 else "right", va="bottom", fontsize=7, color="#555555")
    ax.annotate("", xy=(0.45, d_near - 0.45), xytext=(0.45, d_far - 0.45),
                arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.8))
    ax.text(0.49, (d_near + d_far) / 2 - 0.62, f"step {step:.2f} D", fontsize=7, va="center")
    ax.set_xlabel("Assumed focal power of headset optics (D)"); ax.set_ylabel("Conflict magnitude (D)")
    ax.set_xlim(0, 1 / 0.65); ax.set_ylim(0, 3.0); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(frameon=False, fontsize=7, loc="upper right"); fig.tight_layout()
    save(fig, figdir, "fig_vac_geometry", pd.DataFrame(dict(focal_power_D=F, vac_near_D=d_near - F, vac_far_D=d_far - F)))


def fig_sim(out, figdir):
    sdir = os.path.join(out, "synthetic")
    s = pd.read_csv(os.path.join(sdir, "sim_summary_by_run.csv"))
    m = s[(s.measure == "pv") & (s.noise_scale == 1) & ((s.step_deg <= 2) | (s.vmax_mode == "scaled"))]
    agg = m.groupby(["gen", "step_deg"]).agg(att_d=("att_d", "mean"), att_d_sd=("att_d", "std"),
                                             att_m=("att_m", "mean"), att_m_sd=("att_m", "std")).reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, (gen, lab) in zip(axs, [("G1", "(a)"), ("G2", "(b)"), ("G3", "(c)")]):
        g = agg[agg.gen == gen]
        ax.axhline(1, color="#9c9c9c", lw=0.8, ls=":")
        ax.errorbar(g.step_deg, g.att_d, yerr=g.att_d_sd, color=C_D, lw=2, marker="o", ms=4, capsize=2, label="Point estimate")
        ax.errorbar(g.step_deg, g.att_m, yerr=g.att_m_sd, color=C_M, lw=2, marker="s", ms=4, capsize=2, label="Model-based")
        ax.set_xticks([2, 5, 10, 15]); ax.set_xlabel("Step amplitude (deg)")
        ax.set_ylim(0, 1.15); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.text(0.5, -0.32, f"{lab} {GEN_LABEL[gen]}", transform=ax.transAxes, ha="center", va="top")
    axs[0].set_ylabel("Estimated / true ICC"); axs[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.subplots_adjust(bottom=0.30)
    save(fig, figdir, "fig_sim_icc_recovery", agg)

    runs = pd.read_csv(os.path.join(sdir, "runs", "G1_s2_n1_r0.6_fixed_rep0.csv"))
    pts = []
    for dn in ("conv", "div"):
        for mm, lab in (("d", "Point estimate"), ("m", "Model-based")):
            x = runs[[f"{dn}_pv_{mm}", f"{dn}_pv_true", "valid_frac"]].dropna()
            pts.append(pd.DataFrame(dict(panel="a", method=lab, direction=dn, valid_frac=x.valid_frac,
                                         log_ratio=np.log(x[f"{dn}_pv_{mm}"] / x[f"{dn}_pv_true"]))))
    pts = pd.concat(pts)
    r = s[(s.measure == "pv") & (s.step_deg == 2)].groupby(["gen", "noise_scale"])[["rho_true_d", "rho_true_m"]].mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1, 1.2]))
    ax = axs[0]
    for lab, c, mk in (("Point estimate", C_D, "o"), ("Model-based", C_M, "s")):
        p = pts[pts.method == lab]
        ax.scatter(p.valid_frac, p.log_ratio, s=6, color=c, alpha=0.45, marker=mk, linewidths=0, label=lab)
    ax.axhline(0, color="#9c9c9c", lw=0.8, ls=":")
    ax.set_xlabel("Valid-sample fraction"); ax.set_ylabel("log(estimated / true peak velocity)")
    ax.legend(frameon=False, markerscale=2, loc="lower left"); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.text(0.5, -0.27, "(a)", transform=ax.transAxes, ha="center", va="top")
    ax = axs[1]; xs = np.arange(3); w = 0.2
    for j, (nz, hatch) in enumerate(((1.0, None), (2.0, "///"))):
        rr = r[r.noise_scale == nz].set_index("gen").loc[["G1", "G2", "G3"]]
        ax.bar(xs + (j * 2 - 1.5) * w, rr.rho_true_d, w * 0.92, color=C_D, hatch=hatch, edgecolor="white", lw=0.5,
               label=f"Point estimate, noise {nz:g}x")
        ax.bar(xs + (j * 2 - 0.5) * w, rr.rho_true_m, w * 0.92, color=C_M, hatch=hatch, edgecolor="white", lw=0.5,
               label=f"Model-based, noise {nz:g}x")
    ax.set_xticks(xs); ax.set_xticklabels(["First-order", "Second-order", "Two-component"])
    ax.set_ylabel("Spearman correlation with true PV"); ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.18))
    ax.text(0.5, -0.27, "(b)", transform=ax.transAxes, ha="center", va="top")
    fig.tight_layout(); fig.subplots_adjust(bottom=0.25, top=0.85)
    r2 = r.assign(panel="b")
    save(fig, figdir, "fig_sim_quality", pd.concat([pts, r2], ignore_index=True))


def fig_external(out, figdir):
    """Supplementary figure for the Arefin et al. (2025) data (stage 13 template analysis)."""
    ext = os.path.join(out, "external")
    bp = pd.read_csv(os.path.join(ext, "template_by_pair_main.csv")).sort_values("step_dem")
    c = pd.read_csv(os.path.join(ext, "template_cells.csv"))
    c = c[~c.excluded_by_authors].dropna(subset=["pv_d_all", "pv_m_all"])
    good = ((c.tau_m_all > 20.5) & (c.tau_m_all < 1990) & (c.lat_m_all > 1) & (c.lat_m_all < 999)
            & (c.r2_m_all > 0.7))
    c["pair"] = np.minimum(c.start, c.end).astype(str) + "-" + np.maximum(c.start, c.end).astype(str)
    med = (c.groupby("pair").agg(step_dem=("step_dem", "median"), pv_d=("pv_d_all", "median")).join(
        c[good].groupby("pair").agg(pv_m_good=("pv_m_all", "median"), n_good=("pv_m_all", "size")))
        .reset_index().sort_values("step_dem"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axs[0]
    ax.plot(bp.step_dem, bp.dis_d, color=C_D, lw=2, marker="o", ms=4, label="Point estimate")
    ax.plot(bp.step_dem, bp.dis_m, color=C_M, lw=2, marker="s", ms=4, label="Model-based")
    ax.set_xlabel("Demanded step (deg)"); ax.set_ylabel("|log(PV odd / PV even)|, median")
    ax.set_ylim(0, None); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.legend(frameon=False)
    ax.text(0.5, -0.27, "(a)", transform=ax.transAxes, ha="center", va="top")
    ax = axs[1]
    rng = np.random.default_rng(0)
    jit = lambda n: rng.uniform(-0.25, 0.25, n)
    ax.scatter(c.step_dem + jit(len(c)), c.pv_d_all, s=6, color=C_D, alpha=0.35, linewidths=0)
    ax.scatter(c[good].step_dem + jit(good.sum()), c[good].pv_m_all, s=6, color=C_M, alpha=0.5, linewidths=0, marker="s")
    ax.plot(med.step_dem, med.pv_d, color=C_D, lw=2, marker="o", ms=4, label="Point estimate, all cells")
    ax.plot(med.step_dem, med.pv_m_good, color=C_M, lw=2, marker="s", ms=4, label="Model-based, converged fits")
    ax.set_yscale("log"); ax.set_xlabel("Demanded step (deg)"); ax.set_ylabel("Template peak velocity (deg/s)")
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.text(0.5, -0.27, "(b)", transform=ax.transAxes, ha="center", va="top")
    fig.tight_layout(); fig.subplots_adjust(bottom=0.25)
    data = pd.concat([bp.assign(panel="a"), med.assign(panel="b")], ignore_index=True)
    save(fig, figdir, "fig_external", data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--figdir", default="figures")
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    fig_vac(a.figdir)
    if os.path.exists(os.path.join(a.out, "synthetic", "sim_summary_by_run.csv")):
        fig_sim(a.out, a.figdir)
    else:
        print("synthetic results not found; run 09_synthetic.py first")
    if os.path.exists(os.path.join(a.out, "external", "template_by_pair_main.csv")):
        fig_external(a.out, a.figdir)
    else:
        print("external results not found; run 12 and 13 first (optional)")
    print("figures written to", a.figdir)


if __name__ == "__main__":
    main()
