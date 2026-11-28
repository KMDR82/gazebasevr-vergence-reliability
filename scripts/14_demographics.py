#!/usr/bin/env python3
"""Sex difference, data quality and the demographic screen.

All analyses are at the observer level: each observer's quality-controlled
recordings are averaged, as for Fig. 5.

1. Data quality by sex: valid-sample fraction, Mann-Whitney U test.
2. Divergence peak velocity by sex, for the point estimate and for the
   model-based estimate:
   - unadjusted: Mann-Whitney U test and Cohen's d (women minus men);
   - quality-adjusted: sex coefficient in an OLS model with valid-sample fraction;
   - quality-matched: each woman is paired with the man whose valid-sample
     fraction is nearest (1:1, without replacement, caliper CALIPER), then the
     Mann-Whitney test and Cohen's d are repeated in the matched set.
3. Demographic screen: OLS models of every measure on age, sex, dominant eye
   and corrective lenses, each adjusted for valid-sample fraction and IPD
   (and for age and sex where these are not the tested factor).
   Benjamini-Hochberg false-discovery-rate control over all tests.
   For the smallest uncorrected p-value, the model is refitted without
   observers whose Cook's distance exceeds 4/n; if the factor is age, the rank
   correlation is also given, overall and for observers up to AGE_CHECK years.

Inputs (in --out): biomarker_table.csv, model_biomarker_table.csv,
vac_offset_table.csv (stage 07, for IPD); participant_details.xlsx from --raw
(or next to it, or under /kaggle/input).
Outputs (in --out/demographics): sex_quality.csv, sex_matched_pairs.csv,
demographic_screen.csv, summary.txt
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import _bootstrap  # noqa: F401
from src.io_gazebasevr import find_one
from src.biomarkers import apply_qc
from src.quality import fdr_bh
from src.config import DESC_FEATS

MODEL_FEATS = ["conv_lat_m", "div_lat_m", "conv_tau_m", "div_tau_m", "conv_pv_m", "div_pv_m"]
CALIPER = 0.005   # maximum difference in valid-sample fraction within a matched pair
AGE_CHECK = 30    # sensitivity check for an age effect: observers up to this age only
KEYS = ["subject", "round", "session", "file"]


def col(df, *ks):
    for c in df.columns:
        if all(k in str(c).lower() for k in ks):
            return c


def find_meta(raw):
    p = find_one(raw, "participant_details.xlsx")
    if not p:
        for root in (os.path.dirname(os.path.abspath(raw)), "/kaggle/input"):
            if os.path.isdir(root):
                p = find_one(root, "participant_details.xlsx")
                if p:
                    break
    return p


def cohend(men, women):
    s = np.sqrt(((len(men) - 1) * men.std() ** 2 + (len(women) - 1) * women.std() ** 2)
                / (len(men) + len(women) - 2))
    return (women.mean() - men.mean()) / s


def nn_match(A, caliper=CALIPER):
    """1:1 nearest-neighbour matching of women to men on valid-sample fraction."""
    men = A[A.gender == "Male"].sort_values("vf")
    women = A[A.gender == "Female"].sort_values("vf")
    free = men.copy(); pairs = []
    for sid, r in women.iterrows():
        if free.empty:
            break
        d = (free.vf - r.vf).abs()
        j = d.idxmin()
        if d[j] <= caliper:
            pairs.append((sid, j, r.vf, free.loc[j, "vf"]))
            free = free.drop(j)
    return pd.DataFrame(pairs, columns=["female", "male", "vf_female", "vf_male"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = os.path.join(a.out, "demographics"); os.makedirs(out, exist_ok=True)

    bt = pd.read_csv(os.path.join(a.out, "biomarker_table.csv"))
    mb = pd.read_csv(os.path.join(a.out, "model_biomarker_table.csv"))
    vt = pd.read_csv(os.path.join(a.out, "vac_offset_table.csv"))[["file", "ipd_mm"]]
    q = apply_qc(bt).merge(mb, on=KEYS, how="inner").merge(vt, on="file", how="left")

    meta_path = find_meta(a.raw)
    print("participant metadata:", meta_path)
    if not meta_path:
        raise SystemExit("participant_details.xlsx not found")
    meta = pd.read_excel(meta_path)
    PID, RND = col(meta, "participant", "id"), col(meta, "recording", "round")
    first = meta.sort_values(RND).groupby(PID).first()
    demo = pd.DataFrame({
        "age": pd.to_numeric(first[col(meta, "age")], errors="coerce"),
        "gender": first[col(meta, "gender")].astype(str).str.strip(),
        "dom": first[col(meta, "dominant")].astype(str).str.strip(),
        "lens": pd.to_numeric(first[col(meta, "wear", "corrective")], errors="coerce"),
    })
    demo.index.name = "subject"

    feats = DESC_FEATS + MODEL_FEATS
    agg = q.groupby("subject")[["valid_frac", "ipd_mm"] + feats].mean().rename(columns={"valid_frac": "vf"})
    A = agg.join(demo, how="inner")
    lines = [f"observers with QC recordings and metadata: {len(A)}"]

    # 0. recordings excluded by quality control
    from src.config import QC
    fails = pd.DataFrame({
        "valid_frac": bt.valid_frac < QC["valid_frac"],
        "corr": ~(bt["corr"] >= QC["corr"]),            # NaN correlation counts as a failure
        "responses": (bt.n_conv < QC["n_conv"]) | (bt.n_div < QC["n_div"]),
    })
    excl = fails.any(axis=1)
    lines.append(f"recordings: {len(bt)}, excluded by QC: {int(excl.sum())}, kept: {int((~excl).sum())}")
    for c in fails:
        lines.append(f"  failing {c}: {int(fails[c].sum())} (only this criterion: "
                     f"{int((fails[c] & (fails.sum(axis=1) == 1)).sum())})")
    lines.append(f"  excluded recordings, median valid-sample fraction {bt.valid_frac[excl].median():.3f}, "
                 f"median correlation {bt['corr'][excl].median():.3f}")
    rec = bt[["subject", "round"]].assign(excluded=excl.values).merge(
        meta[[PID, RND, col(meta, "age"), col(meta, "gender")]].rename(
            columns={PID: "subject", RND: "round", col(meta, "age"): "age_rec",
                     col(meta, "gender"): "gender_rec"}), on=["subject", "round"], how="left")
    rec["gender_rec"] = rec.gender_rec.astype(str).str.strip()
    ea, ia = rec[rec.excluded].age_rec.dropna(), rec[~rec.excluded].age_rec.dropna()
    tab = pd.crosstab(rec.excluded, rec.gender_rec.where(rec.gender_rec.isin(["Male", "Female"])))
    chi = stats.chi2_contingency(tab)[1]
    fem = tab["Female"] / tab.sum(axis=1)
    lines.append(f"  age at recording: excluded median {ea.median():.0f} (IQR {ea.quantile(.25):.0f}-"
                 f"{ea.quantile(.75):.0f}), kept median {ia.median():.0f} (IQR {ia.quantile(.25):.0f}-"
                 f"{ia.quantile(.75):.0f}), Mann-Whitney p = {stats.mannwhitneyu(ea, ia)[1]:.3g}")
    lines.append(f"  women: excluded {fem.get(True, np.nan):.3f}, kept {fem.get(False, np.nan):.3f}, "
                 f"chi-square p = {chi:.3g}")
    n_obs, n_kept = bt.subject.nunique(), bt[~excl].subject.nunique()
    lines.append(f"  observers: {n_obs}, with at least one kept recording: {n_kept}, none kept: {n_obs - n_kept}")
    pd.DataFrame({"criterion": list(fails.columns),
                  "n_failing": [int(fails[c].sum()) for c in fails],
                  "n_only": [int((fails[c] & (fails.sum(axis=1) == 1)).sum()) for c in fails]}
                 ).to_csv(os.path.join(out, "qc_exclusions.csv"), index=False)

    # 1-2. sex and data quality
    S = A[A.gender.isin(["Male", "Female"])].copy()
    S["female"] = (S.gender == "Female").astype(int)
    m_, f_ = S[S.female == 0], S[S.female == 1]
    p_vf = stats.mannwhitneyu(m_.vf, f_.vf)[1]
    lines.append(f"valid-sample fraction: men {m_.vf.mean():.3f} (n={len(m_)}), "
                 f"women {f_.vf.mean():.3f} (n={len(f_)}), Mann-Whitney p = {p_vf:.4g}")
    pairs = nn_match(S)
    pairs.to_csv(os.path.join(out, "sex_matched_pairs.csv"), index=False)
    M = S.loc[list(pairs.female) + list(pairs.male)]
    lines.append(f"quality-matched set: {len(pairs)} pairs (caliper {CALIPER}); "
                 f"vf men {M[M.female == 0].vf.mean():.3f}, women {M[M.female == 1].vf.mean():.3f}")
    rows = []
    for nm, c in [("point estimate", "div_peakvel"), ("model-based", "div_pv_m")]:
        d0 = S.dropna(subset=[c]); mm, ff = d0[d0.female == 0][c], d0[d0.female == 1][c]
        p_u = stats.mannwhitneyu(mm, ff)[1]
        p_a = smf.ols(f"{c} ~ female + vf", data=d0).fit().pvalues["female"]
        dM = M.dropna(subset=[c]); mmM, ffM = dM[dM.female == 0][c], dM[dM.female == 1][c]
        rho, p_rho = stats.spearmanr(d0[c], d0.vf)
        rows.append(dict(measure=nm, n_men=len(mm), n_women=len(ff), mean_men=mm.mean(),
                         mean_women=ff.mean(), d=cohend(mm, ff), p_unadjusted=p_u,
                         p_quality_adjusted=p_a, d_matched=cohend(mmM, ffM),
                         p_matched=stats.mannwhitneyu(mmM, ffM)[1],
                         rho_vf=rho, p_rho_vf=p_rho))
    sq = pd.DataFrame(rows); sq.to_csv(os.path.join(out, "sex_quality.csv"), index=False)
    lines.append(sq.round(4).to_string(index=False))

    # 3. demographic screen
    A["female"] = (A.gender == "Female").astype(float).where(A.gender.isin(["Male", "Female"]))
    A["dom_right"] = (A.dom == "Right").astype(float).where(A.dom.isin(["Right", "Left"]))
    res, fits = [], {}
    tests = [("age", "age", "female"), ("sex", "female", "age"),
             ("dominant eye (right)", "dom_right", "age + female"),
             ("corrective lenses", "lens", "age + female")]
    for tname, term, extra in tests:
        for f in feats:
            d = A.dropna(subset=[f, term, "vf", "ipd_mm"] + extra.replace(" ", "").split("+"))
            fit = smf.ols(f"{f} ~ {term} + {extra} + vf + ipd_mm", data=d).fit()
            res.append(dict(factor=tname, measure=f, coef=fit.params[term],
                            p_raw=fit.pvalues[term], n=len(d)))
            fits[(tname, f)] = (fit, d, term, extra)
    R = pd.DataFrame(res)
    R["p_fdr"], R["sig_fdr"] = fdr_bh(R.p_raw.values)
    R = R.sort_values("p_raw").reset_index(drop=True)
    R.to_csv(os.path.join(out, "demographic_screen.csv"), index=False)
    lines.append(f"demographic screen: {len(R)} tests, {int(R.sig_fdr.sum())} significant after FDR (q < 0.05)")
    lines.append(R.head(5).round(4).to_string(index=False))
    t0 = R.iloc[0]
    fit, d, term, extra = fits[(t0.factor, t0.measure)]
    cook = fit.get_influence().cooks_distance[0]
    keep = cook <= 4 / len(d)
    fit2 = smf.ols(f"{t0.measure} ~ {term} + {extra} + vf + ipd_mm", data=d[keep]).fit()
    lines.append(f"smallest uncorrected p: {t0.factor} ~ {t0.measure}, p = {t0.p_raw:.4g} (n={len(d)}); "
                 f"without {int((~keep).sum())} high-influence observers (Cook's D > 4/n): "
                 f"p = {fit2.pvalues[term]:.4g}, coef {fit.params[term]:.3g} -> {fit2.params[term]:.3g}")
    if term == "age":   # the age distribution is narrow and right-skewed
        rho, p_rho = stats.spearmanr(d.age, d[t0.measure])
        y = d[d.age <= AGE_CHECK]
        rho2, p_rho2 = stats.spearmanr(y.age, y[t0.measure])
        fy = smf.ols(f"{t0.measure} ~ {term} + {extra} + vf + ipd_mm", data=y).fit()
        lines.append(f"age: median {d.age.median():.0f} (IQR {d.age.quantile(.25):.0f}-{d.age.quantile(.75):.0f}), "
                     f"{int((d.age > AGE_CHECK).sum())} observers older than {AGE_CHECK}; "
                     f"Spearman rho = {rho:.3f} (p = {p_rho:.3g}); "
                     f"observers <= {AGE_CHECK}: rho = {rho2:.3f} (p = {p_rho2:.3g}, n = {len(y)}), "
                     f"OLS slope {fy.params[term]:.3g} per year (p = {fy.pvalues[term]:.3g}) "
                     f"vs {fit.params[term]:.3g} in all observers")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
