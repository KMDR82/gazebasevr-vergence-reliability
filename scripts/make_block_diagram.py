#!/usr/bin/env python3
"""Block diagram of the whole study (manuscript Fig. 1).

One layout specification produces both an editable draw.io file and the
vector PDF / PNG used in the manuscript, so the two always agree.
Coordinates are in points for a figure as wide as the journal text block
(390 pt); the draw.io file uses the same layout scaled by DRAWIO_SCALE.

Usage: python scripts/make_block_diagram.py --out figures
Outputs: fig_pipeline.drawio, fig_pipeline.pdf, fig_pipeline.png
"""
import argparse, os
from xml.sax.saxutils import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W = 390.0                 # figure width (pt) = text width of the template
DRAWIO_SCALE = 2.0
FS_TITLE, FS_BODY = 7.2, 6.1

STYLE = {   # fill, stroke
    "extract": ("#EEF3F9", "#4A6FA5"),
    "pe":      ("#EFEFEF", "#7F7F7F"),
    "mb":      ("#DCE6F2", "#2F5597"),
    "qc":      ("#FFFFFF", "#4A6FA5"),
    "eval":    ("#F1F5EC", "#5B7F3A"),
    "valid":   ("#FBF4E6", "#B07D2B"),
}

C0, C1, C2, CW = 0.0, 136.0, 272.0, 118.0        # three columns
HALF = (W - 18.0) / 2.0                          # two-column width

# rows: (y, h); y measured from the top
PAD, LINE, GAP, SEP_GAP = 4.0, FS_BODY + 1.7, 16.0, 28.0


def box_h(n_lines):
    return PAD + FS_TITLE + 2.2 + n_lines * LINE + PAD


_ROW_LINES = [3, 3, 3, 1, 4, 5]                 # body lines of the fullest box in each row
_rows, _y = [], 0.0
for _i, _n in enumerate(_ROW_LINES):
    _h = box_h(_n)
    _rows.append((_y, _h))
    _y += _h + (SEP_GAP if _i == 4 else GAP)
RA, RB, RC, RD, RE, RF = _rows

# Each box: id, x, (y, h), w, style, title, body lines (matplotlib mathtext), body lines (draw.io html)
BOXES = [
    ("b1", C0, RA, CW, "extract", "1  Input data",
     ["GazeBaseVR vergence task", "407 observers, 1004 recordings", "250 Hz binocular HMD tracker"],
     ["GazeBaseVR vergence task", "407 observers, 1004 recordings", "250 Hz binocular HMD tracker"]),
    ("b2", C1, RA, CW, "extract", "2  Vergence signals",
     [r"$V_\mathrm{meas}=\theta_L-\theta_R$", r"$V_\mathrm{dem}$ from target and eye", "positions (gaze-independent)"],
     ["V<sub>meas</sub> = θ<sub>L</sub> − θ<sub>R</sub>", "V<sub>dem</sub> from target and eye",
      "positions (gaze-independent)"]),
    ("b3", C2, RA, CW, "extract", "3  Preprocessing",
     [r"mask $|dV/dt|$ > 60°/s", "interpolate, 10 Hz zero-phase", "Butterworth, restore gaps"],
     ["mask |dV/dt| &gt; 60°/s", "interpolate, 10 Hz zero-phase", "Butterworth, restore gaps"]),
    ("b4", C2, RB, CW, "extract", "4  Segmentation",
     ["steps from target depth", "baseline: 0.2 s pre-step median", "keep segment if > 60% valid"],
     ["steps from target depth", "baseline: 0.2 s pre-step median", "keep segment if &gt;60% valid"]),
    ("b5", C0, RB, C1 + CW, "extract", "5  Ensemble template",
     ["median of the valid samples at each time point, ≥ 3 segments,",
      "separately for convergence and divergence"],
     ["median of the valid samples at each time point, ≥3 segments,",
      "separately for convergence and divergence"]),
    ("b6a", C0, RC, HALF, "pe", "6a  Point estimates",
     ["numerical derivative of the template", "latency (10%), gain, settling time (90%)",
      r"peak velocity = max $dV/dt$"],
     ["numerical derivative of the template", "latency (10%), gain, settling time (90%)",
      "peak velocity = max dV/dt"]),
    ("b6b", W - HALF, RC, HALF, "mb", "6b  Model-based estimates",
     [r"fit $v(t)=A\,(1-e^{-(t-t_0)/\tau})$", r"latency $t_0$, time constant $\tau$, gain $A$",
      r"peak velocity = $A/\tau$; second-order fit compared"],
     ["fit v(t) = A (1 − e<sup>−(t−t<sub>0</sub>)/τ</sup>)",
      "latency t<sub>0</sub>, time constant τ, gain A",
      "peak velocity = A/τ; second-order fit compared"]),
    ("b7", C0, RD, W, "qc", "7  Quality control",
     [r"valid-sample fraction ≥ 0.80, measured–demanded $r$ ≥ 0.50, ≥ 6 responses per direction"
      " → 740 recordings, 316 pairs"],
     ["valid-sample fraction ≥0.80, measured–demanded r ≥0.50, ≥6 responses per direction"
      " → 740 recordings, 316 pairs"]),
    ("b8", C0, RE, CW, "eval", "8  Test–retest reliability",
     ["ICC(2,1), bootstrap 95% CI", "ΔICC model vs. point estimate", r"SEM, MDC$_{95}$, Bland–Altman,",
      "Spearman–Brown projection"],
     ["ICC(2,1), bootstrap 95% CI", "ΔICC model vs. point estimate", "SEM, MDC<sub>95</sub>, Bland–Altman,",
      "Spearman–Brown projection"]),
    ("b9", C1, RE, CW, "eval", "9  Data-quality dependence",
     ["Spearman ρ with valid fraction", "sex: unadjusted, adjusted,", "quality-matched",
      "FDR screen of demographics"],
     ["Spearman ρ with valid fraction", "sex: unadjusted, adjusted,", "quality-matched",
      "FDR screen of demographics"]),
    ("b10", C2, RE, CW, "eval", "10  Sensitivity analyses",
     ["observer-level bootstrap", "rounds analysed separately", "36 stricter QC settings"],
     ["observer-level bootstrap", "rounds analysed separately", "36 stricter QC settings"]),
    ("b11", C0, RF, CW, "valid", "Synthetic validation",
     ["real noise and gap tracks", "+ known responses: first-order,", "second-order, two-component;",
      "steps 2–15°, noise ×1, ×2", "→ stages 3–8: ICC recovery, bias"],
     ["real noise and gap tracks", "+ known responses: first-order,", "second-order, two-component;",
      "steps 2–15°, noise ×1, ×2", "→ stages 3–8: ICC recovery, bias"]),
    ("b12", C1, RF, CW, "valid", "Second dataset",
     ["HoloLens 2 + Pupil Core,", "13 participants; saccade and", "head turn with each depth change",
      "→ stages 3–6: split-half", "agreement (applicability)"],
     ["HoloLens 2 + Pupil Core,", "13 participants; saccade and", "head turn with each depth change",
      "→ stages 3–6: split-half", "agreement (applicability)"]),
    ("b13", C2, RF, CW, "valid", "Display geometry",
     ["from stage 2: vergence–", "accommodation conflict", "0.72–2.82 D (0.57 D per step);",
      "static vergence offset 2.29°", "(removed by the baseline)"],
     ["from stage 2: vergence–", "accommodation conflict", "0.72–2.82 D (0.57 D per step);",
      "static vergence offset 2.29°", "(removed by the baseline)"]),
]

# Arrows as polylines of (x, y) points in pt (y from the top)
def mid(r):
    return r[0] + r[1] / 2

ARROWS = [
    [(C0 + CW, mid(RA)), (C1, mid(RA))],
    [(C1 + CW, mid(RA)), (C2, mid(RA))],
    [(C2 + CW / 2, RA[0] + RA[1]), (C2 + CW / 2, RB[0])],
    [(C2, mid(RB)), (C1 + CW, mid(RB))],
    [(HALF / 2, RB[0] + RB[1]), (HALF / 2, RC[0])],
    [(W - HALF + 25, RB[0] + RB[1]), (W - HALF + 25, RC[0])],
    [(HALF / 2, RC[0] + RC[1]), (HALF / 2, RD[0])],
    [(W - HALF / 2, RC[0] + RC[1]), (W - HALF / 2, RD[0])],
    [(C0 + CW / 2, RD[0] + RD[1]), (C0 + CW / 2, RE[0])],
    [(C1 + CW / 2, RD[0] + RD[1]), (C1 + CW / 2, RE[0])],
    [(C2 + CW / 2, RD[0] + RD[1]), (C2 + CW / 2, RE[0])],
]
SEP_Y = (RE[0] + RE[1] + RF[0]) / 2          # dashed rule above the validation lane
SEP_LABEL = "Validation and context"
H = RF[0] + RF[1] + 1.0


def draw_pdf(path_base):
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1, W + 1); ax.set_ylim(H + 1, -1); ax.axis("off")
    for bid, x, (y, h), w, st, title, body, _ in BOXES:
        fill, stroke = STYLE[st]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4",
                                    fc=fill, ec=stroke, lw=0.8))
        block = FS_TITLE + 2.2 + len(body) * LINE
        y0 = y + (h - block) / 2
        ax.text(x + w / 2, y0, title, ha="center", va="top", fontsize=FS_TITLE,
                fontweight="bold", color="#1F1F1F")
        for i, line in enumerate(body):
            ax.text(x + w / 2, y0 + FS_TITLE + 2.2 + i * LINE, line, ha="center", va="top",
                    fontsize=FS_BODY, color="#262626")
    for pts in ARROWS:
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                         lw=0.8, color="#404040", shrinkA=0, shrinkB=0.5))
    ax.plot([0, W], [SEP_Y, SEP_Y], ls=(0, (3, 2)), lw=0.6, color="#9A9A9A")
    ax.text(W / 2, SEP_Y, f"  {SEP_LABEL}  ", ha="center", va="center", fontsize=FS_BODY,
            style="italic", color="#6B6B6B", bbox=dict(fc="white", ec="none", pad=0.6))
    fig.savefig(path_base + ".pdf")
    fig.savefig(path_base + ".png", dpi=300)
    plt.close(fig)


def write_drawio(path):
    s = DRAWIO_SCALE
    cells, k = [], 2
    for bid, x, (y, h), w, st, title, _, body in BOXES:
        fill, stroke = STYLE[st]
        label = (f'<b style="font-size:{FS_TITLE * s:.0f}px">{escape(title)}</b><br>'
                 + "<br>".join(body))
        style = (f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                 f"fontFamily=Helvetica;fontSize={FS_BODY * s:.0f};fontColor=#262626;verticalAlign=middle;")
        cells.append(f'<mxCell id="{bid}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" '
                     f'vertex="1" parent="1"><mxGeometry x="{x * s:.1f}" y="{y * s:.1f}" '
                     f'width="{w * s:.1f}" height="{h * s:.1f}" as="geometry"/></mxCell>')
    for pts in ARROWS:
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        style = "endArrow=block;endFill=1;endSize=5;html=1;strokeColor=#404040;strokeWidth=1.5;"
        cells.append(f'<mxCell id="e{k}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" '
                     f'as="geometry"><mxPoint x="{x0 * s:.1f}" y="{y0 * s:.1f}" as="sourcePoint"/>'
                     f'<mxPoint x="{x1 * s:.1f}" y="{y1 * s:.1f}" as="targetPoint"/></mxGeometry></mxCell>')
        k += 1
    cells.append(f'<mxCell id="sep" style="endArrow=none;dashed=1;html=1;strokeColor=#9A9A9A;" edge="1" '
                 f'parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="0" y="{SEP_Y * s:.1f}" '
                 f'as="sourcePoint"/><mxPoint x="{W * s:.1f}" y="{SEP_Y * s:.1f}" as="targetPoint"/>'
                 f'</mxGeometry></mxCell>')
    cells.append(f'<mxCell id="seplabel" value="{SEP_LABEL}" style="text;html=1;align=center;'
                 f'verticalAlign=middle;fontStyle=2;fontSize={FS_BODY * s:.0f};fontColor=#6B6B6B;'
                 f'labelBackgroundColor=#FFFFFF;" vertex="1" parent="1"><mxGeometry x="{(W / 2 - 60) * s:.1f}" '
                 f'y="{(SEP_Y - 6) * s:.1f}" width="{120 * s:.1f}" height="{12 * s:.1f}" as="geometry"/>'
                 f'</mxCell>')
    xml = ('<mxfile host="app.diagrams.net"><diagram name="Pipeline" id="pipeline">'
           f'<mxGraphModel dx="1000" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
           f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W * s + 20:.0f}" '
           f'pageHeight="{H * s + 20:.0f}" math="0" shadow="0"><root><mxCell id="0"/>'
           '<mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, "fig_pipeline")
    draw_pdf(base)
    write_drawio(base + ".drawio")
    print("written:", base + ".pdf", base + ".png", base + ".drawio")


if __name__ == "__main__":
    main()
