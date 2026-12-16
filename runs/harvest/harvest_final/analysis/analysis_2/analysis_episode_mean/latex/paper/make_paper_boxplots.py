"""Box plots for the main paper (pgfplots), one figure per metric.

Scenarios without seasons (Allotment, Capabilities, Colours) side by side; PriENE and the four
individual principles only. Rows: the variables (ag_wellbeing = days left, ag_berries); M5 (all
agents survive) is a share of episodes, so it is drawn as bars.

Boxes: episodes pooled over the 5 training seeds (quartiles, median; whiskers to the furthest
episode within 1.5 IQR; outlying episodes not drawn). Diamond: the mean, which is what is tested.
Highlighting, as in the tables: best mean = dark blue; not significantly different from
the best = light blue (same test and Holm family of 10 pairs as table_priene_vs_principles_*).

Usage: python make_paper_boxplots.py <analysis_2/analysis_episode_mean> <analysis_1 agent_totals episodes.csv> <out dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EP_MEAN = Path(sys.argv[1])
EPISODES = Path(sys.argv[2])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

# Reuse the significance machinery of the table script (same tests, same families).
sys_argv = sys.argv
sys.argv = ["x", str(EP_MEAN), "/tmp/_unused_tables"]
exec(open(Path(__file__).with_name("make_paper_tables.py")).read().split("COMMON = (")[0])
sys.argv = sys_argv
OUT = Path(sys.argv[3])  # the exec above rebinds OUT

SCEN = [("allotment_noseasons_2groups", "Allotment"),
        ("capabilities_noseasons_2groups", "Capabilities"),
        ("colours_noseasons", "Colours")]
SOC = ["PriENE", "baseline", "utilitarian", "egalitarian", "maximin"]
XLAB = ["PriENE", "self-int.", "util.", "egal.", "maximin"]
VARS = [("days_left", r"$ag\fsub{wellbeing}$"), ("berries", r"$ag\fsub{berries}$")]
METRICS = [("M1", "inequality", "M1_inequality"), ("M2", "minimum", "M2_minimum"),
           ("M3", "maximum", "M3_maximum"), ("M4", "total", "M4_total"),
           ("M5", "all agents survive", None)]

tab = pd.read_csv(EP_MEAN / "table_b_priene_vs_principles_long.csv")
eps = pd.read_csv(EPISODES)
m6 = pd.read_csv(EP_MEAN / "m6_episodes.csv")


def priene_of(cond):
    t = tab[tab.test_condition == cond]
    return t[t.is_priene].society.iloc[0]


def highlight(cond, metric):
    dm = tab[(tab.test_condition == cond) & (tab.metric == metric)].set_index("column")
    means = {c: dm.loc[c, "mean"] for c in SOC}
    return tied_with_best(means, metric, cond)


def box_stats(x):
    x = np.sort(np.asarray(x, float))
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo = x[x >= q1 - 1.5 * iqr].min()
    hi = x[x <= q3 + 1.5 * iqr].max()
    return lo, q1, med, q3, hi, x.mean()


def style(col, best, tied):
    # One hue (Okabe-Ito blue) at two lightnesses: readable with any colour-vision deficiency and in greyscale.
    fill = "bestfill" if col == best else ("tiedfill" if col in tied else "white")
    return fill, "boxedge"


def num(v):
    return f"{v:.6g}"


PREAMBLE_NOTE = ("% Needs: \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots,statistics} "
                 "\\pgfplotsset{compat=1.17}")

captions = {}
for short, word, stem in METRICS:
    # The file holds the plot only; the figure environment, caption and label go in the paper.
    lines = [PREAMBLE_NOTE,
             r"\definecolor{bestfill}{RGB}{0,114,178}",   # Okabe-Ito blue
             r"\definecolor{tiedfill}{RGB}{176,212,236}",  # the same blue, light
             r"\definecolor{boxedge}{RGB}{38,50,64}",
             r"\begin{tikzpicture}",
             r"\begin{groupplot}[group style={group size=3 by %d, horizontal sep=1.1cm, vertical sep=1.6cm},"
             % (1 if stem is None else 2),
             r"  width=0.36\textwidth, height=4.6cm, xmin=0.4, xmax=5.6, xtick={1,...,5},"
             r"  xticklabel style={font=\scriptsize, rotate=40, anchor=north east},"
             r"  yticklabel style={font=\scriptsize}, ylabel style={font=\small},"
             r"  title style={font=\small}, scaled y ticks=true, every axis plot/.append style={solid},"
             r"  enlarge y limits={upper, value=0.15}, clip=false,"
             r"  boxplot/draw direction=y,"
             r"  boxplot/every average/.style={/tikz/mark=diamond*, /tikz/mark size=1.8pt,"
             r"    /tikz/mark options={fill=white, draw=black, solid, line width=0.4pt}}]"]
    rows = [(None, "M\\fsub5 (share of episodes)")] if stem is None else VARS
    for ri, (var, vlabel) in enumerate(rows):
        for si, (cond, sname) in enumerate(SCEN):
            pr = priene_of(cond)
            metric = "M6_all_survive" if stem is None else f"{stem}_{var}"
            best, tied = highlight(cond, metric)
            opts = [r"xticklabels={%s}" % ",".join(XLAB)]
            if ri == 0:
                opts.append(r"title={%s (PriENE: %s)}" % (sname, pr))
            if si == 0:
                opts.append(r"ylabel={%s}" % vlabel)
            if stem is None:
                opts.append("ymin=0")
            lines.append(r"\nextgroupplot[%s]" % ", ".join(opts))
            ymax_marks = []
            for k, col in enumerate(SOC, start=1):
                soc = pr if col == "PriENE" else col
                fill, draw = style(col, best, tied)
                if stem is None:
                    share = m6[(m6.test_condition == cond) & (m6.society == soc)].M6_all_survive.mean()
                    lines.append(
                        rf"\addplot[{draw}, fill={fill}] coordinates {{({k - 0.3},0) ({k - 0.3},{num(share)}) "
                        rf"({k + 0.3},{num(share)}) ({k + 0.3},0)}} \closedcycle;")
                    top = share
                else:
                    x = eps[(eps.test_condition == cond) & (eps.society == soc)][metric]
                    lo, q1, med, q3, hi, mean = box_stats(x)
                    med_style = (r"boxplot/every median/.style={draw=white, line width=0.9pt}, "
                                 if fill == "bestfill" else "")
                    lines.append(
                        rf"\addplot[{draw}, fill={fill}, {med_style}boxplot prepared={{draw position={k}, box extend=0.6, "
                        rf"lower whisker={num(lo)}, lower quartile={num(q1)}, median={num(med)}, "
                        rf"upper quartile={num(q3)}, upper whisker={num(hi)}, average={num(mean)}}}] coordinates {{}};")
    # Heading: which metric the figure shows, centred above the middle column's panel titles.
    lines += [r"\end{groupplot}",
              rf"\node[anchor=south, font=\bfseries] at ([yshift=0.75cm]group c2r1.north) "
              rf"{{M\fsub{short[1]} ({word})}};",
              r"\end{tikzpicture}"]
    if stem is None:
        what = ("M\\fsub5: the share of episodes in which all four agents survive to day 200, "
                "pooled over the five training seeds")
    else:
        what = (f"M\\fsub{short[1]} ({word}) of $ag\\fsub{{wellbeing}}$ (top) and $ag\\fsub{{berries}}$ (bottom) "
                "in each test episode (five training seeds pooled). Box: quartiles and median; whiskers: the furthest "
                "episode within 1.5 IQR (outlying episodes not drawn); diamond: the mean")
        if short == "M1":
            what += "; lower is better"
    cap = (f"\\method{{}} against the individual principles, scenarios without seasons. {what}. "
           "Dark blue: the best mean. Light blue: not significantly different from the best "
           "(run means; Holm-corrected $p \\geq 0.05$ over the 10 pairs of societies shown). "
           "Self-int.: self-interested; util.: utilitarian; egal.: egalitarian.")
    lines += [""]
    captions[short] = cap
    (OUT / f"fig_boxplot_{short.lower()}.tex").write_text("\n".join(lines))
# The figure environments to paste into the paper, one per metric.
wrap = []
for short, word, stem in METRICS:
    wrap += [r"\begin{figure}[tbp]", r"\centering", rf"\input{{fig_boxplot_{short.lower()}}}",
             rf"\caption{{{captions[short]}}}", rf"\label{{fig:boxplot_{short.lower()}}}", r"\end{figure}", ""]
(OUT / "fig_boxplot_figures.tex").write_text("\n".join(wrap))
print("written to", OUT)
