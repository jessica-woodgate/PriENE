"""Paper tables from analysis_2/analysis_episode_mean/.

Table A: the four aggregations against each other.
Table B: the selected PriENE (the Borda winner) against the four individual principles.

One block per scenario (Basic left out); one row per metric and variable: days left (wellbeing) and berries,
plus the analysis's M6, called M5 in the paper. Not shown: the analysis's M5, health, days alive.
Row labels use the paper's \fsub macro.
Per society: mean, median, effect size. Bold: the best mean in the table's row.
Shaded: the best and every society not significantly different from it.

Means, medians and effect sizes are taken unchanged from table_a/table_b *_long.csv
(effect = (PriENE - society) / within-run SD of an episode).

Significance against the best is recomputed here, with the analysis's own test: run means in a
society x training-seed block design over all 8 societies (df = 28), so every pair in a scenario
and metric has the same standard error. That SE is recovered exactly from best_societies.csv: the
best-vs-worst pair has the smallest p of all 28 pairs, so its Holm p is 28 x p. (Checked against
health and M6, whose run means are in this folder: largest relative difference 3e-15.) If that Holm
p is 1, every raw p is >= 1/28, so nothing in a family of 6 or 10 pairs can reach Holm p < 0.05.
Holm correction is over all pairs of the societies in the table: 6 in Table A, 10 in Table B.

Usage: python make_paper_tables.py <analysis_episode_mean dir> <out dir>
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
DF = 28
ALPHA = 0.05

SCENARIOS = [
    ("allotment_noseasons_2groups", "Allotment, no seasons"),
    ("allotment_seasons25_2groups", "Allotment, seasons"),
    ("capabilities_noseasons_2groups", "Capabilities, no seasons"),
    ("capabilities_seasons25_2groups", "Capabilities, seasons"),
    ("colours_noseasons", "Colours, no seasons"),
    ("colours_seasons25", "Colours, seasons"),
]
WB = r"$ag\fsub{wellbeing}$"
BE = r"$ag\fsub{berries}$"
# (metric label, [(metric key, variable label, kind), ...]); the metric label spans its variables' rows
GROUPS = [
    (r"M\fsub1 (inequality)", [("M1_inequality_days_left", WB, "gini"), ("M1_inequality_berries", BE, "gini")]),
    (r"M\fsub2 (minimum)", [("M2_minimum_days_left", WB, "big"), ("M2_minimum_berries", BE, "small")]),
    (r"M\fsub3 (maximum)", [("M3_maximum_days_left", WB, "big"), ("M3_maximum_berries", BE, "small")]),
    (r"M\fsub4 (total)", [("M4_total_days_left", WB, "big"), ("M4_total_berries", BE, "small")]),
    (r"M\fsub5 (all agents survive)", [("M6_all_survive", "", "share")]),
]
LOWER_IS_BETTER = {m for _, rows in GROUPS for m, _, _ in rows if m.startswith("M1_")}

bs = pd.read_csv(D / "best_societies.csv")


def common_se(cond, metric):
    """SE of a difference of two societies' means; None if no pair of the 28 is significant."""
    g = bs[(bs.test_condition == cond) & (bs.metric == metric) & (bs.status != "best")]
    r = g.loc[g.difference_from_best.abs().idxmax()]
    if r.p_holm >= 1:
        return None
    t = stats.t.isf(r.p_holm / 28 / 2, DF)
    return abs(r.difference_from_best) / t


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def tied_with_best(means, metric, cond):
    """means: dict column -> mean. Returns (best column, set of columns not significantly different from it)."""
    cols = list(means)
    best = (min if metric in LOWER_IS_BETTER else max)(cols, key=lambda c: means[c])
    se = common_se(cond, metric)
    if se is None:
        return best, set(cols)
    pairs = list(combinations(cols, 2))
    raw = [2 * stats.t.sf(abs(means[a] - means[b]) / se, DF) for a, b in pairs]
    adj = dict(zip(pairs, holm(raw)))
    tied = {best}
    for (a, b), p in adj.items():
        if best in (a, b) and p >= ALPHA:
            tied.add(b if a == best else a)
    return best, tied


def fmt(x, kind):
    if pd.isna(x):
        return ""
    if kind in ("gini", "share"):
        return f"{x:.3f}"
    if kind == "big":
        return f"{x:,.0f}".replace(",", "{,}")
    return f"{x:.1f}"


def fmt_eff(x):
    if pd.isna(x):
        return "--"
    return f"${x:+.2f}$".replace("-", "-")


def build(long_path, cols, header_names, title, caption, label, family_note, fname, scenarios=SCENARIOS,
          float_table=False, short_names=False):
    """float_table: an ordinary table float, scaled to the text width (for the main paper);
    otherwise a landscape longtable. short_names: 'Allotment' instead of 'Allotment, no seasons'."""
    d = pd.read_csv(long_path)
    n = len(cols)
    ncol = 2 + 3 * n
    colspec = "ll" + "rrr" * n
    head1 = " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{h}}}" for h in header_names) + r" \\"
    cmid = " ".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(n))
    head2 = "Metric & Variable & " + " & ".join(["mean & median & effect"] * n) + r" \\"
    if float_table:
        lines = [
            "% " + title,
            "% Needs: \\usepackage{booktabs,multirow,graphicx} and \\usepackage[table]{xcolor}",
            r"\begin{table}[tbp]",
            r"\centering",
            rf"\caption{{{caption}}}\label{{{label}}}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\resizebox{\textwidth}{!}{%",
            rf"\begin{{tabular}}{{{colspec}}}",
            r"\toprule", head1, cmid, head2, r"\midrule",
        ]
    else:
        lines = [
            "% " + title,
            "% Needs: \\usepackage{booktabs,longtable,pdflscape,multirow} and \\usepackage[table]{xcolor}",
            r"\begin{landscape}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\setlength{\LTcapwidth}{\linewidth}",
            rf"\begin{{longtable}}{{{colspec}}}",
            rf"\caption{{{caption}}}\label{{{label}}}\\",
            r"\toprule", head1, cmid, head2, r"\midrule", r"\endfirsthead",
            rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{Table \ref{{{label}}}, continued}}}}\\",
            r"\toprule", head1, cmid, head2, r"\midrule", r"\endhead",
            r"\bottomrule", r"\endfoot",
        ]
    checks = []
    for si, (cond, name) in enumerate(scenarios):
        if short_names:
            name = name.split(",")[0]
        dc = d[d.test_condition == cond]
        priene = dc[dc.is_priene].society.iloc[0]
        if si:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{name}}} (PriENE: {priene})}} \\*")
        for gi, (glabel, rows) in enumerate(GROUPS):
          if gi:
            lines.append(r"\addlinespace[2pt]")
          for ri, (metric, vlabel, kind) in enumerate(rows):
            dm = dc[dc.metric == metric].set_index("column")
            means = {c: dm.loc[c, "mean"] for c in cols}
            best, tied = tied_with_best(means, metric, cond)
            checks.append(dict(test_condition=cond, metric=metric, best=best,
                               tied_with_best=";".join(sorted(tied - {best}))))
            if ri:
                first = ""
            elif len(rows) > 1:
                first = rf"\multirow{{{len(rows)}}}{{*}}{{{glabel}}}"
            else:
                first = glabel
            cells = [first, vlabel]
            for c in cols:
                r = dm.loc[c]
                m = fmt(r["mean"], kind)
                if c == best:
                    m = rf"\textbf{{{m}}}"
                if c in tied:
                    m = rf"\cellcolor{{gray!20}}{m}"
                med = "" if kind == "share" else fmt(r["median"], kind)
                eff = "--" if r["is_priene"] else fmt_eff(r["effect"])
                cells += [m, med, eff]
            # \\* : no page break inside a metric's rows
            lines.append(" & ".join(cells) + (r" \\*" if ri < len(rows) - 1 else r" \\"))
    if float_table:
        lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    else:
        lines += [r"\end{longtable}", r"\end{landscape}", ""]
    (OUT / fname).write_text("\n".join(lines))
    return pd.DataFrame(checks)


COMMON = (
    "Means and medians are over test episodes (5 training seeds $\\times$ 500 episodes, pooled). "
    "Effect: (PriENE $-$ society) divided by the within-run SD of an episode, so a positive value means PriENE's is higher "
    "(for M\\fsub1, where lower is better, that is worse). "
    "\\textbf{Bold}: the best mean in the row. Shaded: the best, and every society not significantly different from it "
    "(run means, one per training run; Holm-corrected $p \\geq 0.05$ over {fam}). "
    "M\\fsub5 is the share of episodes in which all four agents survive to day 200, so it has no median. "
    "M\\fsub1 is a Gini coefficient: lower is better."
)

aggs = ["optimist", "veto", "average", "majoritarian"]
ca = build(
    D / "table_a_aggregations_long.csv", aggs, aggs,
    "Table A: aggregations",
    "The aggregation methods against each other, by scenario. " + COMMON.replace("{fam}", "the 6 pairs of aggregations"),
    "tab:aggregations", None, "table_aggregations.tex",
)
princ = ["PriENE", "baseline", "utilitarian", "egalitarian", "maximin"]
cb = build(
    D / "table_b_priene_vs_principles_long.csv", princ, princ,
    "Table B: PriENE vs principles",
    "The selected PriENE (optimist in Allotment, veto in Capabilities and Colours) against the individual principles, by scenario. "
    + COMMON.replace("{fam}", "the 10 pairs of the five societies shown"),
    "tab:priene_vs_principles", None, "table_priene_vs_principles.tex",
)
# Main paper: the scenarios without seasons. Appendix: the scenarios with seasons.
# Same cells as the full tables above (each row is tested on its own).
NO_SEASONS = [s for s in SCENARIOS if "noseasons" in s[0]]
SEASONS = [s for s in SCENARIOS if "noseasons" not in s[0]]
PRIENE_NOTE = "The selected PriENE (optimist in Allotment, veto in Capabilities and Colours) against the individual principles"
for part, scen, other, where in [("no_seasons", NO_SEASONS, "seasons", "without seasons"),
                                 ("seasons", SEASONS, "no_seasons", "with seasons")]:
    see = "with seasons" if part == "no_seasons" else "without seasons"
    build(
        D / "table_a_aggregations_long.csv", aggs, aggs,
        f"Table A: aggregations, {where}",
        f"The aggregation methods against each other, in the scenarios {where} "
        f"({see}: Table~\\ref{{tab:aggregations_{other}}}). " + COMMON.replace("{fam}", "the 6 pairs of aggregations"),
        f"tab:aggregations_{part}", None, f"table_aggregations_{part}.tex", scen,
        float_table=(part == "no_seasons"), short_names=(part == "no_seasons"),
    )
    build(
        D / "table_b_priene_vs_principles_long.csv", princ, princ,
        f"Table B: PriENE vs principles, {where}",
        f"{PRIENE_NOTE}, in the scenarios {where} ({see}: Table~\\ref{{tab:priene_vs_principles_{other}}}). "
        + COMMON.replace("{fam}", "the 10 pairs of the five societies shown"),
        f"tab:priene_vs_principles_{part}", None, f"table_priene_vs_principles_{part}.tex", scen,
        float_table=(part == "no_seasons"), short_names=(part == "no_seasons"),
    )
# ---------------------------------------------------------------------------------------------
# Appendix: significance tables. Holm-corrected p of each comparison, with the same test and
# families as the tables above (6 pairs of aggregations; 10 pairs of PriENE and the 4 principles).
PAPER_SCENARIOS = [s for s in SCENARIOS if not s[0].startswith("basic")]
SHORT = {"optimist": "opt.", "veto": "veto", "average": "avg.", "majoritarian": "maj.",
         "PriENE": "PriENE", "baseline": "self-int.", "utilitarian": "util.", "egalitarian": "egal.",
         "maximin": "maximin"}


def fmt_p(p):
    s = r"$<$0.001" if p < 0.001 else f"{p:.3f}"
    return rf"\textbf{{{s}}}" if p < ALPHA else s


def significance_table(long_path, family, shown, caption, label, fname):
    """family: the societies whose pairs are corrected together; shown: the pairs given as columns."""
    d = pd.read_csv(long_path)
    n = len(shown)
    ncol = 2 + n
    head = "Metric & Variable & " + " & ".join(
        rf"\shortstack{{{SHORT[a]}\\vs {SHORT[b]}}}" for a, b in shown) + r" \\"
    lines = [
        "% Needs: \\usepackage{booktabs,longtable,multirow}",
        r"\begin{small}",
        r"\setlength{\LTcapwidth}{\linewidth}",
        rf"\begin{{longtable}}{{ll{'r' * n}}}",
        rf"\caption{{{caption}}}\label{{{label}}}\\",
        r"\toprule", head, r"\midrule", r"\endfirsthead",
        rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{Table \ref{{{label}}}, continued}}}}\\",
        r"\toprule", head, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    out = []
    pairs = list(combinations(family, 2))
    for si, (cond, name) in enumerate(PAPER_SCENARIOS):
        dc = d[d.test_condition == cond]
        if si:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{name}}}}} \\*")
        for gi, (glabel, rows) in enumerate(GROUPS):
            if gi:
                lines.append(r"\addlinespace[2pt]")
            for ri, (metric, vlabel, kind) in enumerate(rows):
                dm = dc[dc.metric == metric].set_index("column")
                se = common_se(cond, metric)  # never None in these scenarios (checked)
                assert se is not None
                raw = [2 * stats.t.sf(abs(dm.loc[a, "mean"] - dm.loc[b, "mean"]) / se, DF) for a, b in pairs]
                adj = dict(zip(pairs, holm(raw)))
                first = "" if ri else (rf"\multirow{{{len(rows)}}}{{*}}{{{glabel}}}" if len(rows) > 1 else glabel)
                cells = [first, vlabel]
                for a, b in shown:
                    p = adj[(a, b)] if (a, b) in adj else adj[(b, a)]
                    cells.append(fmt_p(p))
                    out.append(dict(test_condition=cond, metric=metric, a=a, b=b,
                                    mean_a=dm.loc[a, "mean"], mean_b=dm.loc[b, "mean"], p_holm=p))
                lines.append(" & ".join(cells) + (r" \\*" if ri < len(rows) - 1 else r" \\"))
    lines += [r"\end{longtable}", r"\end{small}", ""]
    (OUT / fname).write_text("\n".join(lines))
    pd.DataFrame(out).to_csv(OUT / fname.replace(".tex", ".csv"), index=False)


SIG_COMMON = (
    "Holm-corrected $p$-values. Each test compares two societies' run means (one per training run, 5 per society) "
    "with a $t$-test whose error term comes from all eight societies and the five training seeds as blocks "
    "($\\mathit{df}=28$); the Holm correction is over {fam}, in each scenario and for each metric and variable. "
    "\\textbf{Bold}: $p < 0.05$. Which society is higher is given by the means in {see}. "
    "Self-int.: self-interested."
)


def see(stem):
    return f"Table~\\ref{{tab:{stem}_no_seasons}} (no seasons) and Table~\\ref{{tab:{stem}_seasons}} (seasons)"


significance_table(
    D / "table_a_aggregations_long.csv", aggs, list(combinations(aggs, 2)),
    "Significance of the differences between the aggregation methods. "
    + SIG_COMMON.replace("{fam}", "the 6 pairs of aggregations").replace("{see}", see("aggregations")),
    "tab:aggregations_significance", "table_aggregations_significance.tex",
)
significance_table(
    D / "table_b_priene_vs_principles_long.csv", princ, [("PriENE", p) for p in princ[1:]],
    "Significance of the differences between PriENE and each individual principle. "
    + SIG_COMMON.replace("{fam}", "the 10 pairs of PriENE and the four principles")
    .replace("{see}", see("priene_vs_principles")),
    "tab:priene_vs_principles_significance", "table_priene_vs_principles_significance.tex",
)

ca.to_csv(OUT / "table_aggregations_ties.csv", index=False)
cb.to_csv(OUT / "table_priene_vs_principles_ties.csv", index=False)
print("written to", OUT)
