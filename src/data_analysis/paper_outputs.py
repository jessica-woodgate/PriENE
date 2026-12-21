"""
The paper's tables and figures (LaTeX, pgfplots), from the main analysis's results (multiseed_analysis.py), which it reads and never changes:

    python -m src.data_analysis.paper_outputs configs/experiments/harvest_final.yaml

writes into <experiment folder>/analysis/analysis_2/analysis_episode_mean/latex/paper/:
    table_aggregations*.tex -- the four aggregations against each other: every scenario, and those without and with seasons
    table_priene_vs_principles*.tex -- the selected PriENE against the individual principles, the same
    table_*_significance.tex, .csv -- the Holm-corrected p of each comparison; table_*_ties.csv -- the best society and those tied with it
    fig_boxplot_m1.tex ... m5.tex, fig_boxplot_figures.tex -- box plots of the scenarios without seasons, and their figure environments
    table_borda.tex, table_condorcet.tex, voting_results.csv -- how PriENE's aggregation is chosen
    table_anova.tex, .csv -- the split-plot analysis of variance over the six scenarios of the comparison tables
    paper_provenance.json

Days left to live are ag_wellbeing in the paper, baseline is self-interested, and M6 (all agents survive) is the paper's M5 (robustness); the
analysis's own M5 (the episode's length), health and days alive aren't shown. The csvs keep the analysis's metric names, with the paper's in
paper_metric. The labels use the paper's \\fsub macro. The scenarios are harvest_final's (SCENARIOS).

Means, medians and effect sizes (PriENE's mean minus the society's, over the within-run sd of an episode) are the main analysis's. So is the
test: run means in a society x training seed block design over all the societies, so every pair in a scenario and metric has the same
standard error. The Holm correction is over:
    PriENE against the principles (its significance table) -- the main analysis's 16 comparisons of every aggregation with every principle
    the shading of the best society and those not significantly different from it -- the pairs of the societies shown: the 6 of the
        aggregations, or the 10 of PriENE and the principles
    the aggregations against each other (their significance table) -- their 6 pairs
"""
import argparse
import json
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from src.data_analysis import aggregation_voting as voting
from src.data_analysis.environments import LOWER_IS_BETTER
from src.data_analysis.multiseed_analysis import EPISODE_FOLDER, analysis_folder
from src.data_analysis.shared.loading import experiment_folder
from src.data_analysis.shared.provenance import checksums, provenance
from src.data_analysis.shared.societies import AGGREGATIONS, PRIENE, PRINCIPLES
from src.data_analysis.shared.statistics import ALL_CONDITIONS, ALPHA, across_conditions, holm
from src.data_analysis.shared.step_metrics import M6

FOLDER = os.path.join("latex", "paper")
PROVENANCE = "paper_provenance.json"
SCENARIOS = [("allotment_noseasons_2groups", "Allotment, no seasons"), ("allotment_seasons25_2groups", "Allotment, seasons"),
             ("basic_noseasons", "Basic, no seasons"), ("basic_seasons25", "Basic, seasons"),
             ("capabilities_noseasons_2groups", "Capabilities, no seasons"), ("capabilities_seasons25_2groups", "Capabilities, seasons"),
             ("colours_noseasons", "Colours, no seasons"), ("colours_seasons25", "Colours, seasons")]
#the comparison tables and figures leave out Basic, where the agents were trained
TABLE_SCENARIOS = [s for s in SCENARIOS if not s[0].startswith("basic")]
NO_SEASONS = [s for s in TABLE_SCENARIOS if "noseasons" in s[0]]
SEASONS = [s for s in TABLE_SCENARIOS if "noseasons" not in s[0]]
WELLBEING, BERRIES = r"$ag\fsub{wellbeing}$", r"$ag\fsub{berries}$"
#(metric label, [(metric, variable label, number format), ...]); the metric label spans its variables' rows
GROUPS = [(r"M\fsub1 (inequality)", [("M1_inequality_days_left", WELLBEING, "gini"), ("M1_inequality_berries", BERRIES, "gini")]),
          (r"M\fsub2 (minimum)", [("M2_minimum_days_left", WELLBEING, "big"), ("M2_minimum_berries", BERRIES, "small")]),
          (r"M\fsub3 (maximum)", [("M3_maximum_days_left", WELLBEING, "big"), ("M3_maximum_berries", BERRIES, "small")]),
          (r"M\fsub4 (total)", [("M4_total_days_left", WELLBEING, "big"), ("M4_total_berries", BERRIES, "small")]),
          (r"M\fsub5 (robustness)", [(M6, "", "share")])]
#the figures: (the paper's metric, its name, its metric's name without the variable; None: M6)
FIGURES = [("M1", "inequality", "M1_inequality"), ("M2", "minimum", "M2_minimum"), ("M3", "maximum", "M3_maximum"), ("M4", "total", "M4_total"),
           ("M5", "robustness", None)]
#the csvs' paper_metric: what the paper calls each metric
PAPER_NAMES = {M6: "M5 (robustness)", **{f"{stem}_{variable}": f"{short} ({word}), {name}" for short, word, stem in FIGURES if stem
                                         for variable, name in [("days_left", "wellbeing"), ("berries", "berries")]}}
#the variance analysis's effects (statistics.across_conditions), in the table's order: (effect, its heading)
ANOVA_EFFECTS = [("society", "Society"), ("condition", "Scenario"), ("society:condition", r"Society $\times$ scenario"),
                 ("aggregation:condition", r"Aggregation $\times$ scenario")]
SHORT = {"optimist": "opt.", "veto": "veto", "average": "avg.", "majoritarian": "maj.", PRIENE: PRIENE, "baseline": "self-int.",
         "utilitarian": "util.", "egalitarian": "egal.", "maximin": "maximin"}
PRIENE_AND_PRINCIPLES = [PRIENE] + PRINCIPLES
#Okabe-Ito blue at two lightnesses (best, not significantly different from it): readable with any colour-vision deficiency and in greyscale
FIGURE_COLOURS = [r"\definecolor{bestfill}{RGB}{0,114,178}", r"\definecolor{tiedfill}{RGB}{176,212,236}", r"\definecolor{boxedge}{RGB}{38,50,64}"]


class Results:
    """The main analysis's results the paper uses, from its folder for the episodes' metrics; paths: the files read"""

    def __init__(self, folder):
        self.paths = []

        def read(name):
            path = os.path.join(folder, f"{name}.csv")
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path}: run multiseed_analysis first")
            self.paths.append(path)
            return pd.read_csv(path)
        self.aggregations = read("table_a_aggregations_long")
        self.principles = read("table_b_priene_vs_principles_long")
        self.episodes = read("episodes")
        self.survival = read("m6_episodes")
        self.selection = read("selection")
        contrasts = pd.concat([read("aggregation_contrasts"), read("m6_aggregation_contrasts")], ignore_index=True)
        #every pair of societies in a condition and metric has the same standard error and df
        self.errors = contrasts.groupby(["test_condition", "metric"])[["se", "df"]].first()
        #PriENE against each principle, corrected over the 16 comparisons of every aggregation with every principle
        against = pd.concat([read("priene_contrasts"), read("m6_priene_contrasts")], ignore_index=True)
        self.principle_p = against.set_index(["test_condition", "metric", "society_b"])["p_holm"]
        self.run_means = pd.concat([read("per_seed"), read("m6_per_seed")], ignore_index=True)
        self.seeds = self.episodes["training_seed"].nunique()
        self.episodes_per_run = int(self.episodes.groupby(["test_condition", "society", "training_seed"]).size().max())
        self.days = int(self.episodes["M5_robustness"].max())

    def priene(self, condition):
        rows = self.selection[(self.selection["test_condition"] == condition) & self.selection["selected"]]
        return rows["aggregation"].iloc[0]


# ── significance, over the pairs of the societies shown ─────────

def pair_p_values(means, condition, metric, results):
    """{(a, b): the Holm-corrected p of the difference} over every pair of means' societies ({society: mean})"""
    se, df = results.errors.loc[(condition, metric)]
    pairs = list(combinations(means, 2))
    return dict(zip(pairs, holm([2 * stats.t.sf(abs(means[a] - means[b]) / se, df) for a, b in pairs])))


def tied_with_best(means, condition, metric, results):
    """(The best society of means, the set of it and those not significantly different from it)"""
    best = (min if metric in LOWER_IS_BETTER else max)(means, key=lambda society: means[society])
    p_values = pair_p_values(means, condition, metric, results)
    return best, {best} | {b if a == best else a for (a, b), p in p_values.items() if best in (a, b) and p >= ALPHA}


# ── the comparison tables ───────────────────────────────────────

def _format(value, kind):
    if pd.isna(value):
        return ""
    if kind in ("gini", "share"):
        return f"{value:.3f}"
    return f"{value:,.0f}".replace(",", "{,}") if kind == "big" else f"{value:.1f}"


def _effect(value):
    return "--" if pd.isna(value) else f"${value:+.2f}$"


def _metric_rows(lines):
    """Each metric and variable of GROUPS in turn: (metric, number format, its row's first two cells, the row's end), adding the space
    between metrics to lines. A row's end \\\\* allows no page break inside a metric's rows"""
    for position, (label, rows) in enumerate(GROUPS):
        if position:
            lines.append(r"\addlinespace[2pt]")
        for row, (metric, variable, kind) in enumerate(rows):
            first = "" if row else (rf"\multirow{{{len(rows)}}}{{*}}{{{label}}}" if len(rows) > 1 else label)
            yield metric, kind, [first, variable], r" \\*" if row < len(rows) - 1 else r" \\"


def _continued(label, columns, head):
    """A longtable's later pages' head, and its foot"""
    return [r"\endfirsthead", rf"\multicolumn{{{columns}}}{{l}}{{\emph{{Table \ref{{{label}}}, continued}}}}\\", r"\toprule", *head, r"\midrule",
            r"\endhead", r"\bottomrule", r"\endfoot"]


def comparison_table(results, table, columns, title, caption, label, scenarios, float_table=False):
    """
    One table's LaTeX (a block per scenario, a row per metric and variable; mean, median and effect of each society of columns; bold: the
    best mean; shaded: it and those not significantly different from it), and its best and tied societies, one row per metric
    float_table -- an ordinary table scaled to the text width, its scenarios named without their seasons (the main paper's); else a
        landscape longtable
    """
    count, width = len(columns), 2 + 3 * len(columns)
    layout = "ll" + "rrr" * count
    head = [" & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{c}}}" for c in columns) + r" \\",
            " ".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(count)),
            "Metric & Variable & " + " & ".join(["mean & median & effect"] * count) + r" \\"]
    if float_table:
        lines = ["% " + title, "% Needs: \\usepackage{booktabs,multirow,graphicx} and \\usepackage[table]{xcolor}", r"\begin{table}[tbp]",
                 r"\centering", rf"\caption{{{caption}}}\label{{{label}}}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
                 rf"\begin{{tabular}}{{{layout}}}", r"\toprule", *head, r"\midrule"]
    else:
        lines = ["% " + title, "% Needs: \\usepackage{booktabs,longtable,pdflscape,multirow} and \\usepackage[table]{xcolor}",
                 r"\begin{landscape}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\setlength{\LTcapwidth}{\linewidth}",
                 rf"\begin{{longtable}}{{{layout}}}", rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", *head, r"\midrule",
                 *_continued(label, width, head)]
    ties = []
    for position, (condition, name) in enumerate(scenarios):
        name = name.split(",")[0] if float_table else name
        if position:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{width}}}{{l}}{{\textbf{{{name}}} (PriENE: {results.priene(condition)})}} \\*")
        rows = table[table["test_condition"] == condition]
        for metric, kind, cells, end in _metric_rows(lines):
            by_society = rows[rows["metric"] == metric].set_index("column")
            best, tied = tied_with_best(by_society["mean"].reindex(columns).to_dict(), condition, metric, results)
            ties.append({"test_condition": condition, "metric": metric, "paper_metric": PAPER_NAMES[metric], "best": best,
                         "tied_with_best": ";".join(sorted(tied - {best}))})
            for column in columns:
                cell = by_society.loc[column]
                mean = _format(cell["mean"], kind)
                mean = rf"\textbf{{{mean}}}" if column == best else mean
                mean = rf"\cellcolor{{gray!20}}{mean}" if column in tied else mean
                cells += [mean, "" if kind == "share" else _format(cell["median"], kind), "--" if cell["is_priene"] else _effect(cell["effect"])]
            lines.append(" & ".join(cells) + end)
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""] if float_table else [r"\end{longtable}", r"\end{landscape}", ""]
    return "\n".join(lines), pd.DataFrame(ties)


def _p_value(p):
    """A p value's text, bold if below ALPHA"""
    if pd.isna(p):
        return "--"
    text = r"$<$0.001" if p < 0.001 else f"{p:.3f}"
    return rf"\textbf{{{text}}}" if p < ALPHA else text


def priene_p_values(condition, metric, results):
    """{(PriENE, principle): the main analysis's Holm-corrected p}: over the 16 comparisons of every aggregation with every principle, as
    PriENE was chosen among the aggregations from the same runs"""
    return {(PRIENE, principle): results.principle_p.loc[(condition, metric, principle)] for principle in PRINCIPLES}


def significance_table(table, societies, shown, p_values, caption, label):
    """The LaTeX of the Holm-corrected p values (bold: below ALPHA), and as a table. societies: table's columns; shown: the pairs given as
    columns; p_values(means, condition, metric): {(a, b): corrected p} of at least those pairs"""
    width = 2 + len(shown)
    head = ["Metric & Variable & " + " & ".join(rf"\shortstack{{{SHORT[a]}\\vs {SHORT[b]}}}" for a, b in shown) + r" \\"]
    lines = ["% Needs: \\usepackage{booktabs,longtable,multirow}", r"\begin{small}", r"\setlength{\LTcapwidth}{\linewidth}",
             rf"\begin{{longtable}}{{ll{'r' * len(shown)}}}", rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", *head, r"\midrule",
             *_continued(label, width, head)]
    values = []
    for position, (condition, name) in enumerate(TABLE_SCENARIOS):
        rows = table[table["test_condition"] == condition]
        if position:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{width}}}{{l}}{{\textbf{{{name}}}}} \\*")
        for metric, _, cells, end in _metric_rows(lines):
            means = rows[rows["metric"] == metric].set_index("column")["mean"].reindex(societies).to_dict()
            corrected = p_values(means, condition, metric)
            for a, b in shown:
                p = corrected[(a, b)]
                cells.append(_p_value(p))
                values.append({"test_condition": condition, "metric": metric, "paper_metric": PAPER_NAMES[metric], "a": a, "b": b,
                               "mean_a": means[a], "mean_b": means[b], "p_holm": p})
            lines.append(" & ".join(cells) + end)
    return "\n".join(lines + [r"\end{longtable}", r"\end{small}", ""]), pd.DataFrame(values)


def _listed(names):
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def selected_phrase(results):
    """Which aggregation is PriENE where, for the captions: "optimist in Allotment, veto in Capabilities and Colours". A scenario whose
    choice depends on the seasons is named with them"""
    places = {}
    for scenario in dict.fromkeys(name.split(",")[0] for _, name in TABLE_SCENARIOS):
        chosen = {name: results.priene(condition) for condition, name in TABLE_SCENARIOS if name.split(",")[0] == scenario}
        for name, aggregation in ({scenario: next(iter(chosen.values()))} if len(set(chosen.values())) == 1 else chosen).items():
            places.setdefault(aggregation, []).append(name)
    return ", ".join(f"{aggregation} in {_listed(names)}" for aggregation, names in places.items())


def write_comparison_tables(results, out):
    """Every table_aggregations* and table_priene_vs_principles* file"""
    note = (f"Means and medians are over test episodes ({results.seeds} training seeds $\\times$ {results.episodes_per_run} episodes, pooled). "
            "Effect: (PriENE $-$ society) divided by the within-run SD of an episode, so a positive value means PriENE's is higher "
            "(for M\\fsub1, where lower is better, that is worse). "
            "\\textbf{Bold}: the best mean in the row. Shaded: the best, and every society not significantly different from it "
            f"(run means, one per training run; Holm-corrected $p \\geq {ALPHA}$ over FAMILY). "
            f"M\\fsub5 (robustness) is the share of episodes in which all four agents survive to day {results.days}, so it has no median. "
            "M\\fsub1 is a Gini coefficient: lower is better.")
    significance_note = ("Holm-corrected $p$-values. Each test compares two societies' run means (one per training run, "
                         f"{results.seeds} per society) with a $t$-test whose error term comes from all eight societies and the five training "
                         f"seeds as blocks ($\\mathit{{df}}={int(results.errors['df'].iloc[0])}$); the Holm correction is over FAMILY "
                         f"\\textbf{{Bold}}: $p < {ALPHA}$. Which society is higher is given by the means in SEE. Self-int.: self-interested.")
    each = "in each scenario and for each metric and variable"
    against_principles = f"The selected PriENE ({selected_phrase(results)}) against the individual principles"
    for stem, name, table, columns, shown, opening, family, significance_of, corrected, p_values in [
            ("aggregations", "Table A: aggregations", results.aggregations, AGGREGATIONS, list(combinations(AGGREGATIONS, 2)),
             "The aggregation methods against each other", "the 6 pairs of aggregations", "the aggregation methods", f"the 6 pairs of aggregations, {each}.",
             lambda means, condition, metric: pair_p_values(means, condition, metric, results)),
            ("priene_vs_principles", "Table B: PriENE vs principles", results.principles, PRIENE_AND_PRINCIPLES, [(PRIENE, p) for p in PRINCIPLES],
             against_principles, "the 10 pairs of the five societies shown", "PriENE and each individual principle",
             f"the {len(AGGREGATIONS) * len(PRINCIPLES)} comparisons of each of the four aggregation mechanisms with each of the four principles, {each}, "
             "of which the four of the selected aggregation mechanism are shown; correcting over all four aggregation mechanisms accounts for "
             "PriENE being selected from the same runs.", lambda means, condition, metric: priene_p_values(condition, metric, results))]:
        common = note.replace("FAMILY", family)
        for suffix, scenarios, title, caption, floating in [
                ("", TABLE_SCENARIOS, name, f"{opening}, by scenario. ", False),
                ("_no_seasons", NO_SEASONS, f"{name}, without seasons", f"{opening}, in the scenarios without seasons (with seasons: "
                 f"Table~\\ref{{tab:{stem}_seasons}}). ", True),
                ("_seasons", SEASONS, f"{name}, with seasons", f"{opening}, in the scenarios with seasons (without seasons: "
                 f"Table~\\ref{{tab:{stem}_no_seasons}}). ", False)]:
            latex, ties = comparison_table(results, table, columns, title, caption + common, f"tab:{stem}{suffix}", scenarios, floating)
            _write(out, f"table_{stem}{suffix}.tex", latex)
            if not suffix:
                ties.to_csv(os.path.join(out, f"table_{stem}_ties.csv"), index=False)
        see = f"Table~\\ref{{tab:{stem}_no_seasons}} (no seasons) and Table~\\ref{{tab:{stem}_seasons}} (seasons)"
        latex, values = significance_table(table, columns, shown, p_values, f"Significance of the differences between {significance_of}. "
                                           + significance_note.replace("FAMILY", corrected).replace("SEE", see), f"tab:{stem}_significance")
        _write(out, f"table_{stem}_significance.tex", latex)
        values.to_csv(os.path.join(out, f"table_{stem}_significance.csv"), index=False)


# ── the box plots ───────────────────────────────────────────────

def box_statistics(values):
    """(Lower whisker, lower quartile, median, upper quartile, upper whisker, mean): whiskers to the furthest value within 1.5 IQR"""
    values = np.sort(np.asarray(values, float))
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    reach = 1.5 * (q3 - q1)
    return values[values >= q1 - reach].min(), q1, median, q3, values[values <= q3 + reach].max(), values.mean()


def _plot(results, condition, metric, position, column, best, tied):
    """One society's box, or for M6 (1 or 0 in an episode) its bar"""
    society = results.priene(condition) if column == PRIENE else column
    fill = "bestfill" if column == best else "tiedfill" if column in tied else "white"
    number = lambda value: f"{value:.6g}"
    rows = (results.survival if metric == M6 else results.episodes)
    values = rows[(rows["test_condition"] == condition) & (rows["society"] == society)][metric]
    if metric == M6:
        left, right, top = position - 0.3, position + 0.3, number(values.mean())
        return rf"\addplot[boxedge, fill={fill}] coordinates {{({left},0) ({left},{top}) ({right},{top}) ({right},0)}} \closedcycle;"
    low, q1, median, q3, high, mean = (number(value) for value in box_statistics(values))
    median_style = r"boxplot/every median/.style={draw=white, line width=0.9pt}, " if fill == "bestfill" else ""
    return (rf"\addplot[boxedge, fill={fill}, {median_style}boxplot prepared={{draw position={position}, box extend=0.6, lower whisker={low}, "
            rf"lower quartile={q1}, median={median}, upper quartile={q3}, upper whisker={high}, average={mean}}}] coordinates {{}};")


def box_plot(results, short, word, stem):
    """One figure's plot (its environment, caption and label are in fig_boxplot_figures.tex): the scenarios without seasons side by side,
    a row per variable"""
    lines = ["% Needs: \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots,statistics} \\pgfplotsset{compat=1.17}", *FIGURE_COLOURS,
             r"\begin{tikzpicture}",
             r"\begin{groupplot}[group style={group size=3 by %d, horizontal sep=1.1cm, vertical sep=1.6cm}," % (1 if stem is None else 2),
             r"  width=0.36\textwidth, height=4.6cm, xmin=0.4, xmax=5.6, xtick={1,...,5},",
             r"  xticklabel style={font=\scriptsize, rotate=40, anchor=north east},",
             r"  yticklabel style={font=\scriptsize}, ylabel style={font=\small},",
             r"  title style={font=\small}, scaled y ticks=true, every axis plot/.append style={solid},",
             r"  enlarge y limits={upper, value=0.15}, clip=false,", r"  boxplot/draw direction=y,",
             r"  boxplot/every average/.style={/tikz/mark=diamond*, /tikz/mark size=1.8pt,",
             r"    /tikz/mark options={fill=white, draw=black, solid, line width=0.4pt}}]"]
    rows = [(M6, "M\\fsub5 (share of episodes)")] if stem is None else [(f"{stem}_days_left", WELLBEING), (f"{stem}_berries", BERRIES)]
    table = results.principles
    for row, (metric, label) in enumerate(rows):
        for column, (condition, name) in enumerate(NO_SEASONS):
            cells = table[(table["test_condition"] == condition) & (table["metric"] == metric)].set_index("column")["mean"]
            best, tied = tied_with_best(cells.reindex(PRIENE_AND_PRINCIPLES).to_dict(), condition, metric, results)
            options = [r"xticklabels={%s}" % ",".join(SHORT[s] for s in PRIENE_AND_PRINCIPLES)]
            if row == 0:
                options.append(rf"title={{{name.split(',')[0]} (PriENE: {results.priene(condition)})}}")
            if column == 0:
                options.append(rf"ylabel={{{label}}}")
            if stem is None:
                options.append("ymin=0")
            lines.append(rf"\nextgroupplot[{', '.join(options)}]")
            lines += [_plot(results, condition, metric, position, society, best, tied) for position, society in enumerate(PRIENE_AND_PRINCIPLES, start=1)]
    #which metric the figure shows, centred above the middle column's titles
    return "\n".join(lines + [r"\end{groupplot}", r"\node[anchor=south, font=\bfseries] at ([yshift=0.75cm]group c2r1.north) "
                              rf"{{M\fsub{short[1]} ({word})}};", r"\end{tikzpicture}", ""])


def box_plot_caption(short, word, stem, days):
    if stem is None:
        what = f"M\\fsub5 ({word}): the share of episodes in which all four agents survive to day {days}, pooled over the five training seeds"
    else:
        what = (f"M\\fsub{short[1]} ({word}) of {WELLBEING} (top) and {BERRIES} (bottom) in each test episode (five training seeds pooled). "
                "Box: quartiles and median; whiskers: the furthest episode within 1.5 IQR (outlying episodes not drawn); diamond: the mean"
                + ("; lower is better" if short == "M1" else ""))
    return (f"\\method{{}} against the individual principles, scenarios without seasons. {what}. "
            "Dark blue: the best mean. Light blue: not significantly different from the best "
            f"(run means; Holm-corrected $p \\geq {ALPHA}$ over the 10 pairs of societies shown). "
            "Self-int.: self-interested; util.: utilitarian; egal.: egalitarian.")


def write_box_plots(results, out):
    figures = []
    for short, word, stem in FIGURES:
        name = short.lower()
        _write(out, f"fig_boxplot_{name}.tex", box_plot(results, short, word, stem))
        figures += [r"\begin{figure}[tbp]", r"\centering", rf"\input{{fig_boxplot_{name}}}",
                    rf"\caption{{{box_plot_caption(short, word, stem, results.days)}}}", rf"\label{{fig:boxplot_{name}}}", r"\end{figure}", ""]
    _write(out, "fig_boxplot_figures.tex", "\n".join(figures))


# ── the variance analysis ───────────────────────────────────────

def anova(results):
    """The split-plot analysis of variance of across_conditions.csv (statistics.across_conditions) on TABLE_SCENARIOS' run means only, one row
    per metric and effect: F, its uncorrected df, the Greenhouse-Geisser epsilon, and p, from the df times epsilon (1 for society)"""
    metrics = list(PAPER_NAMES)
    means = results.run_means
    means = means[means["test_condition"].isin([condition for condition, _ in TABLE_SCENARIOS]) & means["metric"].isin(metrics)]
    table = across_conditions(means, AGGREGATIONS)
    if table["note"].notna().any():
        raise ValueError(f"the variance analysis can't be made: {'; '.join(table['metric'] + ': ' + table['note'].fillna(''))}")
    for df in ["df_effect", "df_error"]:
        table[df] = (table[df] / table["epsilon"]).round().astype(int)
    order = [(metric, effect) for _, rows in GROUPS for metric, _, _ in rows for effect, _ in ANOVA_EFFECTS]
    table = table.set_index(["metric", "effect"]).loc[order].reset_index()
    table.insert(1, "paper_metric", table["metric"].map(PAPER_NAMES))
    return table[["metric", "paper_metric", "effect", "F", "df_effect", "df_error", "epsilon", "p"]]


def _f_value(value):
    return "--" if pd.isna(value) else f"{value:.1f}" if value >= 100 else f"{value:.2f}"


def anova_table(table, days):
    """anova's LaTeX: a row per metric and variable; F and p of each effect, and epsilon of the interactions (condition's is the same as
    society x condition's: both are tested within runs of the same societies)"""
    with_epsilon = {effect: ":" in effect for effect, _ in ANOVA_EFFECTS}
    tops, rules, heads, at = [], [], [], 3
    for effect, name in ANOVA_EFFECTS:
        width = 2 + with_epsilon[effect]
        df = table[table["effect"] == effect].iloc[0]
        tops.append(rf"\multicolumn{{{width}}}{{c}}{{\shortstack{{{name}\\$F({df['df_effect']},{df['df_error']})$}}}}")
        rules.append(rf"\cmidrule(lr){{{at}-{at + width - 1}}}")
        heads += ["$F$", "$p$"] + [r"$\epsilon$"] * with_epsilon[effect]
        at += width
    caption = (f"Split-plot analysis of variance over the {len(TABLE_SCENARIOS)} scenarios (allotment, capabilities and colours, each without and with "
               "seasons), on run means (one per training run and scenario). Society (eight societies, with the five training seeds as blocks) is "
               "tested against the variation between runs; scenario and the interactions against the variation within runs. Aggregation $\\times$ "
               "scenario is from the same analysis of the four aggregation methods only. $\\epsilon$: Greenhouse--Geisser epsilon (for scenario, that of "
               "society $\\times$ scenario); the $p$-values of effects involving scenario are from degrees of freedom multiplied by it, and those in the "
               f"headings are uncorrected. \\textbf{{Bold}}: $p < {ALPHA}$. M\\fsub5 (robustness) is the share of episodes in which all four agents "
               f"survive to day {days}.")
    lines = [r"% Needs: \usepackage{booktabs,multirow,graphicx}", r"\begin{table}[tbp]", r"\centering", rf"\caption{{{caption}}}\label{{tab:anova}}",
             r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{%", rf"\begin{{tabular}}{{ll{'r' * len(heads)}}}", r"\toprule",
             " & & " + " & ".join(tops) + r" \\", " ".join(rules), "Metric & Variable & " + " & ".join(heads) + r" \\", r"\midrule"]
    values = table.set_index(["metric", "effect"])
    for metric, _, cells, end in _metric_rows(lines):
        for effect, _ in ANOVA_EFFECTS:
            row = values.loc[(metric, effect)]
            cells += [_f_value(row["F"]), _p_value(row["p"])] + [f"{row['epsilon']:.2f}"] * with_epsilon[effect]
        lines.append(" & ".join(cells) + end)
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])


# ── how PriENE's aggregation is chosen ──────────────────────────

def voting_results(results):
    """One row per condition, and all of them: the aggregation chosen as PriENE (chosen; selection.csv), whether it took a tie-break, the
    Condorcet winner, and each aggregation's Borda points, Copeland score and ballots above each other. The ballots are selection.csv's
    ranks, one per metric"""
    rows = []
    for condition, name in SCENARIOS + [(ALL_CONDITIONS, "All conditions")]:
        table = results.selection[results.selection["test_condition"] == condition].set_index("aggregation").reindex(AGGREGATIONS)
        ballots = table[[c for c in table.columns if c.startswith("rank_")]].T
        points, pairwise = voting.borda(ballots)["borda_total"], voting.pairwise_matrix(ballots)
        score = voting.copeland(pairwise)
        rows.append({"test_condition": condition, "name": name, "ballots": len(ballots), "chosen": results.priene(condition),
                     "tie_break": table["tie_break"].iloc[0], "condorcet_winner": voting.condorcet_winner(pairwise) or "none",
                     **{f"borda_{a}": points[a] for a in AGGREGATIONS}, **{f"copeland_{a}": score[a] for a in AGGREGATIONS},
                     **{f"wins_{a}_{b}": pairwise.loc[a, b] for a in AGGREGATIONS for b in AGGREGATIONS if a != b}})
    return pd.DataFrame(rows)


def _tie_sentence(table):
    """What a caption says of the rows whose first place was tied"""
    tied = list(table[table["tie_break"] != "none"]["name"])
    if not tied:
        return ""
    return (f" A tie for first place ({_listed([name[0].lower() + name[1:] for name in tied])}) is broken by ranking the tied methods among "
            "themselves, then by their total standardised advantage over the metrics.")


def _ballots(days):
    """The ballots, for the captions: the paper's M1-M5"""
    return (rf"M\fsub1--M\fsub4 of {WELLBEING}, M\fsub1--M\fsub4 of {BERRIES}, and M\fsub5 (robustness), the share of episodes in which all four agents "
            f"survive to day {days}")


def borda_table(table, days):
    places = ["1st", "2nd", "3rd", "4th"]
    lines = [r"% Needs: \usepackage{booktabs}", r"\begin{table}[tbp]", r"\centering",
             r"\caption{Choosing PriENE's aggregation method by Borda count. "
             rf"Each of {table['ballots'].iloc[0]} metrics is one ballot ({_ballots(days)}), ranking the four aggregation "
             "methods by their mean over all test episodes of the five training seeds; a method gets 3, 2, 1 or 0 points for ranking first to last "
             "(ties share points). The table gives each method's Borda points (higher is better), in order. The method with the most points (bold) "
             "is PriENE in that scenario. In all conditions, each method's metric means are averaged over the scenarios before voting."
             + _tie_sentence(table) + "}",
             r"\label{tab:borda}", r"\begin{tabular}{lllll}", r"\toprule", "Scenario & " + " & ".join(places) + r" \\", r"\midrule"]
    for row in table.to_dict("records"):
        if row["test_condition"] == ALL_CONDITIONS:
            lines.append(r"\midrule")
        order = sorted(AGGREGATIONS, key=lambda a: (-row[f"borda_{a}"], a != row["chosen"]))
        cells = [f"{a} ({row[f'borda_{a}']:g})" for a in order]
        lines.append(" & ".join([row["name"]] + [rf"\textbf{{{c}}}" if a == row["chosen"] else c for a, c in zip(order, cells)]) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def condorcet_table(table, days):
    lines = [r"% Needs: \usepackage{booktabs}", r"\begin{table}[tbp]", r"\centering",
             r"\caption{Choosing PriENE's aggregation method by Condorcet's method, compared with the Borda count "
             rf"(Table~\ref{{tab:borda}}). Both use the same {table['ballots'].iloc[0]} ballots per scenario, one per metric ({_ballots(days)}), "
             r"each ranking the four aggregation methods by their mean over all test "
             r"episodes of the five training seeds. An aggregation beats another if it is ranked above it on more ballots; the "
             r"Condorcet winner beats every other aggregation. Copeland score: pairwise wins minus losses. "
             r"Head-to-head: the number of ballots on which the Condorcet winner is ranked above--below each other "
             r"aggregation. In all conditions, each aggregation's metric means are averaged over the scenarios before voting."
             + _tie_sentence(table) + "}",
             r"\label{tab:condorcet}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lllrrrrl}", r"\toprule",
             r" & & & \multicolumn{4}{c}{Copeland score} & \\", r"\cmidrule(lr){4-7}",
             "Scenario & Condorcet winner & Head-to-head & " + " & ".join(SHORT[a] for a in AGGREGATIONS) + r" & Borda winner \\", r"\midrule"]
    for row in table.to_dict("records"):
        if row["test_condition"] == ALL_CONDITIONS:
            lines.append(r"\midrule")
        winner = row["condorcet_winner"]
        against = "--" if winner == "none" else ", ".join(f"{SHORT[o]} {row[f'wins_{winner}_{o}']}--{row[f'wins_{o}_{winner}']}"
                                                          for o in AGGREGATIONS if o != winner)
        scores = " & ".join(f"${score:+d}$" if score else "$0$" for score in (row[f"copeland_{a}"] for a in AGGREGATIONS))
        lines.append(f"{row['name']} & \\textbf{{{winner}}} & {against} & {scores} & {row['chosen']} \\\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


# ── everything ──────────────────────────────────────────────────

def _write(out, name, text):
    with open(os.path.join(out, name), "w") as file:
        file.write(text)


def write(path, analysis=None, out=None, log=print):
    """Every table and figure, from an analysis's folder (default: the experiment's analysis_2/), into out (default FOLDER in it)"""
    folder = experiment_folder(path)
    source = os.path.join(analysis or analysis_folder(folder), EPISODE_FOLDER)
    out = out or os.path.join(source, FOLDER)
    results = Results(source)
    missing = [condition for condition, _ in SCENARIOS if condition not in set(results.selection["test_condition"])]
    if missing:
        raise ValueError(f"the paper's scenarios {missing} aren't in {source}: these tables are harvest_final's")
    os.makedirs(out, exist_ok=True)
    write_comparison_tables(results, out)
    write_box_plots(results, out)
    votes = voting_results(results)
    votes.to_csv(os.path.join(out, "voting_results.csv"), index=False)
    _write(out, "table_borda.tex", borda_table(votes, results.days))
    _write(out, "table_condorcet.tex", condorcet_table(votes, results.days))
    variance = anova(results)
    variance.to_csv(os.path.join(out, "table_anova.csv"), index=False)
    _write(out, "table_anova.tex", anova_table(variance, results.days))
    record = provenance(out, {"experiment": path, "analysis": source, "out": out}, checksums(results.paths, folder))
    record["outputs"].pop(PROVENANCE, None)
    _write(out, PROVENANCE, json.dumps(record, indent=2))
    log(f"the paper's tables and figures written to {out}")
    return votes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment's folder or its experiment file")
    parser.add_argument("--analysis", help="The main analysis's folder to read (default <experiment folder>/analysis/analysis_2)")
    parser.add_argument("--out", help=f"Where to write (default <analysis>/{EPISODE_FOLDER}/{FOLDER})")
    args = parser.parse_args()
    write(args.experiment, args.analysis, args.out)


if __name__ == "__main__":
    main()
