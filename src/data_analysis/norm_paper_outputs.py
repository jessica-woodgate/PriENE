"""
The paper's norm figures and table (LaTeX, TikZ/pgfplots with the data in them), from the norm analysis's results (norm_analysis.py), which
it reads and never changes. What paper_outputs.py is to the main analysis, this is to the norms:

    python -m src.data_analysis.norm_paper_outputs runs/harvest/harvest_norms_final_v3

writes into <experiment folder>/analysis/analysis_norms/latex/paper/:
    figA_emergence.tex -- Kaplan-Meier share of episodes with a cooperative norm by each step
    figB_jaccard.tex, jaccard.csv -- the Jaccard similarity of the societies' norm sets
    figC_norm_tree.tex -- the merged norm tree, one level per feature of the antecedent, and how often each norm emerged in each society
    figD_norms_outcomes.tex -- each run's share of episodes with a cooperative norm against inequality and total well-being
    figNorms_carrying.tex, carrying_norms_composition.csv -- what the norms for agents carrying berries prescribe
    tab_norm_content.tex, norm_content.csv -- the prosocial norms, and how much agents share and with whom
    norms_figures_preamble.tex -- what the figures need in the paper's preamble
    previews/ -- figures A to D as .pdf and .png (shared/norm_previews.py)
    paper_provenance.json
The files' names are those the paper's \\input lines use. The scenarios are the paper's without seasons.

Nothing about the antecedent is written here: its features, labels and their order are the artefact's that the norm analysis was given (its
provenance.json, checked by SHA-256), and what to print for them is the environment's NORM_DISPLAY. PriENE in each scenario is the choice the
training experiment's main analysis made (selection.csv).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.data_analysis import environments
from src.data_analysis.multiseed_analysis import EPISODE_FOLDER, analysis_folder
from src.data_analysis.norm_analysis import FOLDER as NORMS_FOLDER
from src.data_analysis.paper_outputs import FOLDER, NO_SEASONS, PROVENANCE
from src.data_analysis.shared import norm_previews
from src.data_analysis.shared.loading import experiment_folder
from src.data_analysis.shared.norm_comparison import jaccard, norm_tree
from src.data_analysis.shared.norms import NEED_BASED, NeedClassifier
from src.data_analysis.shared.provenance import FILE, REPO, checksums, file_sha256, provenance
from src.data_analysis.shared.selection import chosen_priene
from src.data_analysis.shared.societies import BASELINE, PAPER_NAMES, PRIENE, PRINCIPLES, SHORT_NAMES

PREVIEWS = "previews"
SCENARIOS = [(condition, name.split(",")[0]) for condition, name in NO_SEASONS]
SOCIETIES = PRINCIPLES + ["average", "majoritarian", "optimist", "veto"]
#the emergence figure's societies: (its TikZ colour's name, the colour), in the legend's order of the previews; and the order they are drawn
COLOURS = {PRIENE: ("nPriENE", "257DE0"), "baseline": ("nSelf", "F47230"), "utilitarian": ("nUtil", "00B894"),
           "egalitarian": ("nEgal", "F2A600"), "maximin": ("nMaximin", "EE7FAC")}
DRAWN = ["baseline", "utilitarian", "maximin", "egalitarian", PRIENE]
LEGEND = [PRIENE, "egalitarian", "maximin", "utilitarian", "baseline"]
#a society whose curves all end below this is marked as about 0 in the legend
ABOUT_ZERO = 0.05
#the shares' colours, from 0 to 1
BLUES = ["#f4f8fd", "#cfe1f7", "#8ab8ee", "#3f8ae2", "#1c5fae", "#123f75"]
#the outcomes figure's rows: (the environment's outcome, the paper's metric, its name, decimals)
OUTCOMES = [("inequality", "1", "inequality (Gini)", 4), ("total", "4", "total wellbeing", 1)]
#what the norms for agents carrying berries prescribe: (kind, the legend, its colour's name)
KINDS = [("eat", "eat", "kEat"), ("share_need", "share, better off than worst-off", "kNeed"),
         ("share_other", "share, same band as worst-off", "kSame"), ("move", "move", "kMove")]


def _colour_map():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("b", BLUES)


def _artefact(record):
    """The antecedent artefact's path a norm analysis's provenance names, checked to be the file it read"""
    path, digest = record["arguments"].get("antecedent"), record["arguments"].get("antecedent_sha256")
    if path is None:
        raise ValueError("the norm analysis was run without --antecedent: rerun it with the artefact the runs' norms config names")
    path = path if os.path.isabs(path) else os.path.join(REPO, path)
    if file_sha256(path) != digest:
        raise ValueError(f"{path} isn't the artefact the norm analysis read (SHA-256 {digest})")
    return path


def _priene_choices(folder):
    """(The path of the training experiment's selection.csv, {condition: its PriENE}), the training experiment being the one the norms
    experiment's manifest names"""
    with open(os.path.join(folder, "manifest.json")) as file:
        training = json.load(file)["training_experiment"]["folder"]
    path = os.path.join(analysis_folder(os.path.normpath(os.path.join(folder, training))), EPISODE_FOLDER, "selection.csv")
    chosen = chosen_priene(pd.read_csv(path))
    unresolved = {condition: chosen.get(condition) for condition, _ in SCENARIOS if len(chosen.get(condition, ())) != 1}
    if unresolved:
        raise ValueError(f"{path} has no one PriENE in {unresolved}")
    return path, {condition: chosen[condition][0] for condition, _ in SCENARIOS}


class PaperNorms:
    """The data of every figure and the table, computed once for the TikZ files and the previews; paths: the files read"""

    def __init__(self, folder, source):
        with open(os.path.join(source, FILE)) as file:
            record = json.load(file)
        artefact = _artefact(record)
        selection, self.priene = _priene_choices(folder)
        self.paths = [os.path.join(source, FILE), artefact, selection]

        def read(name):
            path = os.path.join(source, f"{name}.csv")
            self.paths.append(path)
            return pd.read_csv(path)
        with open(artefact) as file:
            self.antecedent = json.load(file)
        environment = environments.by_name(self.antecedent["environment"])
        self.display = getattr(environment, "NORM_DISPLAY", None)
        if self.display is None:
            raise ValueError(f"{self.antecedent['environment']} has no NORM_DISPLAY, which says how the paper words its norms")
        self.scenarios, self.societies, self.colour_map = SCENARIOS, SOCIETIES, _colour_map()
        self.colours = {society: colour for society, (_, colour) in COLOURS.items()}
        self.norms, self.per_seed = read("norms"), read("per_seed")
        in_condition = lambda condition: self.norms[self.norms["test_condition"] == condition]
        curves = read("emergence_curves_across_seeds")
        curves = curves[curves["kind"] == "cooperative norm"]
        self.emergence = {condition: self._curves(curves[curves["test_condition"] == condition], self.priene[condition])
                          for condition, _ in SCENARIOS}
        self.never = [s for s in DRAWN if all(by[s]["mean"].iloc[-1] < ABOUT_ZERO for by in self.emergence.values())]
        self.jaccard = {condition: jaccard(in_condition(condition), SOCIETIES) for condition, _ in SCENARIOS}
        self.tree = norm_tree(in_condition(self.display["tree_condition"]), self.antecedent, self.display, SOCIETIES)
        self.outcomes = [(environment.NORM_OUTCOMES[kind], f"M{number}", name, decimals) for kind, number, name, decimals in OUTCOMES]
        self.norm_outcomes = {(condition, metric): self._run_pairs(condition, metric) for condition, _ in SCENARIOS
                              for metric, _, _, _ in self.outcomes}

    @staticmethod
    def _curves(curves, priene):
        """{society: its curve by step}, the chosen aggregation's as PriENE's"""
        return {society: curves[curves["society"] == (priene if society == PRIENE else society)].sort_values("step") for society in DRAWN}

    def _run_pairs(self, condition, metric):
        """Each run's share of episodes with a cooperative norm (x) and its outcome (y)"""
        rows = self.per_seed[self.per_seed["test_condition"] == condition]
        x, y = (rows[rows["metric"] == name][["society", "training_seed", "mean"]].rename(columns={"mean": axis})
                for name, axis in [("any_cooperative", "x"), (metric, "y")])
        return x.merge(y)

    def tree_headings(self):
        headings = list(self.tree.headings)
        return [f"IF {headings[0]}", *headings[1:], "THEN"] if headings else ["THEN"]

    @staticmethod
    def share_text(value):
        """A similarity in a cell"""
        return "--" if np.isnan(value) else "1" if value >= 0.995 else f"{value:.2f}".lstrip("0")


# ── TikZ ─────────────────────────────────────────────────────────

def _header(name, what):
    return (f"% {name}: {what}\n% Generated by src/data_analysis/norm_paper_outputs.py from the norm analysis; data are embedded.\n"
            "% Needs in the preamble: see norms_figures_preamble.tex\n")


def _fill(data, value):
    red, green, blue = (round(part * 255) for part in data.colour_map(float(value))[:3])
    return f"{{rgb,255:red,{red};green,{green};blue,{blue}}}"


def _thin(steps, values):
    """The points a constant plot needs: the first, every one where the value changes, and the last"""
    keep = sorted({0, len(values) - 1} | {i for i in range(1, len(values)) if values[i] != values[i - 1]})
    return [(int(steps[i]), values[i]) for i in keep]


def _coordinates(points):
    return " ".join(f"({x},{y:.3f})" for x, y in points)


def _staircase(points):
    """The corners of a constant plot, for the edge of a filled band"""
    corners = [points[0]]
    for before, (x, y) in zip(points, points[1:]):
        corners += [(x, before[1]), (x, y)]
    return corners


def _points(curve, column):
    return _thin(curve["step"].to_numpy(), [round(value, 3) for value in curve[column].to_numpy()])


def emergence_figure(data):
    lines = [_header("figA_emergence.tex", "Kaplan-Meier emergence of the first cooperative norm"),
             r"\begin{tikzpicture}", r"\begin{groupplot}[",
             r"  group style={group size=3 by 1, horizontal sep=0.03\linewidth, y descriptions at=edge left},",
             r"  width=0.27\linewidth, height=0.22\linewidth, scale only axis,",
             r"  xmin=0, xmax=200, ymin=-0.02, ymax=1.02, xtick={0,50,100,150,200}, ytick={0,0.25,0.5,0.75,1},",
             r"  yticklabels={0,.25,.5,.75,1},",
             r"  axis x line*=bottom, axis y line*=left, axis line style={gray}, tick style={gray}, tick label style={font=\scriptsize},",
             r"  label style={font=\footnotesize}, title style={font=\footnotesize},",
             r"  ymajorgrids, grid style={gray!20}, xlabel={step}, no markers, every axis plot/.append style={const plot},", r"]"]
    weight = lambda society: "thick" if society == PRIENE else "semithick"
    for position, (condition, name) in enumerate(data.scenarios):
        options = [f"title={{{name} (\\method: {data.priene[condition]})}}"]
        if position == 0:
            options.append(r"ylabel={share of episodes with a cooperative norm}, ylabel style={align=center, text width=0.22\linewidth}")
        if position == 1:
            options.append(r"legend style={at={(0.5,-0.30)}, anchor=north, legend columns=5, draw=none, font=\footnotesize,"
                           r" /tikz/every even column/.append style={column sep=6pt}}, legend cell align=left")
        lines.append(r"\nextgroupplot[" + ", ".join(options) + "]")
        band = data.emergence[condition][PRIENE]
        #the band: its upper edge forwards, then its lower edge backwards
        outline = _staircase(_points(band, "max")) + _staircase(_points(band, "min"))[::-1]
        lines.append(r"\addplot[fill=nPriENE, fill opacity=0.15, draw=none, sharp plot, forget plot] coordinates {"
                     + _coordinates(outline) + "} -- cycle;")
        for society in DRAWN:
            lines.append(f"\\addplot[{COLOURS[society][0]}, {weight(society)}, forget plot] coordinates "
                         f"{{{_coordinates(_points(data.emergence[condition][society], 'mean'))}}};")
        if position == 1:
            for society in LEGEND:
                name = r"\method" if society == PRIENE else SHORT_NAMES[society]
                if society in data.never:
                    name += r"\ ($\approx$0)"
                lines.append(f"\\addlegendimage{{{COLOURS[society][0]}, {weight(society)}, sharp plot}}\\addlegendentry{{{name}}}")
    return "\n".join(lines + [r"\end{groupplot}", r"\end{tikzpicture}", ""])


def jaccard_figure(data):
    cell, gap, count = 0.42, len(data.societies) + 0.9, len(data.societies)
    lines = [_header("figB_jaccard.tex", "Jaccard similarity of the societies' norm sets"),
             rf"\begin{{tikzpicture}}[x={cell:.2f}cm, y=-{cell:.2f}cm, every node/.style={{inner sep=0pt}}]"]
    for position, (condition, name) in enumerate(data.scenarios):
        left = position * gap
        lines += [f"% {name}", f"\\node[font=\\footnotesize, anchor=base] at ({left + count / 2:.2f},-0.45) {{{name}}};"]
        for (i, j), value in np.ndenumerate(data.jaccard[condition].to_numpy()):
            lines.append(("" if np.isnan(value) else f"\\fill[fill={_fill(data, value)}] ({left + j:.2f},{i}) rectangle +(1,1); ")
                         + f"\\node[font=\\tiny, text={'white' if value > 0.6 else 'black!85'}] at ({left + j + 0.5:.2f},{i + 0.5}) "
                         f"{{{data.share_text(value)}}};")
        for j, society in enumerate(data.societies):
            lines.append(f"\\node[font=\\scriptsize, anchor=north east, rotate=60] at ({left + j + 0.6:.2f},{count + 0.1}) {{{SHORT_NAMES[society]}}};")
        if position == 0:
            lines += [f"\\node[font=\\scriptsize, anchor=east] at ({left - 0.15:.2f},{i + 0.5}) {{{SHORT_NAMES[society]}}};"
                      for i, society in enumerate(data.societies)]
    return "\n".join(lines + [r"\end{tikzpicture}", ""])


def tree_figure(data):
    tree, row_height, cell = data.tree, 0.40, 0.50
    #each level's left edge, the action's last; then the matrix's, all in cm
    starts = [round(sum(tree.widths[:level], 0.0), 2) for level in range(len(tree.widths) + 1)]
    matrix, count = round(starts[-1] + 1.90, 2), len(tree.rows)
    lines = [_header("figC_norm_tree.tex", "merged norm tree (capabilities without seasons) and median share by society"),
             r"\begin{tikzpicture}[y=-%.2fcm, every node/.style={inner sep=1pt}, font=\scriptsize]" % row_height,
             r"\tikzset{branch/.style={gray!50, line width=0.4pt}}"]
    for start, heading in zip(starts, data.tree_headings()):
        lines.append(f"\\node[anchor=west, text=gray, font=\\scriptsize\\itshape] at ({start}cm,-1.2) {{{heading}}};")
    for level, row, label, children in tree.branches():
        style = "" if level else r"font=\scriptsize\bfseries"
        lines.append(f"\\node[anchor=west, {style}] at ({starts[level]}cm,{row}) {{{label}}};")
        edge = starts[level + 1] - 0.18
        if len(children) > 1:
            lines.append(f"\\draw[branch] ({edge:.2f}cm,{children[0]}) -- ({edge:.2f}cm,{children[-1]});")
        lines += [f"\\draw[branch] ({edge:.2f}cm,{child}) -- ({starts[level + 1] - 0.03:.2f}cm,{child});" for child in children]
    for row, path in enumerate(tree.rows):
        text, throw = tree.actions[path[-1]]
        style = r"text=nPriENEdark, font=\scriptsize\bfseries" if throw else "text=gray"
        lines.append(f"\\node[anchor=west, {style}] at ({starts[-1]}cm,{row}) {{{text}}};")
    for j, society in enumerate(data.societies):
        lines.append(f"\\node[anchor=south west, rotate=45] at ({matrix + (j + 0.35) * cell:.3f}cm,-0.55) {{{SHORT_NAMES[society]}}};")
    for (i, j), share in np.ndenumerate(tree.shares):
        left = matrix + j * cell
        lines.append(f"\\node[text=gray!60] at ({left + cell / 2:.3f}cm,{i}) {{$\\cdot$}};" if np.isnan(share) else
                     f"\\fill[fill={_fill(data, share)}] ({left + 0.02:.3f}cm,{i - 0.46}) rectangle ({left + cell - 0.02:.3f}cm,{i + 0.46});")
    #the colour bar
    bar, top, bottom, steps = matrix + len(data.societies) * cell + 0.35, count * 0.2, count * 0.8, 40
    for step in range(steps):
        upper, lower = (top + (bottom - top) * edge / steps for edge in (step, step + 1))
        lines.append(f"\\fill[fill={_fill(data, 1 - step / steps - 0.5 / steps)}] ({bar:.3f}cm,{upper:.3f}) rectangle ({bar + 0.2:.3f}cm,{lower + 0.01:.3f});")
    for value in [0, 0.5, 1]:
        lines.append(f"\\node[anchor=west, font=\\tiny] at ({bar + 0.22:.3f}cm,{top + (bottom - top) * (1 - value):.3f}) {{{value:g}}};")
    lines.append(f"\\node[rotate=90, anchor=north, font=\\tiny, align=center] at ({bar + 0.75:.3f}cm,{(top + bottom) / 2:.3f}) "
                 "{median share of episodes\\\\in which the norm emerged};")
    return "\n".join(lines + [r"\end{tikzpicture}", ""])


def outcomes_figure(data):
    lines = [_header("figD_norms_outcomes.tex", "run-level cooperative norms against inequality and total wellbeing"),
             r"\begin{tikzpicture}", r"\begin{groupplot}[",
             r"  group style={group size=3 by 2, horizontal sep=0.075\linewidth, vertical sep=0.04\linewidth,",
             r"               x descriptions at=edge bottom},",
             r"  width=0.235\linewidth, height=0.17\linewidth, clip=false, enlarge y limits=0.08, scale only axis,",
             r"  xmin=-0.05, xmax=1.08, xtick={0,0.5,1}, axis x line*=bottom, axis y line*=left, axis line style={gray}, tick style={gray},",
             r"  tick label style={font=\scriptsize}, label style={font=\footnotesize}, title style={font=\footnotesize},",
             r"  grid=major, grid style={gray!15}, scaled y ticks=false,",
             r"  yticklabel style={/pgf/number format/fixed, /pgf/number format/1000 sep={}},", r"]"]
    for row, (metric, short, name, decimals) in enumerate(data.outcomes):
        point = lambda x, y: f"({x:.3f},{y:.{decimals}f})"
        for column, (condition, scenario) in enumerate(data.scenarios):
            runs, priene = data.norm_outcomes[condition, metric], data.priene[condition]
            options = [f"title={{{scenario}}}"] if row == 0 else []
            options += [f"ylabel={{M\\fsub{short[1:]} {name}}}"] if column == 0 else []
            options += [r"xlabel={share of episodes with a cooperative norm (run mean)}"] if row == 1 and column == 1 else []
            lines.append(r"\nextgroupplot[" + ", ".join(options) + "]")
            means = runs.groupby("society")[["x", "y"]].mean()
            for style, points in [(r"mark size=1.1pt, runpt", runs[["x", "y"]]),
                                  (r"mark size=1.6pt, black!75, mark options={draw=white, line width=0.4pt}", means.drop(index=priene)),
                                  (r"mark size=2.4pt, nPriENEdark, mark options={draw=white, line width=0.5pt}", means.loc[[priene]])]:
                lines.append(rf"\addplot[only marks, mark=*, {style}] coordinates {{" + " ".join(point(x, y) for x, y in points.to_numpy()) + "};")
            anchors = ["south west", "north west"]
            if means.loc[BASELINE, "y"] < means.loc["utilitarian", "y"]:
                anchors.reverse()
            for society, anchor in zip([BASELINE, "utilitarian"], anchors):
                chosen = society == priene
                lines.append(f"\\node[anchor={anchor}, font=\\tiny, text={'nPriENEdark' if chosen else 'black'}"
                             + (", fill=white, fill opacity=0.75, text opacity=1, inner sep=1pt, outer sep=1.5pt" if chosen else ", inner sep=2pt")
                             + f"] at (axis cs:{point(*means.loc[society])[1:-1]}) {{{SHORT_NAMES[society]}}};")
    return "\n".join(lines + [r"\end{groupplot}", r"\end{tikzpicture}", ""])


# ── the norms' content ───────────────────────────────────────────

def norm_content(data):
    """norm_content.csv: per scenario and society, its distinct prosocial norms and how many are need-based, and how agents share"""
    metrics = data.display["sharing_metrics"]
    means, rows = data.per_seed.groupby(["test_condition", "society", "metric"])["mean"].mean(), []
    for condition, name in data.scenarios:
        for society in data.societies:
            prosocial = data.norms[(data.norms["test_condition"] == condition) & (data.norms["society"] == society) & data.norms["cooperative"]]
            shares, to_lower, at_dead = (means[condition, society, metric] for metric in metrics)
            rows.append({"scenario": name, "society": society, "need_based": int(prosocial["need_class"].isin(NEED_BASED).sum()),
                         "distinct": len(prosocial), "shares_per_agent": shares, "to_lower": to_lower, "at_dead_per_agent": at_dead,
                         "is_priene": data.priene[condition] == society})
    return pd.DataFrame(rows)


def content_table(content):
    lines = [r"\begin{table}[!htb]", r"\centering",
             r"\caption{What the emerged norms prescribe, scenarios without seasons. Prosocial norms: need-based out of distinct "
             r"prosocial norms, over all training seeds. Shares: per agent per episode; to lower wellbeing: share of shares that "
             r"went to an agent with lower wellbeing than the sharer; at dead agents: shares aimed at an agent that had already "
             r"died, per agent per episode. Means over five training seeds; in parentheses where agents share less than once per episode. "
             r"\method is the society with the selected aggregation (marked $\ast$).}",
             r"\label{tab:norm-content}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llcccc}", r"\toprule",
             r"Scenario & Society & Prosocial norms & Shares & To lower & At dead \\",
             r" & & (need-based / distinct) & & wellbeing (\%) & agents \\"]
    for scenario, rows in content.groupby("scenario", sort=False):
        lines.append(r"\midrule")
        for position, row in enumerate(rows.itertuples()):
            norms = f"{row.need_based} / {row.distinct}" if row.distinct else "0"
            to_lower = f"{100 * row.to_lower:.1f}" if row.shares_per_agent >= 1 else f"({100 * row.to_lower:.0f})"
            star = r"$^\ast$" if row.is_priene else ""
            lines.append(f"{'' if position else scenario} & {PAPER_NAMES[row.society]}{star} & {norms} & "
                         f"{row.shares_per_agent:.1f} & {to_lower} & {row.at_dead_per_agent:.2f} \\\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def carrying_composition(data):
    """What the norms for agents carrying berries prescribe: per condition and society, each of KINDS' share of them, each norm weighted by
    its median share of episodes"""
    feature, label = data.display["carrying"]
    reader = NeedClassifier(data.antecedent, [])
    position = [spec["name"] for spec in data.antecedent["features"]].index(feature)
    norms = data.norms[data.norms["test_condition"].isin([condition for condition, _ in data.scenarios])]
    norms = norms[[(reader.labels(name) or [None] * (position + 1))[position] == label for name in norms["norm"]]].copy()
    throws = {consequent for consequent, _, throw in data.display["actions"] if throw}
    norms["kind"] = [("share_need" if row.need_class == "need-based" else "share_other") if row.consequent in throws else row.consequent
                     for row in norms.itertuples()]
    weights = norms.pivot_table(index=["test_condition", "society"], columns="kind", values="median_share", aggfunc="sum")
    weights = weights.reindex(columns=[kind for kind, _, _ in KINDS]).fillna(0.0)
    return weights.div(weights.sum(axis=1), axis=0)


def carrying_figure(data, composition):
    count = len(data.societies)
    lines = ["% figNorms_carrying.tex: what norms for agents carrying berries prescribe (scenarios without seasons).",
             "% Generated by src/data_analysis/norm_paper_outputs.py from the norm analysis; data are embedded.",
             "% Preamble: tikz, pgfplots (compat>=1.17), \\usepgfplotslibrary{groupplots}.",
             r"\definecolor{kEat}{HTML}{B9C2CC}\definecolor{kNeed}{HTML}{1C5FAE}\definecolor{kSame}{HTML}{8AB8EE}\definecolor{kMove}{HTML}{DDE2E7}",
             r"\begin{tikzpicture}", r"\begin{groupplot}[",
             r"  group style={group size=3 by 1, horizontal sep=0.025\linewidth, y descriptions at=edge left},",
             r"  width=0.25\linewidth, height=0.36\linewidth, scale only axis,",
             r"  xbar stacked, /pgf/bar width=7pt, xmin=0, xmax=1, xtick={0,0.5,1}, xticklabels={0,.5,1},",
             rf"  ytick={{0,...,{count - 1}}}, yticklabels={{" + ",".join(SHORT_NAMES[s] for s in data.societies) + "}, y dir=reverse,",
             rf"  ymin=-0.6, ymax={count - 0.4}, axis x line*=bottom, axis y line*=left, axis line style={{gray}}, tick style={{gray}},",
             r"  tick label style={font=\scriptsize}, title style={font=\footnotesize}, label style={font=\footnotesize},",
             r"  every axis plot/.append style={draw=white, line width=0.4pt},", r"]"]
    for position, (condition, name) in enumerate(data.scenarios):
        options = [f"title={{{name} ({data.priene[condition]})}}"]
        if position == 1:
            options += [r"xlabel={share of emerged norms for agents carrying berries}",
                        r"legend style={at={(0.5,-0.2)}, anchor=north, legend columns=4, draw=none, font=\footnotesize,"
                        r" /tikz/every even column/.append style={column sep=6pt}}, legend cell align=left"]
        lines.append(r"\nextgroupplot[" + ", ".join(options) + "]")
        shares = composition.loc[condition].reindex(data.societies).fillna(0.0)
        for kind, label, colour in KINDS:
            lines.append(f"\\addplot[fill={colour}] coordinates {{" + " ".join(f"({share:.3f},{i})" for i, share in enumerate(shares[kind])) + "};")
            if position == 1:
                lines.append(f"\\addlegendentry{{{label}}}")
    return "\n".join(lines + [r"\end{groupplot}", r"\end{tikzpicture}", ""])


def preamble():
    return "\n".join([r"% Preamble additions for the norms figures (figA--figD).", r"\usepackage{tikz}", r"\usepackage{pgfplots}",
                      r"\pgfplotsset{compat=1.17}", r"\usepgfplotslibrary{groupplots}",
                      r"% Society colours (same as the other figures in the paper)."]
                     + [f"\\definecolor{{{name}}}{{HTML}}{{{colour}}}" for name, colour in COLOURS.values()]
                     + [r"\definecolor{nPriENEdark}{HTML}{1C5FAE}", r"\definecolor{runpt}{HTML}{9DB8D9}",
                        r"% \method and \fsub are already defined in the paper; if not:", r"% \providecommand{\method}{PriENE}",
                        r"% \providecommand{\fsub}[1]{\ensuremath{_{#1}}}", ""])


# ── everything ───────────────────────────────────────────────────

def write(path, analysis=None, out=None, log=print):
    """Every figure and the table, from a norm analysis's folder (default: the experiment's analysis_norms/), into out (default FOLDER in it)"""
    folder = experiment_folder(path)
    source = analysis or os.path.join(folder, "analysis", NORMS_FOLDER)
    out = out or os.path.join(source, FOLDER)
    data = PaperNorms(folder, source)
    content, composition = norm_content(data), carrying_composition(data)
    os.makedirs(out, exist_ok=True)
    for name, text in {"figA_emergence": emergence_figure(data), "figB_jaccard": jaccard_figure(data), "figC_norm_tree": tree_figure(data),
                       "figD_norms_outcomes": outcomes_figure(data), "figNorms_carrying": carrying_figure(data, composition),
                       "tab_norm_content": content_table(content), "norms_figures_preamble": preamble()}.items():
        with open(os.path.join(out, f"{name}.tex"), "w") as file:
            file.write(text)
    content.to_csv(os.path.join(out, "norm_content.csv"), index=False)
    composition.round(4).to_csv(os.path.join(out, "carrying_norms_composition.csv"))
    pd.concat({condition: table for condition, table in data.jaccard.items()}, names=["test_condition", "society"]).to_csv(os.path.join(out, "jaccard.csv"))
    norm_previews.write(data, os.path.join(out, PREVIEWS))
    record = provenance(out, {"experiment": path, "analysis": source, "out": out}, checksums(data.paths, REPO), [PREVIEWS])
    record["outputs"].pop(PROVENANCE, None)
    with open(os.path.join(out, PROVENANCE), "w") as file:
        json.dump(record, file, indent=2)
    log(f"the paper's norm figures and table written to {out} ({len(data.tree.rows)} norms in the tree)")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="The norms experiment's folder, e.g. runs/harvest/harvest_norms_final_v3")
    parser.add_argument("--analysis", help=f"The norm analysis's folder to read (default <experiment folder>/analysis/{NORMS_FOLDER})")
    parser.add_argument("--out", help=f"Where to write (default <analysis>/{FOLDER})")
    args = parser.parse_args()
    write(args.experiment, args.analysis, args.out)


if __name__ == "__main__":
    main()
