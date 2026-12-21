"""The comparison tables: the aggregations against each other, and PriENE against the principles, as CSV, HTML and LaTeX; and Markdown tables."""
import html

import numpy as np
import pandas as pd

from src.data_analysis.environments import LOWER_IS_BETTER
from src.data_analysis.shared.plotting import direction, metric_title, value_label
from src.data_analysis.shared.societies import PRIENE
from src.data_analysis.shared.statistics import ALPHA
from src.data_analysis.shared.step_metrics import M6

FAMILY_A = "over the {pairs} pairs of aggregations"
FAMILY_B = "over all {pairs} comparisons of an aggregation with a principle"


def comparison(long, contrasts, columns, priene, metrics):
    """
    One row per condition, metric (metrics, in their order) and society of columns (names of societies; PriENE, the condition's selected
    aggregation): the mean and median of its episodes pooled over seeds; effect, PriENE's run means minus its, over the within-run sd of an
    episode (d_episode), and p_holm, from contrasts (PriENE in either place), both missing for PriENE itself; significant; better (than
    PriENE, if significant); and best, the best mean of the row's societies in the metric's direction. M6 has no median (it is 1 or 0)
    """
    pooled = long.groupby(["test_condition", "metric", "society"])["value"].agg(["mean", "median"])
    pooled.loc[pooled.index.get_level_values("metric") == M6, "median"] = np.nan
    lookup = {(r.test_condition, r.metric, *pair): (sign * r.d_episode, r.p_holm) for r in contrasts.itertuples()
              for pair, sign in [((r.society_a, r.society_b), 1), ((r.society_b, r.society_a), -1)]}
    rows = []
    for condition in sorted(long["test_condition"].unique()):
        selected = priene[condition]
        for metric in metrics:
            row = []
            for column in columns:
                society = selected if column == PRIENE else column
                mean, median = pooled.loc[(condition, metric, society)]
                effect, p = (np.nan, np.nan) if society == selected else lookup[(condition, metric, selected, society)]
                worse_if_positive = effect > 0 if metric not in LOWER_IS_BETTER else effect < 0
                row.append({"test_condition": condition, "metric": metric, "column": column, "society": society, "is_priene": society == selected,
                            "mean": mean, "median": median, "effect": effect, "p_holm": p, "significant": bool(p < ALPHA),
                            "better_than_priene": bool(p < ALPHA and not worse_if_positive)})
            means = [cell["mean"] for cell in row]
            best = min(means) if metric in LOWER_IS_BETTER else max(means)
            rows += [{**cell, "best": cell["mean"] == best} for cell in row]
    return pd.DataFrame(rows)


def wide_table(table):
    """comparison's table with a row per condition and metric, and each society's values in columns <society>_<value>"""
    values = ["society", "mean", "median", "effect", "p_holm", "significant", "best"]
    wide = table.pivot(index=["test_condition", "metric"], columns="column", values=values)
    columns = list(dict.fromkeys(table["column"]))
    wide = wide.reindex(columns=[(v, c) for c in columns for v in values if not (v == "society" and c != PRIENE)])
    wide.columns = [f"{c}_{v}" for v, c in wide.columns]
    order = pd.MultiIndex.from_frame(table[["test_condition", "metric"]].drop_duplicates())
    return wide.reindex(order).reset_index()


def footnote(priene_family, seeds):
    """The tables' note. priene_family: the pairs corrected together (FAMILY_A or FAMILY_B, with their number)"""
    return (f"Means and medians are over episodes (all {seeds} training seeds' test episodes pooled). Effect sizes and significance are over run means "
            f"(one per training run): the selected PriENE's minus the society's, divided by the within-run SD of an episode, so a positive effect "
            f"means PriENE's value is higher (for M1, where lower is better, that is worse). Significant: Holm-corrected p < {ALPHA}, "
            f"{priene_family}. The selected PriENE has no effect size against itself. M6's mean is a share of episodes, so it has no median.")


def _median_label(median):
    return "" if np.isnan(median) else value_label(median)


def table_html(table, title, note):
    """The table as a page: differences from PriENE shaded (worse than PriENE, better than PriENE), the best society's mean in bold"""
    columns = list(dict.fromkeys(table["column"]))
    style = ("body{font:13px sans-serif;color:#222;margin:24px}table{border-collapse:collapse}th,td{padding:3px 8px;text-align:right;"
             "border-bottom:1px solid #e3e3e3;white-space:nowrap}th.l,td.l{text-align:left}.f{border-left:2px solid #bbb}"
             "tr.c td{background:#f0f0f0;font-weight:bold;text-align:left;padding-top:8px}.worse{background:#cfe3fa}.better{background:#fbd9b5}"
             ".best{font-weight:bold;text-decoration:underline}p{max-width:1000px}")
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{style}</style></head><body>",
             f"<h1>{html.escape(title)}</h1><p><span class='worse'>&nbsp;Blue *&nbsp;</span> significantly worse than PriENE. "
             "<span class='better'>&nbsp;Orange *&nbsp;</span> significantly better than PriENE. <span class='best'>Bold, underlined</span>: "
             f"the best mean in the row.</p><p>{html.escape(note)}</p><table><thead><tr><th class='l' rowspan='2'>Metric</th>"]
    parts += [f"<th class='f' colspan='3'>{html.escape(c)}</th>" for c in columns]
    parts += ["</tr><tr>"] + ["<th class='f'>mean</th><th>median</th><th>effect</th>" for _ in columns] + ["</tr></thead><tbody>"]
    for condition, group in table.groupby("test_condition", sort=False):
        selected = group[group["is_priene"]]["society"].iloc[0]
        parts.append(f"<tr class='c'><td colspan='{1 + 3 * len(columns)}'>{html.escape(condition)} (PriENE: {html.escape(selected)})</td></tr>")
        for metric, cells in group.groupby("metric", sort=False):
            parts.append(f"<tr><td class='l'>{html.escape(metric_title(metric))} ({direction(metric).split()[0]})</td>")
            for cell in cells.itertuples():
                shade = ("better" if cell.better_than_priene else "worse") if cell.significant else ""
                effect = "" if np.isnan(cell.effect) else f"{cell.effect:+.2f}" + ("*" if cell.significant else "")
                parts.append(f"<td class='f {shade}'><span class='{'best' if cell.best else ''}'>{value_label(cell.mean)}</span></td>"
                             f"<td class='{shade}'>{_median_label(cell.median)}</td><td class='{shade}'>{effect}</td>")
            parts.append("</tr>")
    return "".join(parts) + "</tbody></table></body></html>\n"


def table_latex(table, condition, title, note):
    """One condition's rows in LaTeX (booktabs): * significant, bold the best mean"""
    group = table[table["test_condition"] == condition]
    columns = list(dict.fromkeys(group["column"]))
    selected = group[group["is_priene"]]["society"].iloc[0]
    rows = {}
    for cell in group.itertuples():
        mean = value_label(cell.mean)
        effect = "" if np.isnan(cell.effect) else f"{cell.effect:+.2f}" + ("*" if cell.significant else "")
        name = f"{cell.column} ({selected})" if cell.column == PRIENE else cell.column
        rows.setdefault(metric_title(cell.metric), {}).update({(name, "mean"): rf"\textbf{{{mean}}}" if cell.best else mean,
                                                                (name, "median"): _median_label(cell.median), (name, "effect"): effect})
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    escaped = condition.replace("_", r"\_")
    return frame.to_latex(escape=False, column_format="l" + "rrr" * len(columns), multicolumn_format="c",
                          caption=f"{escaped}: {title} PriENE is {selected}. * significantly different from PriENE; bold: the best mean. {note}")


def markdown_table(table, index=True):
    """A DataFrame as a markdown table (its index as the first column, if index); floats to 3 significant figures"""
    frame = table.reset_index() if index else table
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "|".join("---" for _ in frame.columns) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)
