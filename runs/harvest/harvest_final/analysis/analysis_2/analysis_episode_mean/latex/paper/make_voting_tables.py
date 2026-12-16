"""Borda and Condorcet selection of PriENE's aggregation, from analysis_2/analysis_episode_mean.

Ballots: 12 per scenario, one per metric (M1-M4 of days left, M1-M4 of berries, M1/M2/M4 of days alive,
M6 all agents survive), each ranking the four aggregations by their mean over all test episodes of
the 5 training seeds (= the mean of the run means). Borda: 3/2/1/0 points (ties share points).
Condorcet: an aggregation ranked above another on more ballots beats it; the Condorcet winner
beats every other. Copeland score: pairwise wins minus losses.
'All conditions': each aggregation's metric means averaged over the 8 scenarios, then one vote.
Usage: python make_voting_tables.py <analysis_episode_mean dir> <out dir>
"""
import sys
from itertools import combinations
from pathlib import Path
import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
AGG = ["optimist", "veto", "average", "majoritarian"]
WB = ["M1_inequality_days_left", "M2_minimum_days_left", "M3_maximum_days_left", "M4_total_days_left"]
METRICS = (WB + [m.replace("days_left", "berries") for m in WB]
           + ["M1_inequality_days_alive", "M2_minimum_days_alive", "M4_total_days_alive", "M6_all_survive"])
SCEN = [("allotment_noseasons_2groups", "Allotment, no seasons"), ("allotment_seasons25_2groups", "Allotment, seasons"),
        ("basic_noseasons", "Basic, no seasons"), ("basic_seasons25", "Basic, seasons"),
        ("capabilities_noseasons_2groups", "Capabilities, no seasons"), ("capabilities_seasons25_2groups", "Capabilities, seasons"),
        ("colours_noseasons", "Colours, no seasons"), ("colours_seasons25", "Colours, seasons")]

la = pd.read_csv(D / "table_a_aggregations_long.csv")
m = la.pivot_table(index=["test_condition", "metric"], columns="society", values="mean")[AGG]
for met in METRICS:  # all conditions: mean over the 8 scenarios
    m.loc[("all_conditions", met), :] = m.xs(met, level="metric").loc[[c for c, _ in SCEN]].mean()


def ballots(cond):
    out = []
    for met in METRICS:
        v = m.loc[(cond, met)]
        out.append((v if met.startswith("M1") else -v).rank(method="average"))  # 1 = best
    return out


rows = []
for cond, name in SCEN + [("all_conditions", "All conditions")]:
    b = ballots(cond)
    borda = {a: sum(4 - r[a] for r in b) for a in AGG}
    wins = {(x, y): int(sum(bool(r[x] < r[y]) for r in b)) for x in AGG for y in AGG if x != y}
    cope = {a: sum(int(wins[(a, o)] > wins[(o, a)]) - int(wins[(a, o)] < wins[(o, a)]) for o in AGG if o != a) for a in AGG}
    cw = [a for a in AGG if all(wins[(a, o)] > wins[(o, a)] for o in AGG if o != a)]
    bw = max(AGG, key=lambda a: borda[a])
    rows.append(dict(test_condition=cond, name=name, condorcet_winner=cw[0] if cw else "none",
                     borda_winner=bw, **{f"borda_{a}": borda[a] for a in AGG}, **{f"copeland_{a}": cope[a] for a in AGG},
                     **{f"wins_{x}_{y}": wins[(x, y)] for x in AGG for y in AGG if x != y}))
r = pd.DataFrame(rows)
r.to_csv(OUT / "voting_results.csv", index=False)

# LaTeX: Condorcet results and comparison with Borda
def cell(row, w):
    if w == "none":
        return "none"
    others = [o for o in AGG if o != w]
    return ", ".join(f"{short[o]} {int(row[f'wins_{w}_{o}'])}--{int(row[f'wins_{o}_{w}'])}" for o in others)

short = {"optimist": "opt.", "veto": "veto", "average": "avg.", "majoritarian": "maj."}
L = [r"% Needs: \usepackage{booktabs}",
     r"\begin{table}[tbp]", r"\centering",
     r"\caption{Choosing PriENE's aggregation method by Condorcet's method, compared with the Borda count "
     r"(Table~\ref{tab:borda}). Both use the same 12 ballots per scenario, one per metric (M\fsub1--M\fsub4 of "
     r"$ag\fsub{wellbeing}$ and $ag\fsub{berries}$, M\fsub1, M\fsub2 and M\fsub4 of days alive, and the share of "
     r"episodes in which all agents survive), each ranking the four aggregation methods by their mean over all test "
     r"episodes of the five training seeds. An aggregation beats another if it is ranked above it on more ballots; the "
     r"Condorcet winner beats every other aggregation. Copeland score: pairwise wins minus losses. "
     r"Head-to-head: the number of ballots on which the Condorcet winner is ranked above--below each other "
     r"aggregation. In all conditions, each aggregation's metric means are averaged "
     r"over the scenarios before voting.}",
     r"\label{tab:condorcet}",
     r"\footnotesize",
     r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{lllrrrrl}",
     r"\toprule",
     r" & & & \multicolumn{4}{c}{Copeland score} & \\",
     r"\cmidrule(lr){4-7}",
     r"Scenario & Condorcet winner & Head-to-head & opt. & veto & avg. & maj. & Borda winner \\",
     r"\midrule"]
for i, row in r.iterrows():
    if row.test_condition == "all_conditions":
        L.append(r"\midrule")
    cw = row.condorcet_winner
    head = cell(row, cw)
    cope = " & ".join(f"${int(row[f'copeland_{a}']):+d}$" for a in AGG)
    L.append(f"{row['name']} & \\textbf{{{cw}}} & {head} & {cope} & {row.borda_winner} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(OUT / "table_condorcet.tex").write_text("\n".join(L))
pd.set_option("display.width", 250)
print(r[["name", "condorcet_winner", "borda_winner"] + [f"borda_{a}" for a in AGG] + [f"copeland_{a}" for a in AGG]].to_string())
