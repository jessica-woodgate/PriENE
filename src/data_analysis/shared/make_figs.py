"""Example figures for the norms section (scenarios without seasons)."""
import sys
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

A = sys.argv[1]  # analysis folder
OUT = sys.argv[2]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.linewidth": 0.6,
                     "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333",
                     "pdf.fonttype": 42})
INK, MUTED = "#222", "#666"
CONDS = [("allotment_noseasons_2groups", "Allotment", "optimist"),
         ("capabilities_noseasons_2groups", "Capabilities", "veto"),
         ("colours_noseasons", "Colours", "veto")]
FIVE = ["PriENE", "baseline", "utilitarian", "egalitarian", "maximin"]
LABEL = {"PriENE": "PriENE", "baseline": "self-int.", "utilitarian": "util.",
         "egalitarian": "egal.", "maximin": "maximin"}
COL = {"PriENE": "#257de0", "baseline": "#f47230", "utilitarian": "#00b894",
       "egalitarian": "#f2a600", "maximin": "#ee7fac"}
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cfe1f7", "#8ab8ee", "#3f8ae2", "#1c5fae", "#123f75"])
ALL8 = ["baseline", "utilitarian", "egalitarian", "maximin", "average", "majoritarian", "optimist", "veto"]
L8 = {"baseline": "self-int.", "utilitarian": "util.", "egalitarian": "egal.", "maximin": "maximin",
      "average": "average", "majoritarian": "major.", "optimist": "optimist", "veto": "veto"}

norms = pd.read_csv(f"{A}/analysis_shared/norms.csv")
emer = pd.read_csv(f"{A}/analysis_shared/emergence_curves_across_seeds.csv")
shared = pd.read_csv(f"{A}/analysis_shared/per_seed.csv")
totals = pd.read_csv(f"{A}/analysis_agent_totals/per_seed.csv")


def soc(df, priene):
    df = df.copy()
    df.loc[df.society == priene, "society"] = "PriENE"
    return df[df.society.isin(FIVE)]


# ---- Figure A: emergence curves of the first cooperative norm ------------------
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
for ax, (c, name, pr) in zip(axes, CONDS):
    d = soc(emer[(emer.test_condition == c) & (emer.kind == "cooperative norm")], pr)
    ends = []
    for s in ["baseline", "utilitarian", "maximin", "egalitarian", "PriENE"]:
        g = d[d.society == s].sort_values("step")
        if s == "PriENE":
            ax.fill_between(g.step, g["min"], g["max"], color=COL[s], alpha=0.15, lw=0)
        ax.plot(g.step, g["mean"], color=COL[s], lw=2 if s == "PriENE" else 1.3, zorder=3 if s == "PriENE" else 2)
        ends.append((s, g["mean"].iloc[-1]))
    ax.set_title(f"{name} (PriENE: {pr})", fontsize=8, color=INK)
    ax.set_xlim(0, 200); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("step")
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
axes[0].set_ylabel("share of episodes with a\ncooperative norm (KM)")
handles = [plt.Line2D([], [], color=COL[s], lw=2 if s == "PriENE" else 1.3) for s in FIVE]
fig.legend(handles, [LABEL[s] if s not in ("baseline", "utilitarian") else LABEL[s] + " (≈0)" for s in FIVE],
           loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT}/figA_emergence.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/figA_emergence.png", dpi=110, bbox_inches="tight")

# ---- Figure B: Jaccard similarity of norm sets ----------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
for ax, (c, name, pr) in zip(axes, CONDS):
    s = {k: set(g[g.seeds >= 3].norm) for k, g in norms[norms.test_condition == c].groupby("society")}
    m = np.array([[len(s[a] & s[b]) / len(s[a] | s[b]) for b in ALL8] for a in ALL8])
    ax.imshow(m, cmap=BLUES, vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0") if m[i, j] < 1 else "1", ha="center", va="center",
                    fontsize=5.5, color="white" if m[i, j] > 0.6 else INK)
    ax.set_xticks(range(8), [L8[x] for x in ALL8], rotation=60, ha="right", fontsize=6.5)
    ax.set_yticks(range(8), [L8[x] for x in ALL8] if ax is axes[0] else [], fontsize=6.5)
    ax.set_title(name, fontsize=8, color=INK)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(f"{OUT}/figB_jaccard.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/figB_jaccard.png", dpi=110, bbox_inches="tight")

# ---- Figure C: norm tree (merged antecedents) x society matrix -----------------
c = "capabilities_noseasons_2groups"
d = norms[norms.test_condition == c].copy()
keep = d[(d.seeds >= 3) & (d.median_share >= 0.1)].norm.unique()
d = d[d.norm.isin(keep)]
short = {"distance to berry 0 (no berry path, or at a berry)": "at berry", "low distance to berry": "near",
         "medium distance to berry": "medium", "high distance to berry": "far",
         "own above min other well-being": "above", "own same as min other well-being": "same band",
         "own below min other well-being": "below", "no living others (own against min other well-being)": "no others",
         "high berries": "carrying", "low berries": "none carried"}
order1 = ["carrying", "none carried"]; order2 = ["above", "same band", "below", "no others"]
order3 = ["at berry", "near", "medium", "far"]; order4 = ["throw", "throw at dead agent", "eat", "move"]


def parse(r):
    parts = r.split(",THEN,")
    ant = parts[0].replace("IF,", "")
    toks = []
    for k in sorted(short, key=len, reverse=True):
        if k in ant:
            toks.append(short[k]); ant = ant.replace(k, "")
    b = [t for t in toks if t in order1][0]; w = [t for t in toks if t in order2][0]; dd = [t for t in toks if t in order3][0]
    return b, w, dd, parts[1]


rows = sorted({parse(r) for r in keep}, key=lambda t: (order1.index(t[0]), order2.index(t[1]), order3.index(t[2]), order4.index(t[3])))
rule_of = {parse(r): r for r in keep}
M = np.full((len(rows), 8), np.nan)
for i, t in enumerate(rows):
    for j, s in enumerate(ALL8):
        hit = d[(d.norm == rule_of[t]) & (d.society == s)]
        if len(hit): M[i, j] = hit.median_share.iloc[0]
h = 0.16 * len(rows) + 0.9
fig = plt.figure(figsize=(7.0, h))
axT = fig.add_axes([0.0, 0.08, 0.50, 0.84]); axM = fig.add_axes([0.52, 0.08, 0.40, 0.84])
n = len(rows)
axT.set_xlim(0, 4.0); axT.set_ylim(n - 0.5, -1.3); axT.axis("off")
xs = [0.05, 0.95, 1.95, 3.05]
for lvl, hdr in enumerate(["IF berries", "own vs worst-off", "distance", "THEN"]):
    axT.text(xs[lvl], -1.1, hdr, fontsize=7, color=MUTED, style="italic")
xs = [0.05, 0.95, 1.95, 3.05]
for i, t in enumerate(rows):
    for lvl in range(3):
        key = t[:lvl + 1]
        if i == 0 or rows[i - 1][:lvl + 1] != key:
            axT.text(xs[lvl], i, t[lvl], va="center", fontsize=7, color=INK, fontweight="bold" if lvl == 0 else "normal")
            span = [k for k, u in enumerate(rows) if u[:lvl + 1] == key]
            kids = [k for k in span if k == span[0] or rows[k - 1][:lvl + 2] != rows[k][:lvl + 2]]
            xl = xs[lvl + 1] - 0.12
            if len(kids) > 1:
                axT.plot([xl, xl], [kids[0], kids[-1]], color="#bbb", lw=0.6)
            for k in kids:
                axT.plot([xl, xs[lvl + 1] - 0.04], [k, k], color="#bbb", lw=0.6)
    coop = t[3].startswith("throw")
    axT.text(xs[3], i, "share" if t[3] == "throw" else ("share with dead" if coop else t[3]), va="center", fontsize=7,
             color="#1c5fae" if coop else MUTED, fontweight="bold" if coop else "normal")
axM.imshow(np.nan_to_num(M, nan=-1), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
for i in range(n):
    for j in range(8):
        if np.isnan(M[i, j]):
            axM.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="white"))
            axM.text(j, i, "·", ha="center", va="center", color="#bbb", fontsize=7)
axM.set_ylim(n - 0.5, -1.3)
for j in range(9): axM.axvline(j - 0.5, color="white", lw=1.5)
for i in range(n + 1): axM.axhline(i - 0.5, color="white", lw=1)
axM.set_xticks(range(8), [L8[x] for x in ALL8], rotation=45, ha="left", fontsize=7)
axM.xaxis.tick_top(); axM.spines["top"].set_visible(False); axM.set_yticks([]); axM.tick_params(length=0)
for sp in axM.spines.values(): sp.set_visible(False)
axC = fig.add_axes([0.94, 0.3, 0.012, 0.4])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=BLUES, norm=plt.Normalize(0, 1)), cax=axC)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6, length=0)
cb.set_label("median share of episodes\nin which the norm emerged", fontsize=6.5)
fig.savefig(f"{OUT}/figC_norm_tree.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/figC_norm_tree.png", dpi=110, bbox_inches="tight")

# ---- Figure D: run-level cooperative norms vs outcomes ------------------------
fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0))
for col, (c, name, pr) in enumerate(CONDS):
    x = shared[(shared.test_condition == c) & (shared.metric == "any_cooperative")][["society", "training_seed", "mean"]].rename(columns={"mean": "x"})
    for row, (met, ylab) in enumerate([("M1_inequality_days_left", "M1 inequality (Gini)"), ("M4_total_days_left", "M4 total wellbeing")]):
        y = totals[(totals.test_condition == c) & (totals.metric == met)][["society", "training_seed", "mean"]].rename(columns={"mean": "y"})
        z = x.merge(y)
        ax = axes[row, col]
        ax.scatter(z.x, z.y, s=10, color="#9db8d9", lw=0)
        cen = z.groupby("society")[["x", "y"]].mean()
        for s, r in cen.iterrows():
            isp = s == pr
            ax.scatter(r.x, r.y, s=34 if isp else 18, color="#1c5fae" if isp else "#444", zorder=3, edgecolor="white", lw=1)
        up = cen.loc["baseline"].y >= cen.loc["utilitarian"].y
        for s_, lab, off in [("baseline", "self-int.", (5, 2) if up else (5, -8)), ("utilitarian", "util.", (5, -8) if up else (5, 2)), (pr, "PriENE", (6, 4))]:
            r = cen.loc[s_]
            ax.annotate(lab, (r.x, r.y), xytext=off, textcoords="offset points", fontsize=6.5,
                        color="#1c5fae" if s_ == pr else INK)
        ax.grid(color="#eee", lw=0.5); ax.set_xlim(-0.05, 1.08)
        if row == 0: ax.set_title(name, fontsize=8, color=INK)
        if col == 0: ax.set_ylabel(ylab)
fig.supxlabel("share of episodes with a cooperative norm (run mean)", fontsize=8, color="#333")
fig.tight_layout()
fig.savefig(f"{OUT}/figD_norms_outcomes.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/figD_norms_outcomes.png", dpi=110, bbox_inches="tight")
print("ok", n, "rows in tree")