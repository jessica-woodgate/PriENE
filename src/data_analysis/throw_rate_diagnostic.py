"""
The throw-rate diagnostic (docs/norms_analysis.md, Step 1C: why the antecedent's scoring changed after the first selection): do throw rates
of berry-carrying agents in the Harvest pilot depend on own well-being and on the minimum of the living others' well-being? Logs are
found, parsed and bucketed with the antecedent selection's own code and the first selection's saved boundaries. It writes into
runs/harvest/harvest_norms_pilot/analysis/throw_rate_diagnostic/, over what is there.

    python -m src.data_analysis.throw_rate_diagnostic                 # read the logs, then write every output
    python -m src.data_analysis.throw_rate_diagnostic --report-only   # redo summary.md and the figures from throw_rates.csv
"""
import argparse
import concurrent.futures
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import antecedent as ant  # noqa: E402
from src.data_analysis import antecedent_selection as sel  # noqa: E402

PILOT = os.path.join(sel.REPO,"runs", "harvest", "harvest_norms_pilot")
SELECTION = os.path.join(PILOT, "analysis", "antecedent_selection")
OUT = os.path.join(PILOT, "analysis", "throw_rate_diagnostic")
EXPECTED_STEPS = 39_782_882
MIN_STEPS = 200
LEVELS = ["low", "medium", "high"]
NONE = "no living others"
OWN, OTHER, BOTH = "own_well_being", "min_other_well_being", "own_well_being x min_other_well_being"
SHOWN = {OWN: "own well-being", OTHER: "min other well-being"}
SOCIETIES = ["baseline", "utilitarian", "maximin", "egalitarian", "average", "majoritarian", "optimist", "veto"]
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "p", "<", "h"]


def count(task):
    """One log: steps, throws and throws at dead agents by own bucket (3) x min-other bucket (3, then no living others), with berries"""
    path, expected_hash, boundaries = task
    if sel._sha256(path) != expected_hash:
        raise ValueError(f"{path}: not the file the selection read")
    num_agents, observation_size = sel.log_layout(path)
    schema = sel.environment_schema(sel.log_environment(path), num_agents, observation_size)
    specs = {s["name"]: ant.fitted(s, boundaries, None, num_agents) for s in ant.candidates(schema) if s["name"] in (OWN, OTHER)}
    frame = pd.read_csv(path)
    steps = ant.Steps.from_log(frame, num_agents, observation_size)
    codes = {}
    for name, spec in specs.items():
        order = spec["labels"] + ([spec["empty_label"]] if name == OTHER else [])
        position = np.array([order.index(label) for label in spec["vocabulary"]])
        codes[name] = position[ant.label_indices(spec, steps)]
    label = frame["norm_label"].astype(str).to_numpy()
    berries = steps.obs[:, schema["scalars"]["berries"]]
    agent = frame["agent_id"].to_numpy()
    alive = frame[[f"alive_{k}" for k in range(num_agents)]].to_numpy()[np.arange(len(frame)), agent]
    keep = (berries >= 1) & (alive == 1)
    throw, dead = label == "throw", label == "throw at dead agent"
    cell = codes[OWN] * 4 + codes[OTHER]
    counts = np.stack([np.bincount(cell[rows], minlength=12).reshape(3, 4) for rows in (keep, keep & throw, keep & dead)], axis=-1)
    society, condition, seed = frame[["society", "condition", "training_seed"]].iloc[0]
    return {"society": str(society), "condition": str(condition), "seed": int(seed), "counts": counts, "rows": len(frame),
            "logged_dead": int((alive != 1).sum()), "throws": int(throw.sum()), "dead_throws": int(dead.sum()),
            "fractional": int(((berries > 0) & (berries < 1)).sum()),
            "no_berry_throws": int(((throw | dead) & ~keep).sum())}


def cells(counts):
    """(feature, bucket, [steps, throws, throws at dead]) for every cell of one 3 x 4 x 3 count array"""
    yield "overall", "all", counts.sum(axis=(0, 1))
    others = LEVELS + [NONE]
    for j, level in enumerate(others):
        yield OTHER, level, counts[:, j].sum(axis=0)
    for i, level in enumerate(LEVELS):
        yield OWN, level, counts[i].sum(axis=0)
    #own well-being again without the steps where nobody else is alive, as no throw to a living agent is possible in them
    for i, level in enumerate(LEVELS):
        yield OWN + " (some other alive)", level, counts[i, :3].sum(axis=0)
    for i, own in enumerate(LEVELS):
        for j, other in enumerate(others):
            yield BOTH, f"{own} x {other}", counts[i, j]


def rate(n, steps):
    return n / steps if steps else np.nan


def long_table(logs):
    rows = []
    conditions = sorted({log["condition"] for log in logs})
    for society in SOCIETIES:
        for condition in ["all"] + conditions:
            chosen = [log for log in logs if log["society"] == society and condition in ("all", log["condition"])]
            seeds = sorted({log["seed"] for log in chosen})
            by_seed = {s: list(cells(sum(log["counts"] for log in chosen if log["seed"] == s))) for s in seeds}
            for k, (feature, bucket, pooled) in enumerate(cells(sum(log["counts"] for log in chosen))):
                seed_rates = [rate(by_seed[s][k][2][1], by_seed[s][k][2][0]) for s in seeds]
                seed_rates = [r for r in seed_rates if not np.isnan(r)]
                for seed, (n, throws, dead) in [("all", pooled)] + [(s, by_seed[s][k][2]) for s in seeds]:
                    whole = seed == "all" and seed_rates
                    rows.append([society, condition, seed, feature, bucket, n, throws, rate(throws, n),
                                 min(seed_rates) if whole else np.nan, max(seed_rates) if whole else np.nan,
                                 len(seed_rates) if seed == "all" else np.nan, dead, rate(dead, n), n < MIN_STEPS])
    return pd.DataFrame(rows, columns=["society", "condition", "training_seed", "feature", "bucket", "steps", "throws", "rate",
                                       "seed_rate_min", "seed_rate_max", "seeds_with_steps", "throws_at_dead", "rate_at_dead",
                                       "unreliable"])


def comparison(table, society, feature, condition="all"):
    """The buckets with the lowest and highest pooled rate, and each training seed's difference between those same two buckets"""
    part = table[(table.society == society) & (table.condition == condition) & (table.feature == feature) & (table.bucket != NONE)]
    pooled = part[(part.training_seed == "all") & ~part.unreliable].set_index("bucket")
    low, high = pooled.rate.idxmin(), pooled.rate.idxmax()
    seeds = part[part.training_seed != "all"].pivot(index="training_seed", columns="bucket", values="rate")
    cell_steps = part[part.training_seed != "all"].pivot(index="training_seed", columns="bucket", values="steps")
    differences = seeds[high] - seeds[low]
    lo, hi = pooled.rate[low], pooled.rate[high]
    return {"low": low, "high": high, "lo": lo, "hi": hi, "difference": hi - lo, "ratio": hi / lo if lo else np.inf,
            "agree": int((differences > 0).sum()), "seeds": len(differences), "all_agree": bool((differences > 0).all()),
            "differences": differences, "unreliable_seed_cells": int((cell_steps[[low, high]] < MIN_STEPS).to_numpy().sum()),
            "pooled": pooled}


def draw(ax, table, feature, societies):
    offsets = dict(zip(SOCIETIES, np.linspace(-0.28, 0.28, len(SOCIETIES))))
    for society in societies:
        k = SOCIETIES.index(society)
        part = table[(table.society == society) & (table.condition == "all") & (table.training_seed == "all")
                     & (table.feature == feature)].set_index("bucket").loc[LEVELS]
        y = 100 * part.rate.to_numpy()
        spread = np.stack([y - 100 * part.seed_rate_min, 100 * part.seed_rate_max - y])
        ax.errorbar(np.arange(3) + offsets[society], y, yerr=spread, color=COLOURS[k], marker=MARKERS[k], markersize=8, linewidth=2,
                    elinewidth=1.3, capsize=3, markeredgecolor="white", markeredgewidth=1, label=society, clip_on=False)
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def figure(table, feature):
    fig, (ax, zoom) = plt.subplots(2, 1, figsize=(10, 8), facecolor="white", sharex=True, height_ratios=[2.6, 1])
    draw(ax, table, feature, SOCIETIES)
    draw(zoom, table, feature, SOCIETIES[:2])
    ranges = ["below 18", "18 to below 32", "32 or more"]
    zoom.set_xticks(range(3), [f"{level}\n({days})" for level, days in zip(LEVELS, ranges)])
    zoom.set_xlabel(f"{SHOWN[feature]} (days left to live)".capitalize(), color="#666666")
    ax.set_ylabel("Throws to a living agent\n(% of steps with berries)", color="#666666")
    zoom.set_ylabel("%", color="#666666")
    ax.set_title(f"Throw rate when carrying berries, by {SHOWN[feature]}", loc="left", color="#191919", fontsize=13, pad=26)
    ax.text(0, 1.03, "Pooled over conditions; error bars span the five training seeds' rates", transform=ax.transAxes, color="#666666",
            fontsize=10)
    zoom.set_title("Baseline and utilitarian only, on their own scale", loc="left", color="#666666", fontsize=10)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, labelcolor="#191919")
    fig.savefig(os.path.join(OUT, f"throw_rate_by_{feature}.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def pct(value):
    return f"{100 * value:.2f}%"


def paragraph(table, society):
    """The society's pattern in words, every number and ordering read from the table"""
    pooled = table[(table.society == society) & (table.training_seed == "all")]
    whole = pooled[pooled.condition == "all"]
    text = []
    for feature in (OTHER, OWN):
        c = comparison(table, society, feature)
        rates = c["pooled"].rate
        conditions = [x for x in pooled.condition.unique() if x != "all"]
        same = sum((lambda d: (d["low"], d["high"]) == (c["low"], c["high"]))(comparison(table, society, feature, x)) for x in conditions)
        text.append(f"By {SHOWN[feature]}, the throw rate is {pct(rates['low'])} in the low bucket, {pct(rates['medium'])} in medium and "
                    f"{pct(rates['high'])} in high. {c['agree']} of {c['seeds']} training seeds have a higher rate in the {c['high']} "
                    f"bucket than in the {c['low']} bucket, and {same} of {len(conditions)} conditions have the same highest and lowest "
                    "buckets.")
    both = whole[(whole.feature == BOTH) & ~whole.bucket.str.contains(NONE)].set_index("bucket").rate
    below = [both[b] for b in ("low x medium", "low x high", "medium x high")]
    first, second = both.sort_values(ascending=False).index[:2]
    say = lambda b: "own {} with min other {}".format(*b.split(" x "))  # noqa: E731
    text.append(f"With the two together, the highest rates are at {say(first)} ({pct(both[first])}) and {say(second)} "
                f"({pct(both[second])}). In the three cells where the agent's own bucket is below the min other bucket, the rate is "
                f"{pct(min(below))} to {pct(max(below))}; in the three where the buckets are equal it is {pct(both['low x low'])} (low), "
                f"{pct(both['medium x medium'])} (medium) and {pct(both['high x high'])} (high).")
    return " ".join(text)


def summary(table):
    pooled = table[(table.training_seed == "all")]
    whole = pooled[pooled.condition == "all"]
    alone = whole[(whole.feature == OTHER) & (whole.bucket == NONE)]
    overall = whole[whole.feature == "overall"].set_index("society")
    marked = pooled[pooled.unreliable]
    out = ["# Throw rates when carrying berries, by well-being (Harvest pilot)", "",
           f"320 step logs, {EXPECTED_STEPS:,} agent-steps (as the antecedent selection reported); {overall.steps.sum():,} of them by "
           "living agents carrying at least one berry, which is what every rate below is out of.", "",
           "- **Buckets:** the selection's saved boundaries (antecedent_selection/antecedent.json), not refitted: low is below 18, medium "
           "is 18 to below 32, high is 32 or more days left to live. Own and min other well-being share them. Min other is over living "
           "others only.",
           "- **Throw:** a step labelled `throw`: choosing to throw to a living agent, whether or not the throw succeeded. Throws at dead "
           "agents are counted separately.",
           f"- **No living others:** {alone.steps.sum():,} of the steps have nobody else alive, so min other well-being is undefined and a "
           "throw to a living agent is impossible. They are in the overall and own well-being rates, and in a bucket of their own for min "
           "other, left out of its lowest and highest. Own well-being without them is in throw_rates.csv as "
           "`own_well_being (some other alive)`.",
           "- **Beyond seed spread:** yes only if every training seed has a higher rate in the pooled highest-rate bucket than in the "
           "pooled lowest-rate bucket. The seeds' own differences between those two buckets are given beside it.",
           f"- **Unreliable cells (fewer than {MIN_STEPS} steps):** {int((marked.condition == 'all').sum())} of those pooled over "
           f"conditions and {int((marked.condition != 'all').sum())} of those for one society and condition (training seeds pooled), all "
           "in the two-feature table; flagged in throw_rates.csv, as are single-seed cells.", "",
           "## Summary (pooled over conditions)", "",
           "| society | overall throw rate | throws at dead agents | feature | lowest rate (bucket) | highest rate (bucket) | "
           "difference (pp) | ratio | seeds' differences (pp) | beyond seed spread |", "|" + "---|" * 10]
    for society in SOCIETIES:
        for feature in (OTHER, OWN):
            c = comparison(table, society, feature)
            row = overall.loc[society]
            d = 100 * c["differences"]
            out.append(f"| {society} | {pct(row.rate)} | {pct(row.rate_at_dead)} | {SHOWN[feature]} | {pct(c['lo'])} ({c['low']}) | "
                       f"{pct(c['hi'])} ({c['high']}) | {100 * c['difference']:.2f} | {c['ratio']:.2f} | {d.min():.2f} to {d.max():.2f} | "
                       f"{'yes' if c['all_agree'] else 'no'} ({c['agree']}/{c['seeds']}) |")
    out += ["", "## By society", ""]
    for society in SOCIETIES:
        out += [f"**{society.capitalize()}.** {paragraph(table, society)}", ""]
    with open(os.path.join(OUT, "summary.md"), "w") as file:
        file.write("\n".join(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    csv = os.path.join(OUT, "throw_rates.csv")
    if not arguments.report_only:
        with open(os.path.join(SELECTION, "antecedent.json")) as file:
            boundaries = json.load(file)["well_being_boundaries"]
        with open(os.path.join(SELECTION, "provenance.json")) as file:
            hashes = json.load(file)["inputs"]
        paths = sel.find_logs(PILOT)
        if {os.path.relpath(p, PILOT) for p in paths} != set(hashes):
            raise SystemExit("the logs are not the files the selection read")
        tasks = [(p, hashes[os.path.relpath(p, PILOT)], boundaries) for p in paths]
        with concurrent.futures.ProcessPoolExecutor(max_workers=arguments.workers) as pool:
            logs = list(pool.map(count, tasks))
        total = sum(log["rows"] for log in logs)
        print(f"{len(logs)} logs, {total:,} agent-steps, boundaries {boundaries}")
        for key in ("logged_dead", "throws", "dead_throws", "fractional", "no_berry_throws"):
            print(key, f"{sum(log[key] for log in logs):,}")
        if total != EXPECTED_STEPS:
            raise SystemExit(f"expected {EXPECTED_STEPS:,} agent-steps")
        saved = pd.read_csv(os.path.join(SELECTION, "steps_per_action.csv"))
        print("selection's steps per action:", saved.groupby("action").steps.sum().to_dict())
        os.makedirs(OUT, exist_ok=True)
        long_table(logs).to_csv(csv, index=False)
    table = pd.read_csv(csv, dtype={"training_seed": str})
    for feature in (OTHER, OWN):
        figure(table, feature)
    summary(table)


if __name__ == "__main__":
    main()
