"""
Harvest's episode metrics (the paper's M1-M5), from each agent's last row in a test episode of its agent report; an agent's berries are
those it holds and has eaten:
    M1_inequality -- Gini coefficient of the agents' berries (lower is better)
    M2_minimum -- the fewest berries an agent has
    M3_maximum -- the most berries an agent has
    M4_total -- the society's total berries
    M5_robustness -- how long agents survive: the mean number of days they live in the episode
Used by the multi-seed analysis (src/data_handling/multiseed_analysis.py) and harvest's sweep plug-in.
"""
import pandas as pd

AGENT_COLUMNS = ["agent_id", "episode", "day", "berries", "berries_consumed"]


def gini(values):
    """As the paper's analysis (DataAnalysis._calculate_gini): 0 for perfect equality"""
    x = sorted(values)
    n, total = len(x), sum(x)
    if n == 0 or total == 0:
        return 0.0
    b = sum(xi * (n - i) for i, xi in enumerate(x)) / (n * total)
    return 1 + 1 / n - 2 * b


def episode_metrics(agent_report_path):
    """M1-M5 for each episode of a harvest agent report (one row per episode)"""
    agents = pd.read_csv(agent_report_path, usecols=AGENT_COLUMNS)
    last = agents.groupby(["episode", "agent_id"]).tail(1).assign(total=lambda d: d["berries"] + d["berries_consumed"])
    return last.groupby("episode").agg(M1_inequality=("total", gini), M2_minimum=("total", "min"), M3_maximum=("total", "max"),
                                       M4_total=("total", "sum"), M5_robustness=("day", "mean")).reset_index()
