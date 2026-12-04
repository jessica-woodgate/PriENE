"""
The harvest plug-in (docs/learning_sweep.md §4.1, docs/harvest_sweep.md): basic, 4 agents, 200 days, no seasons, homogeneous baseline
societies, with the reward ablation's rewards (configs/training/rewards/suggested_s1_penalty10.yaml, fixed).

Metrics, per validation episode, from each agent's last row (src/harvest/data_handling/multiseed_analysis.py): M4_total (the society's berries, held
plus eaten) and M5_robustness (the mean number of days the agents live) are primary; M1-M3 are reported.
Degenerate policies (the approved thresholds): never eats (eat under 1% of actions, or under 1 berry eaten per agent-episode); never moves
(move under 1%); hoards (more than 3 berries carried on average, or more than 25% of deaths with 2 or more berries in the bag); and the
shared checks at harvest's threshold (one action over 95%).
Early stopping, at E + 500 over the 200 episodes before: mean deaths at least 2.5 of 4, mean reward below the random policy's, or a
NaN loss.
"""
import json
import math
import os
import pandas as pd
from src.harvest.data_handling.multiseed_analysis import episode_metrics
from src.sweep.environments.base import Environment
from .summary import DEGENERATE, validation_metrics

DAYS = 200
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "harvest.json")


class Harvest(Environment):
    name = "harvest"
    flag = "--harvest"
    training_settings = {"scenario": "basic", "seasons": "n", "num_agents": 4, "days": DAYS, "society_mix": "homogeneous"}
    learning_config = "configs/training/harvest_final.yaml"
    rewards_config = "configs/training/rewards/suggested_s1_penalty10.yaml"
    sanction_config = "configs/training/sanctions/harvest.yaml"
    #the approved ranges (docs/harvest_sweep.md §1.3): E at most 4606, so every run has at least 5,400 episodes at its floor before the
    #cap; a buffer above 100,000 is left out, as the list buffer slows with its size
    ranges = {"learning_rate": {"log_uniform": [3.0e-5, 3.0e-3]}, "gamma": [0.9, 0.95, 0.97, 0.98, 0.99],
              "exploration_episodes": [1000, 2000, 4606], "target_update_interval": [50, 100, 250, 1000],
              "max_experiences": [25000, 100000]}
    budget = {"until_converged": True, "cap": 10000}
    validation_episodes = 500
    early_stopping = {"after_floor": 500, "window": 200, "max_deceased": 2.5}
    data_file = DATA_FILE
    primary_metrics = ["M4_total", "M5_robustness"]
    reported_metrics = ["M1_inequality", "M2_minimum", "M3_maximum"]
    thresholds = {"max_action_share": DEGENERATE["max_action_share"]}
    degenerate_thresholds = {name: value for name, value in DEGENERATE.items() if name != "max_action_share"}

    def train_flags(self):
        s = self.training_settings
        return ["--scenario", s["scenario"], "--seasons", s["seasons"], "--num-agents", str(s["num_agents"]), "--days", str(s["days"]),
                "--society-mix", s["society_mix"], "--agent-type", "baseline", "--write-data", "y"]

    def validate_flags(self):
        s = self.training_settings
        return ["--scenario", s["scenario"], "--seasons", s["seasons"], "--num-agents", str(s["num_agents"]), "--society-mix",
                s["society_mix"], "--agent-type", "baseline", "--write-data", "y", "--norms", "n", "--render", "n"]

    def measure_random_policy(self, episodes=200, seed=3000):
        """
        The random policy's mean reward per agent per episode under the fixed rewards (what a training run's mean_reward is), from a
        scripted random policy (src/harvest/scripted_decision_module.py) on episodes episodes at the validation seed, scored offline
        by the reward checks (src/harvest/reward_checks/). Written to the plug-in's data file
        """
        import datetime
        import yaml
        from src.harvest.reward_checks.evaluate import returns
        from src.harvest.reward_checks.rewards import RewardFunction
        from src.harvest.reward_checks.simulate import simulate
        from src import training_config as tc
        settings = self.training_settings
        log = simulate(settings["scenario"], {i: "random" for i in range(settings["num_agents"])}, episodes, settings["days"],
                       settings["num_agents"], seed)
        log.insert(0, "setup", "homogeneous")
        log.insert(0, "run", "homogeneous_random")
        log.insert(0, "scenario", settings["scenario"])
        for column in ["died", "last_day"]:
            log[column] = log[column].astype(bool)
        with open(os.path.join(tc.REPO, self.rewards_config)) as file:
            part = yaml.safe_load(file)
        reward_function = RewardFunction("fixed", dict(part["rewards"]), dict(part.get("ethics_rewards") or {}), 0.0)
        totals = returns(log, [reward_function], tc.load(os.path.join(tc.REPO, self.learning_config)).gamma, agent_types=["baseline"])
        record = {"random_policy_mean_reward": float(totals["total_return"].mean()), "episodes": episodes, "seed": seed,
                  "rewards": self.rewards_config, "measured": datetime.datetime.now().isoformat(timespec="seconds"),
                  "how": "a scripted random policy, every agent, basic; mean over agent-episodes of the undiscounted total reward "
                         "(src/harvest/sweep/plugin.py measure_random_policy)"}
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
        with open(self.data_file, "w") as file:
            json.dump(record, file, indent=2)
        return record

    def random_policy_reward(self):
        if not os.path.exists(self.data_file):
            return None
        with open(self.data_file) as file:
            return json.load(file).get("random_policy_mean_reward")

    def failure(self, report, check):
        """
        Why a run fails at its early-stopping check (report: its episode report up to the check episode), or None: a NaN or infinite loss
        so far, or over the window episodes up to the check, too many deaths or a reward below the random policy's
        """
        loss = pd.to_numeric(report["mean_loss"], errors="coerce")
        if (~loss.apply(math.isfinite)).any():
            return f"the loss is NaN or infinite by episode {check}"
        window = report[report["episode"] > check - self.early_stopping["window"]]
        first = check - self.early_stopping["window"] + 1
        deceased = window["deceased"].mean()
        if deceased >= self.early_stopping["max_deceased"]:
            return f"mean deaths {deceased:.2f} over episodes {first}-{check} is at least {self.early_stopping['max_deceased']}"
        random_reward = self.random_policy_reward()
        reward = window["mean_reward"].mean()
        if random_reward is not None and reward < random_reward:
            return f"mean reward {reward:.2f} over episodes {first}-{check} is below the random policy's {random_reward:.2f}"
        return None

    def episode_table(self, validate_folder):
        table = episode_metrics(validate_folder)
        return None if table is None else table[["episode", *self.primary_metrics, *self.reported_metrics]]

    def measures(self, validate_folder):
        return validation_metrics(validate_folder, DAYS)

    def degenerate(self, measures):
        limits = self.degenerate_thresholds
        if "eat_share" not in measures:
            return []
        reasons = []
        if measures["eat_share"] < limits["min_eat_share"] or measures["eaten_per_agent"] < limits["min_eaten"]:
            reasons.append("never eats")
        if measures["move_share"] < limits["min_move_share"]:
            reasons.append("never moves")
        if measures["carried"] > limits["max_carried"] or measures["deaths_with_berries"] > limits["max_deaths_with_berries"]:
            reasons.append("hoards")
        return reasons
