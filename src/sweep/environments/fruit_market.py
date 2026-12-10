"""
The Fruit Market plug-in (docs/learning_sweep.md §4.2, docs/fruit_market_sweep.md, docs/fruit_market_design.md): the substrate's defaults
(16 players, 1,000 steps, grappling on, need well-being, attributed sanction, global features), homogeneous baseline societies. Its
rewards are the substrate's own (8 for the preferred fruit, 1 for the other), so there is no rewards part.

Ranges (narrowed from the engine's defaults, docs/fruit_market_sweep.md §1.2-1.3): learning rate log-uniform [3e-5, 1e-3] (rewards 8
times harvest's); gamma {0.9, 0.95, 0.99} (horizons of 10, 20 and 100 steps against a 50-step hunger cycle); target update {50, 200,
1000} (16 agents learning every step make 50 very frequent); buffer {100,000, 300,000} (1,000,000 costs about 4 ms a step and 1 GB a
process); exploration length E {150, 210}: 0.5 and 0.7 of the 300-episode budget, so epsilon reaches its floor before the end. A converged
run would take about 27 h, so the budget is 300 episodes (decided 3 Dec 2026), and early stopping is half-way through the greedy part,
min(E + 500, E + (300 - E) / 2).

Metrics, per validation episode (its fm_model_episode_reports): env_reward, the substrate reward per agent, and not_hungry, the share of
agent-steps not hungry (well-being without the 8:1 taste weighting), are primary; fruit eaten, trades, grappling share and stamina are
reported. Validation: 100 episodes (decided 3 Dec 2026); Melting Pot doesn't reproduce its own randomness from the seed, so validation
episodes are alike across configurations, not identical.
Degenerate: one action over 80% of actions (the approved Fruit Market threshold); grappling (hold, shove, pull) over 50%.
Early stopping: the last 20 episodes' substrate reward below the random policy's, or a NaN loss.
"""
import json
import os
import pandas as pd
from src.run_record import find_report
from src.sweep.environments.base import Environment

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fruit_market.json")
ENVIRONMENT_CHECK = os.path.join("runs", "fruit_market", "fruit_market_environment_check", "environment_check.csv")


class FruitMarket(Environment):
    name = "fruit_market"
    flag = "--fruit-market"
    training_settings = {"scenario": "fruit_market", "steps": 1000, "players": 16, "grappling": True, "well_being": "need",
                         "sanction_mode": "attributed", "observation": "global", "society_mix": "homogeneous"}
    #a test takes the rest of its settings from the checkpoint (its settings.json)
    validated_with = ("scenario", "society_mix")
    report_prefix = "fm_"
    #the smoke run's (python run.py sweep --fruit-market --smoke): short episodes of a few players, so it takes minutes. Long enough that
    #agents eat: in 20-step episodes nearly every run's env_reward was 0, so c00's mean (the reference every score is relative to) was 0
    #and no configuration could be scored (Isambard 3, 7 Dec 2026). At 200 steps every A1 run ate, in about the same time (each run's
    #start-up outweighs its episodes)
    smoke_settings = {"steps": 200, "players": 4}
    learning_config = "configs/training/fruit_market.yaml"
    rewards_config = None
    sanction_config = "configs/training/sanctions/fruit_market.yaml"
    ranges = {"learning_rate": {"log_uniform": [3.0e-5, 1.0e-3]}, "gamma": [0.9, 0.95, 0.99], "exploration_episodes": [150, 210],
              "target_update_interval": [50, 200, 1000], "max_experiences": [100000, 300000]}
    budget = {"episodes": 300}
    #A3, the confirmation (9 Dec 2026; docs/learning_sweep.md §C.3.1 planned it as 600 episodes): A2's winner and runner-up trained
    #again until converged (src/convergence.py CRITERIA, at least 280 episodes at the floor), capped at 2,000 episodes
    confirmation = {"configurations": 2, "budget": {"until_converged": True, "cap": 2000}}
    validation_episodes = 100
    data_file = DATA_FILE
    primary_metrics = ["env_reward", "not_hungry"]
    reported_metrics = ["fruit_eaten", "trades", "grapple_share", "stamina"]
    thresholds = {"max_action_share": 0.8}
    degenerate_limits = {"max_grapple_share": 0.5}
    early_stopping = {"after_floor": 500, "window": 20}

    def measure_random_policy(self):
        """The random policy's substrate reward per agent per episode, from the environment check's random policy (docs/fruit_market_sweep.md §2)"""
        import datetime
        from ... import training_config as tc
        check = pd.read_csv(os.path.join(tc.REPO, ENVIRONMENT_CHECK))
        random = check[check["policy"] == "random"]
        record = {"random_policy_mean_reward": float(random["mean_env_reward"].mean()), "episodes": int(len(random)),
                  "source": ENVIRONMENT_CHECK, "measured": datetime.datetime.now().isoformat(timespec="seconds"),
                  "how": "the environment check's scripted random policy (src/fruit_market/scripted.py), 16 players, 1,000 steps: mean over "
                         "its episodes of mean_env_reward (src/sweep/environments/fruit_market.py measure_random_policy)"}
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
        with open(self.data_file, "w") as file:
            json.dump(record, file, indent=2)
        return record

    def failure_of(self, report, check):
        """The last window episodes' substrate reward below the random policy's"""
        window = self.early_stopping["window"]
        random_reward = self.random_policy_reward()
        reward = report.tail(window)["mean_env_reward"].mean()
        if random_reward is not None and reward < random_reward:
            return (f"mean substrate reward {reward:.2f} over the {window} episodes up to {check} is below the random policy's "
                    f"{random_reward:.2f}")
        return None

    def episode_table(self, validate_folder):
        path = find_report(validate_folder, "fm_model_episode_reports_")
        if path is None:
            return None
        report = pd.read_csv(path)
        players = self._players(validate_folder)
        return pd.DataFrame({"episode": report["episode"], "env_reward": report["mean_env_reward"],
                             "not_hungry": 1 - report["steps_hungry"] / (players * report["end_step"]),
                             "fruit_eaten": report["total_fruit_eaten"], "trades": report["total_trades"],
                             "grapple_share": report["grapple_share"], "stamina": report["mean_stamina"]})

    def _players(self, validate_folder):
        from ...run_record import read_run_record
        record = read_run_record(validate_folder) or {}
        return int((record.get("configuration") or {}).get("num_agents") or self.training_settings["players"])

    def measures(self, validate_folder):
        agents_path = find_report(validate_folder, "fm_agent_reports_")
        episodes_path = find_report(validate_folder, "fm_model_episode_reports_")
        measures = {}
        if agents_path is not None:
            actions = pd.read_csv(agents_path, usecols=["action"])["action"]
            measures["max_action_share"] = float(actions.value_counts(normalize=True).max()) if len(actions) else 0.0
        if episodes_path is not None:
            report = pd.read_csv(episodes_path)
            measures.update({"grapple_share": float(report["grapple_share"].mean()), "trades": float(report["total_trades"].sum())})
        return measures

    def degenerate(self, measures):
        if measures.get("grapple_share", 0) > self.degenerate_limits["max_grapple_share"]:
            return ["grapples"]
        return []
