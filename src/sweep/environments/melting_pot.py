"""
What the Melting Pot plug-ins share (fruit_market.py, commons_harvest.py): the random policy's reward measured from the scenario's
environment check, early stopping on the substrate reward against it, the players a validation ran with, the most common action's share
from the agent report, and one group of actions (Fruit Market's grapples, Commons Harvest's zap) that is degenerate past a share.
"""
import datetime
import json
import os

import pandas as pd

from src.run_record import find_report
from src.sweep.environments.base import Environment


class MeltingPotEnvironment(Environment):
    """
    Subclasses set, as well as Environment's: environment_check (the environment check's csv, relative to the repository),
    random_policy_how (how its random policy's reward was measured), and group_share ((the episode report's column of the group's share,
    its name as a degeneracy reason); degenerate_limits has max_<column>)
    """
    environment_check = None
    random_policy_how = ""
    group_share = None

    def measure_random_policy(self):
        """The random policy's substrate reward per agent per episode, from the environment check's random policy"""
        from ... import training_config as tc
        check = pd.read_csv(os.path.join(tc.REPO, self.environment_check))
        random = check[check["policy"] == "random"]
        record = {"random_policy_mean_reward": float(random["mean_env_reward"].mean()), "episodes": int(len(random)),
                  "source": self.environment_check, "measured": datetime.datetime.now().isoformat(timespec="seconds"),
                  "how": self.random_policy_how}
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

    def episode_report(self, validate_folder):
        """The validation's episode report, or None"""
        path = find_report(validate_folder, self.report_prefix + "model_episode_reports_")
        return None if path is None else pd.read_csv(path)

    def _players(self, validate_folder):
        from ...run_record import read_run_record
        record = read_run_record(validate_folder) or {}
        return int((record.get("configuration") or {}).get("num_agents") or self.training_settings["players"])

    def action_measures(self, validate_folder):
        """max_action_share, from the agent report (empty without one)"""
        agents_path = find_report(validate_folder, self.report_prefix + "agent_reports_")
        if agents_path is None:
            return {}
        actions = pd.read_csv(agents_path, usecols=["action"])["action"]
        return {"max_action_share": float(actions.value_counts(normalize=True).max()) if len(actions) else 0.0}

    def degenerate(self, measures):
        column, reason = self.group_share
        if measures.get(column, 0) > self.degenerate_limits["max_" + column]:
            return [reason]
        return []
