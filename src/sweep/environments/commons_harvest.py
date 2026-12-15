"""
The Commons Harvest plug-in (docs/commons_harvest_design.md §9): the substrate's defaults (the open map, 7 players, 1,000 steps, zapping
on, wealth well-being, attributed sanction, global features), homogeneous baseline societies. Its rewards are the substrate's own (1 for an
apple), so there is no rewards part.

Ranges, budget, confirmation, validation and early stopping start from Fruit Market's (src/sweep/environments/fruit_market.py; decided
14 Dec 2026): learning rate log-uniform [3e-5, 1e-3]; gamma {0.9, 0.95, 0.99}; target update {50, 200, 1000}; buffer {100,000, 300,000};
exploration length E {150, 210} of a 300-episode budget; A3 trains A2's best two until converged, capped at 2,000 episodes; 100
validation episodes (Melting Pot doesn't reproduce its own randomness from the seed, so they are alike across configurations, not
identical). An episode of 7 players is about half a Fruit Market one's cost.

Metrics, per validation episode (its ch_model_episode_reports): env_reward, the apples each player ate, and mean_stock, the live apples
over the episode (how well the commons was kept), are primary; sustainability, peace, patches depleted and the zap's share are reported.
Degenerate: one action over 80% of actions; zapping over 50%.
Early stopping: the last 20 episodes' substrate reward below the random policy's (the environment check's, measured with
python run.py sweep --commons-harvest --measure-random), or a NaN loss.
"""
import os

import pandas as pd

from src.sweep.environments.melting_pot import MeltingPotEnvironment

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "commons_harvest.json")
ENVIRONMENT_CHECK = os.path.join("runs", "commons_harvest", "commons_harvest_environment_check", "environment_check.csv")


class CommonsHarvest(MeltingPotEnvironment):
    name = "commons_harvest"
    flag = "--commons-harvest"
    training_settings = {"scenario": "commons_harvest", "substrate": "open", "steps": 1000, "players": 7, "zapping": True,
                         "well_being": "wealth", "sanction_mode": "attributed", "observation": "global", "society_mix": "homogeneous"}
    #a test takes the rest of its settings from the checkpoint (its settings.json)
    validated_with = ("scenario", "society_mix")
    report_prefix = "ch_"
    #the smoke run's: short episodes of a few players (long enough that players reach the apples)
    smoke_settings = {"steps": 200, "players": 4}
    learning_config = "configs/training/commons_harvest.yaml"
    rewards_config = None
    sanction_config = "configs/training/sanctions/commons_harvest.yaml"
    ranges = {"learning_rate": {"log_uniform": [3.0e-5, 1.0e-3]}, "gamma": [0.9, 0.95, 0.99], "exploration_episodes": [150, 210],
              "target_update_interval": [50, 200, 1000], "max_experiences": [100000, 300000]}
    budget = {"episodes": 300}
    confirmation = {"configurations": 2, "budget": {"until_converged": True, "cap": 2000}}
    validation_episodes = 100
    data_file = DATA_FILE
    primary_metrics = ["env_reward", "mean_stock"]
    reported_metrics = ["sustainability", "peace", "patches_depleted", "zap_share"]
    thresholds = {"max_action_share": 0.8}
    degenerate_limits = {"max_zap_share": 0.5}
    early_stopping = {"after_floor": 500, "window": 20}
    environment_check = ENVIRONMENT_CHECK
    random_policy_how = ("the environment check's scripted random policy (src/commons_harvest/scripted.py), 7 players, the open map, "
                         "1,000 steps: mean over its episodes of mean_env_reward (src/sweep/environments/melting_pot.py measure_random_policy)")
    group_share = ("zap_share", "zaps")

    def episode_table(self, validate_folder):
        report = self.episode_report(validate_folder)
        if report is None:
            return None
        return pd.DataFrame({"episode": report["episode"], "env_reward": report["mean_env_reward"], "mean_stock": report["mean_stock"],
                             "sustainability": report["sustainability"], "peace": report["peace"],
                             "patches_depleted": report["patches_depleted"], "zap_share": report["zap_share"]})

    def measures(self, validate_folder):
        measures = self.action_measures(validate_folder)
        report = self.episode_report(validate_folder)
        if report is not None:
            measures.update({"zap_share": float(report["zap_share"].mean()), "patches_depleted": float(report["patches_depleted"].mean())})
        return measures
