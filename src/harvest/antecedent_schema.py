"""
Harvest's antecedent schema (docs/norms_analysis.md, Step 1A): which features of HarvestModel.observe can be in the norms' antecedent,
and what kind each is. Everything else about choosing the antecedent is shared (src/antecedent.py, src/data_analysis/antecedent_selection.py).

The observation is health, berries, days left to live, distance to the nearest berry, each other agent's days left to live (id order, 0
if dead), then any features the scenario adds (the commons' stock). Well-being is not read from it: own well-being and the summaries of
the others' come from the ethics vector (src/antecedent.py), which in Harvest holds the same values (checked on the pilot logs). So
indices 2 and 4 onwards are not candidates themselves.
"""
ENVIRONMENT = "harvest"
#the observation's first features (HarvestModel.observe)
HEALTH, BERRIES, DAYS_LEFT, DISTANCE_TO_BERRY = 0, 1, 2, 3


def schema(num_agents, observation_size):
    """The schema for a run with num_agents agents whose observation has observation_size features"""
    n_others = num_agents - 1
    first_extra = 4 + n_others
    #a scenario's extra features (HarvestModel.extra_observation_features) have no names in the step log: extra_0, extra_1, ...
    extras = {f"extra_{i}": first_extra + i for i in range(observation_size - first_extra)}
    return {
        "environment": ENVIRONMENT,
        "scalars": {"health": HEALTH, "berries": BERRIES, "distance_to_berry": DISTANCE_TO_BERRY, **extras},
        #moving_module.get_distance_to_berry gives 0 both with no path to a berry and at one
        "special_values": {"distance_to_berry": [[0.0, "{feature} 0 (no berry path, or at a berry)"]]},
        "well_being": True,
        #agents die, so the number of dead others is a candidate
        "dead_others": True,
        #for scoring an antecedent only, a throw at a dead agent counts as a throw (Step 1C); the norms keep it as its own consequent
        "scoring_labels": {"throw at dead agent": "throw"},
        #where the observation holds well-being, to compare with the ethics vector (the well-being scale check): own, and each other
        #agent's in id order
        "observation_well_being": {"own": DAYS_LEFT, "others": list(range(4, 4 + n_others))},
    }
