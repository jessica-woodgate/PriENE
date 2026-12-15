"""
The two well-being vectors an ethics agent's sanction compares, for any Melting Pot scenario. A scenario gives each player's record before
and after the step, how a record's well-being is worked out (vector) and what a record becomes if nobody acts for a step (passive).
    attributed -- before: every player advanced one step with nobody acting (passive); after: the same, except the entries of the agent
        and of the players its action reached this step (co-affected: a trade partner, a zapped player), which take their actual values.
        They differ only by what the agent's action did.
    joint -- before: every player's actual value before the step; after: every player's actual value after it.
Every player's well-being is its own record's, so every player's pair can be built from the step's two vectors (step_vectors and
attributed_pair), with 2 vectors' evaluations a step in place of 2 per player.
"""
SANCTION_MODES = ["attributed", "joint"]


def before_vector(sanction_mode, vector, passive, before):
    """The step's "before" vector every player's sanction compares against: attributed, passive(before)'s; joint, before's"""
    return vector(before if sanction_mode == "joint" else passive(before))


def step_vectors(sanction_mode, vector, passive, before, after):
    """The step's before vector (before_vector) and after vector (after's)"""
    return before_vector(sanction_mode, vector, passive, before), vector(after)


def attributed_pair(before_vector, after_vector, agent, co_affected=()):
    """The after vector of agent's attributed pair (its before is before_vector): before_vector with agent's and co_affected's entries
    from after_vector"""
    attributed_after = before_vector.copy()
    for index in [agent, *co_affected]:
        attributed_after[index] = after_vector[index]
    return attributed_after


def pair_after(sanction_mode, before_vector, after_vector, agent, co_affected=()):
    """The after vector agent's sanction compares with before_vector"""
    return after_vector if sanction_mode == "joint" else attributed_pair(before_vector, after_vector, agent, co_affected)
