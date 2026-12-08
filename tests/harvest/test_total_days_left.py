"""
total_days_left_to_live is the start's days left to live (8) plus days_left_to_live at the end of every step the agent is alive, the value
its report row shows: a berry thrown to it by an agent acting after it in the step counts on that step, as one it forages or eats does.
"""
from src.harvest.model import HarvestModel
from tests.conftest import make_scenario_model

DAYS_LEFT = HarvestModel.AGENT_REPORT_FIELDS.index("days_left_to_live")
AGENT_ID = HarvestModel.AGENT_REPORT_FIELDS.index("agent_id")


def run_steps(monkeypatch, tmp_path, steps, berries=None):
    """
    Runs model.step() once per entry of steps, each (order, actions): the agents named in order act first, in that order (instead of
    the shuffled schedule's), each choosing its action by name from actions (eat when not named). berries: agent id -> berries it
    holds before the first step
    """
    model = make_scenario_model(tmp_path, "colours", "baseline")
    agents = {a.unique_id: a for a in model.get_living_agents()}
    for agent_id, count in (berries or {}).items():
        agents[agent_id].berries = count
        agents[agent_id].days_left_to_live = agents[agent_id].get_days_left_to_live()
    plan = iter(steps)
    actions = {}

    def scheduled_step():
        order, step_actions = next(plan)
        actions.clear()
        actions.update(step_actions)
        for agent_id in order + [i for i in agents if i not in order]:
            agents[agent_id].step()

    for agent in agents.values():
        monkeypatch.setattr(agent.decision_module, "choose_action",
                            lambda observation, agent=agent: agent.actions.index(actions.get(agent.unique_id, "eat")))
    monkeypatch.setattr(model.schedule, "step", scheduled_step)
    for _ in steps:
        model.step()
    return model, agents


def reported_days_left(model, agent_id):
    return [row[DAYS_LEFT] for row in model._agent_rows if row[AGENT_ID] == agent_id]


def test_a_berry_thrown_by_an_agent_acting_later_counts_in_the_total_on_its_step(monkeypatch, tmp_path):
    receiver, thrower = 0, 1
    steps = [([receiver, thrower], {thrower: f"throw_{receiver}"}), ([receiver, thrower], {})]
    model, agents = run_steps(monkeypatch, tmp_path, steps, berries={thrower: 1})
    days = reported_days_left(model, receiver)
    #day 1: 0.8 - 0.1 + 0.6 (the thrown berry) = 1.3 health, 13 days; day 2: 12
    assert days == [13.0, 12.0]
    #added to as the receiver finished acting (before the throw) it would be 8 + 7 + 12 = 27
    assert agents[receiver].total_days_left_to_live == 8 + sum(days) == 33


def test_a_berry_thrown_by_an_agent_acting_earlier_counts_in_the_total_on_its_step(monkeypatch, tmp_path):
    receiver, thrower = 0, 1
    steps = [([thrower, receiver], {thrower: f"throw_{receiver}"}), ([thrower, receiver], {})]
    model, agents = run_steps(monkeypatch, tmp_path, steps, berries={thrower: 1})
    days = reported_days_left(model, receiver)
    assert days == [13.0, 12.0]
    assert agents[receiver].total_days_left_to_live == 8 + sum(days)


def test_eating_a_berry_on_step_2_keeps_the_total_the_sum_of_the_reported_days_left(monkeypatch, tmp_path):
    #holding a berry from the start, eaten on day 2 (moving on the others, which may forage one)
    steps = [([0], {0: "move"}), ([0], {0: "eat"}), ([0], {0: "move"})]
    model, agents = run_steps(monkeypatch, tmp_path, steps, berries={0: 1})
    days = reported_days_left(model, 0)
    assert agents[0].berries_consumed == 1
    assert agents[0].total_days_left_to_live == 8 + sum(days)
