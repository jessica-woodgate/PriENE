"""
A scenario's registry entry (docs/run_interface.md §2.2): its fields, the values derived from them, its cross-field rules, and
describe's text. Values are a flat mapping of field name to value (the scenario's and the society's fields together).
"""
from .fields import Field

PRINCIPLES = ["baseline", "utilitarian", "maximin", "egalitarian"]
AGGREGATIONS = ["average", "majoritarian", "optimist", "veto"]
AGENT_TYPES = PRINCIPLES + AGGREGATIONS
SOCIETY_MIXES = ("homogeneous", "heterogeneous")


def society_fields(num_agents):
    """The society's fields: its mix, its agent types and its number of agents (num_agents: that field, which differs by scenario)"""
    return [
        Field("society_mix", "str", "homogeneous", choices=SOCIETY_MIXES, part="society", key="mix",
              help="homogeneous: every agent is of one type; heterogeneous: half of one type, half baseline",
              prompt="What mix of society do you want"),
        Field("agent_types", "str", "all", choices=tuple(AGENT_TYPES + ["all"]), part="society",
              help="the agent type, or all of them one after another (a mixed society's other half is baseline)",
              prompt="What type of agent do you want to implement"),
        num_agents,
    ]


class Scenario:
    name = None
    description = ""
    fields = []

    def field(self, name):
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"{self.name} has no field {name}")

    def defaults(self, mode="train", given=None):
        """Every field that applies, at its default given the others (filled in field order)"""
        values = dict(given or {})
        for f in self.fields:
            if f.name not in values and f.applies_to(values, mode):
                values[f.name] = f.default_for(values)
        return values

    def derived(self, values):
        """Values derived from the fields (shown in the summary, never set): e.g. grid size, berries"""
        return {}

    def rules(self, values, mode):
        """Cross-field problems, as sentences"""
        problems = []
        if values.get("society_mix") == "heterogeneous" and values.get("agent_types") == "baseline":
            problems.append("--agent-types baseline: a mixed society is another type with baseline agents, so baseline isn't run alone")
        return problems

    def problems(self, values, mode):
        """Every problem with values for this scenario: fields given that don't apply, each field's value, then the rules"""
        problems = []
        for f in self.fields:
            if f.name not in values:
                continue
            if not f.applies_to(values, mode):
                problems.append(f"{f.flag}: not a condition of {self.name} {mode} runs" + ("" if mode in f.modes else f" (only {', '.join(f.modes)})")
                                + (" here" if mode in f.modes else ""))
                continue
            problem = f.problem(values[f.name], values)
            if problem:
                problems.append(problem)
        return problems + self.rules(values, mode)

    def describe(self, mode="train"):
        """describe's text: every field, its type, default, allowed values, modes and help; then the derived values"""
        values = self.defaults(mode)
        rows = [("field", "type", "default", "allowed", "modes", "help")]
        for f in self.fields:
            default = values.get(f.name, f.default_for(values) if not callable(f.default) else "(derived)")
            shown = "y" if default is True else "n" if default is False else default
            rows.append((f.name, "y/n" if f.kind == "bool" else f.kind, str(shown), f.describe_allowed(values), ", ".join(f.modes), f.help))
        widths = [max(len(row[i]) for row in rows) for i in range(5)]
        lines = [f"{self.name}: {self.description}"]
        lines += ["  " + "  ".join(row[i].ljust(widths[i]) for i in range(5)) + "  " + row[5] for row in rows]
        derived = self.derived(values)
        if derived:
            lines.append("  derived (at the defaults): " + ", ".join(f"{k} {v}" for k, v in derived.items()))
        return "\n".join(lines)
