"""
A condition, declared once (docs/run_interface.md §2.2): its flag, prompt, YAML key, validation, the summary, run.json, describe and
its name part all come from this declaration.

A field's default, bounds and whether it applies may depend on the other fields' values (a function of them), e.g. groups at most
num_agents, layout only for a mixed society, the commons' carrying capacity from the grid.
"""
from dataclasses import dataclass, field

KINDS = {"int": int, "float": float, "bool": bool, "str": str}


def _value(given, values):
    return given(values) if callable(given) else given


@dataclass(frozen=True)
class Field:
    name: str
    kind: str                       # int, float, bool or str
    default: object = None          # a value, or a function of the other fields' values
    choices: tuple = None           # the allowed values (or a function of the other fields' values)
    minimum: object = None          # a number, or a function of the other fields' values
    maximum: object = None
    exclusive_minimum: bool = False
    help: str = ""
    prompt: str = ""
    modes: tuple = ("train", "test")
    applies: object = None          # a function of the other fields' values: whether the field applies (None: always)
    part: str = "scenario"          # where it goes in a RunConfig: scenario (ScenarioConfig.fields), society, episodes, seeds, ...
    key: str = None                 # its name in that part, if not the field's (e.g. Fruit Market's players is society.num_agents)
    cli: str = None                 # its run.py flag, if not --<name> (e.g. agent_types is --agent-type)

    @property
    def flag(self):
        return self.cli or "--" + self.name.replace("_", "-")

    def text(self, value):
        """A value as its flag takes it (y or n for a bool)"""
        return "y" if value is True else "n" if value is False else str(value)

    @property
    def path(self):
        """Where the value goes in a RunConfig: (part, key)"""
        return self.part, self.key or self.name

    def applies_to(self, values, mode):
        return mode in self.modes and (self.applies is None or bool(self.applies(values)))

    def default_for(self, values):
        return _value(self.default, values)

    def choices_for(self, values):
        return None if self.choices is None else tuple(_value(self.choices, values))

    def bounds_for(self, values):
        return _value(self.minimum, values), _value(self.maximum, values)

    def parse(self, text):
        """A value from text (a flag, a prompt's answer or YAML): y/n, yes/no and true/false for bools"""
        if isinstance(text, KINDS[self.kind]) and not (self.kind == "int" and isinstance(text, bool)):
            return text
        if self.kind == "bool":
            word = str(text).strip().lower()
            if word in ("y", "yes", "true", "1"):
                return True
            if word in ("n", "no", "false", "0"):
                return False
            raise ValueError(f"{self.flag} must be y or n, not {text!r}")
        if self.kind == "int" and isinstance(text, float) and text.is_integer():
            return int(text)
        try:
            return KINDS[self.kind](str(text).strip())
        except ValueError:
            raise ValueError(f"{self.flag} must be {'a whole number' if self.kind == 'int' else 'a number' if self.kind == 'float' else 'text'}, "
                             f"not {text!r}") from None

    def problem(self, value, values):
        """What's wrong with value for this field, given the other fields' values (None: nothing)"""
        choices = self.choices_for(values)
        if choices is not None and value not in choices:
            return f"{self.flag} {value!r} isn't one of {list(choices)}"
        low, high = self.bounds_for(values)
        if low is not None and (value < low or (self.exclusive_minimum and value == low)):
            return f"{self.flag} {value} must be {'more than' if self.exclusive_minimum else 'at least'} {low}"
        if high is not None and value > high:
            return f"{self.flag} {value} must be at most {high}"
        return None

    def describe_allowed(self, values):
        choices = self.choices_for(values)
        if choices is not None:
            return ", ".join("y" if c is True else "n" if c is False else str(c) for c in choices)
        low, high = self.bounds_for(values)
        if low is None and high is None:
            return "y, n" if self.kind == "bool" else "any"
        if high is None:
            return f"{'>' if self.exclusive_minimum else '>='} {low}"
        return f"{low} to {high}"
