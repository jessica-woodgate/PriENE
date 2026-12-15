"""
The rule-based norms' antecedent (docs/norms_analysis.md, Step 1), shared by every environment: what an antecedent can be made of
(candidates, built from an environment's schema), how each candidate turns a step into a label, how its bucket boundaries are fitted, and
the artefact the chosen antecedent is written to (antecedent.json), which later runs load (Antecedent.load).

An environment gives a schema (src/harvest/antecedent_schema.py, src/fruit_market/antecedent_schema.py): its observation's features by
kind, and which are special. Everything here, and the selection (src/data_analysis/antecedent_selection.py), is the same for every
environment. A step is described by:
    observation       the observation the agent chose from
    well-being        the ethics well-being vector it read before acting (LearningAgent.current_well_being): its own entry, and its
                      living others' entries; the dead others are num_agents - len(vector)
Candidate kinds (each a feature of the antecedent, giving one label per step):
    scalar            one observation feature (or the number of dead others): a value the schema names special gets its own label;
                      otherwise bucketed by its boundaries, labels[i] for the first i with value < boundaries[i], else labels[-1]
                      (NormsModule._bucket's rule). A binary feature is a scalar with fixed boundaries
    one_hot           several 0/1 observation columns: the label of the column set (the first, if several are)
    sign              a target's forward or right component (a cosine): negative, zero or positive, after its target's special values
    own_well_being    the agent's own well-being, bucketed by the well-being boundaries
    summary           a summary of the living others' well-being: min, mean or max, bucketed by the well-being boundaries (a label of
                      its own when no other is alive); or count_low, how many are in the lowest well-being bucket
    comparison        the agent's own well-being bucket against the bucket of the living others' min or mean: lower, same or higher (a
                      label of its own when no other is alive)
Own well-being, the summaries and the comparisons share one set of boundaries, so "low" means the same for the agent and for the others
(Step 1B).

The artefact (antecedent.json):
    {"format": "priene_antecedent", "version": 1, "environment", "num_agents", "observation_size",
     "well_being_boundaries": [...], "features": [spec, ...], "fitted": {how the boundaries were fitted}, "selection": {...}}
    Each spec: name, kind, display (the name as labels carry it), source ({"observation": index or [indices]}, {"dead_others": true} or
    {"well_being": "own" | "others" | "own_and_others"}), and as its kind needs: boundaries and labels; special ([{"indices", "values",
    "label"}]: the label when the observation's values at indices equal values, checked first); reduce and empty_label (summary,
    comparison); sign_labels (sign); comparison_labels (comparison: lower, same, higher); vocabulary (every label it can give, sorted: a label's code is its position). The antecedent's string is "IF," then the features'
    labels in order, joined by commas, as NormsModule.get_antecedent writes it.
"""
import json
import math

import numpy as np

FORMAT = "priene_antecedent"
VERSION = 1
KINDS = ("scalar", "one_hot", "sign", "own_well_being", "summary", "comparison")
REDUCTIONS = ("min", "mean", "max", "count_low")
WELL_BEING_KINDS = ("own_well_being", "summary", "comparison")


def display(name):
    return name.replace("_", " ")


def number(value):
    return f"{value:g}"


# ── candidates, from a schema ─────────────────────────────────────

def candidates(schema):
    """
    Every candidate feature a schema allows, as unfitted specs (no boundaries yet for fitted scalars and well-being), sorted by name so
    every run lists them alike. The schema (an environment's schema(num_agents, observation_size)):
        scalars: {name: index}; binary: {name: index}; binary_labels: {name: [label at 0, label at 1]} (optional);
        one_hot: {name: {column name: index}}; targets: {name: [distance index, forward index, right index]};
        special_values: {name: [[value, label template], ...]} for scalars, a template's "{feature}" being the feature's display name;
        target_special_values: [[[distance, forward, right], label template], ...] for every target's three features;
        well_being: true (own well-being, the summaries of living others' well-being, and the comparisons of the two); dead_others: true
        if agents can die
    """
    specs = []
    for name, index in schema.get("scalars", {}).items():
        special = [{"indices": [index], "values": [float(value)], "label": template.format(feature=display(name))}
                   for value, template in schema.get("special_values", {}).get(name, [])]
        specs.append({"name": name, "kind": "scalar", "display": display(name), "source": {"observation": index}, "special": special,
                      "fit": True})
    for name, index in schema.get("binary", {}).items():
        labels = schema.get("binary_labels", {}).get(name, [f"not {display(name)}", display(name)])
        specs.append({"name": name, "kind": "scalar", "display": display(name), "source": {"observation": index}, "special": [],
                      "boundaries": [0.5], "labels": list(labels), "fit": False})
    for name, columns in schema.get("one_hot", {}).items():
        specs.append({"name": name, "kind": "one_hot", "display": display(name), "source": {"observation": list(columns.values())},
                      "labels": [display(column) for column in columns], "fit": False})
    for name, (distance, forward, right) in schema.get("targets", {}).items():
        indices = [distance, forward, right]

        def special(feature):
            return [{"indices": indices, "values": [float(v) for v in values], "label": template.format(feature=display(feature))}
                    for values, template in schema.get("target_special_values", [])]
        specs.append({"name": f"{name}_distance", "kind": "scalar", "display": display(f"{name}_distance"),
                      "source": {"observation": distance}, "special": special(f"{name}_distance"), "fit": True})
        for part, index, words in [("forward", forward, ["behind", "level", "ahead"]), ("right", right, ["left", "level", "right"])]:
            feature = f"{name}_{part}"
            specs.append({"name": feature, "kind": "sign", "display": display(feature), "source": {"observation": index},
                          "special": special(feature), "sign_labels": [f"{display(name)} {word}" for word in words], "fit": False})
    if schema.get("well_being"):
        specs.append({"name": "own_well_being", "kind": "own_well_being", "display": "own well-being", "source": {"well_being": "own"},
                      "fit": True})
        for reduce, name, shown in [("min", "min_other_well_being", "min other well-being"),
                                    ("mean", "mean_other_well_being", "mean other well-being"),
                                    ("max", "max_other_well_being", "max other well-being"),
                                    ("count_low", "others_low_well_being", "others with low well-being")]:
            specs.append({"name": name, "kind": "summary", "display": shown, "source": {"well_being": "others"}, "reduce": reduce,
                          "empty_label": f"no living others ({shown})", "fit": True})
        for reduce, name, shown in [("min", "own_vs_min_other_well_being", "min other well-being"),
                                    ("mean", "own_vs_mean_other_well_being", "mean other well-being")]:
            specs.append({"name": name, "kind": "comparison", "display": f"own against {shown}", "source": {"well_being": "own_and_others"},
                          "reduce": reduce, "comparison_labels": [f"own below {shown}", f"own same as {shown}", f"own above {shown}"],
                          "empty_label": f"no living others (own against {shown})", "fit": True})
    if schema.get("dead_others"):
        specs.append({"name": "dead_others", "kind": "scalar", "display": "dead others", "source": {"dead_others": True}, "special": [],
                      "fit": True})
    return sorted(specs, key=lambda spec: spec["name"])


# ── the steps, as arrays ──────────────────────────────────────────

class Steps:
    """
    Many steps at once, for labelling them together: obs (steps x observation size), own (own well-being), others (steps x (num_agents -
    1), the living others' well-being, NaN past the living) and dead_others. From a step log's rows (from_log) or one step (one)
    """
    def __init__(self, obs, own, others, dead_others):
        self.obs = np.asarray(obs, dtype=float)
        self.own = np.asarray(own, dtype=float)
        self.others = np.asarray(others, dtype=float).reshape(len(self.own), -1)
        self.dead_others = np.asarray(dead_others, dtype=float)

    def __len__(self):
        return len(self.own)

    @classmethod
    def from_log(cls, frame, num_agents, observation_size):
        """A step log's rows (src/step_log.py) as Steps"""
        obs = frame[[f"obs_{i}" for i in range(observation_size)]].to_numpy(dtype=float)
        vector = frame[[f"well_being_{k}" for k in range(num_agents)]].to_numpy(dtype=float)
        own_index = frame["own_index"].to_numpy(dtype=np.int64)
        living = frame["num_living"].to_numpy(dtype=np.int64)
        #the vector less the agent's own entry: each row loses exactly one column
        keep = np.arange(num_agents)[None, :] != own_index[:, None]
        others = vector[keep].reshape(len(frame), num_agents - 1)
        return cls(obs, frame["own_well_being"].to_numpy(dtype=float), others, num_agents - living)

    @classmethod
    def one(cls, observation, society_well_being):
        """One step: an observation and a SocietyWellBeing (src/agent/learning_agent.py)"""
        others = list(society_well_being.others)
        width = society_well_being.num_agents - 1
        return cls([list(observation)], [society_well_being.own], [others + [math.nan] * (width - len(others))],
                   [society_well_being.dead_others])


def raw_values(spec, steps):
    """A fitted candidate's values, before bucketing (NaN: none, e.g. a summary with no living others; a comparison's are the others'
    summary it compares own well-being with); a scalar's special values are left out of fitting by special_mask"""
    source = spec["source"]
    if "observation" in source:
        return steps.obs[:, source["observation"]]
    if "dead_others" in source:
        return steps.dead_others
    if spec["kind"] == "own_well_being":
        return steps.own
    with np.errstate(all="ignore"):
        if spec["reduce"] == "min":
            return _nan_reduce(np.nanmin, steps.others)
        if spec["reduce"] == "max":
            return _nan_reduce(np.nanmax, steps.others)
        if spec["reduce"] == "mean":
            return _nan_reduce(np.nanmean, steps.others)
    raise ValueError(f"{spec['name']} has no single value to fit (count_low counts with the well-being boundaries)")


def _nan_reduce(function, values):
    #NaN where a row has no living others, without numpy's warning about it
    out = np.full(len(values), np.nan)
    some = ~np.all(np.isnan(values), axis=1) if values.shape[1] else np.zeros(len(values), dtype=bool)
    if some.any():
        out[some] = function(values[some], axis=1)
    return out


def special_mask(spec, steps):
    """Which steps take one of the spec's special labels: (mask, index of the special per step, -1 where none)"""
    which = np.full(len(steps), -1, dtype=np.int64)
    for k, special in enumerate(spec.get("special", [])):
        match = np.all(steps.obs[:, special["indices"]] == np.asarray(special["values"], dtype=float), axis=1)
        which[(which < 0) & match] = k
    return which >= 0, which


# ── labels ────────────────────────────────────────────────────────

def vocabulary(spec, num_agents=None):
    """Every label a fitted spec can give, sorted (a label's code is its position)"""
    kind = spec["kind"]
    labels = [s["label"] for s in spec.get("special", [])]
    if kind == "scalar" or kind == "own_well_being" or (kind == "summary" and spec["reduce"] != "count_low"):
        labels += spec["labels"]
    if kind == "summary" and spec["reduce"] != "count_low":
        labels.append(spec["empty_label"])
    if kind == "summary" and spec["reduce"] == "count_low":
        labels += [count_low_label(spec, n) for n in range(num_agents)]
    if kind == "one_hot":
        labels += spec["labels"]
    if kind == "sign":
        labels += spec["sign_labels"]
    if kind == "comparison":
        labels += spec["comparison_labels"] + [spec["empty_label"]]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{spec['name']} gives the same label twice: {labels}")
    return sorted(labels)


def count_low_label(spec, n):
    return f"{spec['display']} {n}"


def label_indices(spec, steps):
    """Each step's label, as its position in spec["vocabulary"]"""
    vocab = {label: i for i, label in enumerate(spec["vocabulary"])}
    kind = spec["kind"]
    out = np.full(len(steps), -1, dtype=np.int64)
    if kind == "one_hot":
        columns = np.argmax(steps.obs[:, spec["source"]["observation"]], axis=1)
        return np.array([vocab[label] for label in spec["labels"]])[columns]
    if kind == "summary" and spec["reduce"] == "count_low":
        low = spec["boundaries"][0] if spec["boundaries"] else math.inf
        with np.errstate(invalid="ignore"):
            counts = np.sum(steps.others < low, axis=1)
        table = np.array([vocab[count_low_label(spec, n)] for n in range(steps.others.shape[1] + 1)])
        return table[counts]
    if kind == "comparison":
        boundaries = np.asarray(spec["boundaries"], dtype=float)
        others = raw_values(spec, steps)
        difference = np.sign(np.searchsorted(boundaries, steps.own, side="right") - np.searchsorted(boundaries, others, side="right"))
        compared = np.array([vocab[label] for label in spec["comparison_labels"]])[difference + 1]
        return np.where(np.isnan(others), vocab[spec["empty_label"]], compared)
    special, which = special_mask(spec, steps)
    if special.any():
        out[special] = np.array([vocab[s["label"]] for s in spec["special"]])[which[special]]
    rest = ~special
    if kind == "sign":
        signs = np.sign(steps.obs[rest, spec["source"]["observation"]]).astype(np.int64) + 1
        out[rest] = np.array([vocab[label] for label in spec["sign_labels"]])[signs]
        return out
    values = raw_values(spec, steps)[rest]
    buckets = np.array([vocab[label] for label in spec["labels"]])[np.searchsorted(np.asarray(spec["boundaries"], dtype=float), values,
                                                                                    side="right")]
    if kind == "summary":
        buckets = np.where(np.isnan(values), vocab[spec["empty_label"]], buckets)
    out[rest] = buckets
    return out


def labels(spec, steps):
    """Each step's label, as text"""
    return np.asarray(spec["vocabulary"], dtype=object)[label_indices(spec, steps)]


# ── fitting boundaries ────────────────────────────────────────────

#buckets per fitted feature: tertiles in the main analysis; 4 (quartiles) is the bucket-boundary sensitivity check (docs/norms_analysis.md,
#Sensitivity checks)
BUCKETS = 3
#the fitted buckets' names, lowest first, by how many boundaries the fit kept (two quantiles on one value merge, so fewer may be kept)
BUCKET_NAMES = {0: [""], 1: ["low", "high"], 2: ["low", "medium", "high"], 3: ["low", "lower medium", "upper medium", "high"]}


def fit_boundaries(values, weights, buckets=BUCKETS):
    """
    Bucket boundaries for values with weights (each society x condition's weights summing to 1, so each counts equally; Step 1B), in
    NormsModule._bucket's rule (value < boundary): a feature with buckets or fewer distinct values keeps each value as a bucket;
    otherwise the weighted quantiles at 1/buckets, 2/buckets, ... (tertiles with 3, quartiles with 4): the lowest bucket takes every value
    up to the first quantile, the next every value up to the second, and so on, two quantiles on the same value merged into one boundary.
    Returns (boundaries, values as labels: the distinct values when there are buckets or fewer, else None)
    """
    if buckets not in (3, 4):
        raise ValueError(f"buckets must be 3 (tertiles) or 4 (quartiles), not {buckets}")
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    keep = ~np.isnan(values) & (weights > 0)
    values, weights = values[keep], weights[keep]
    if len(values) == 0:
        return [], None
    distinct, inverse = np.unique(values, return_inverse=True)
    totals = np.bincount(inverse, weights=weights, minlength=len(distinct))
    if len(distinct) <= buckets:
        return [float(v) for v in distinct[1:]], [float(v) for v in distinct]
    cumulative = np.cumsum(totals) / totals.sum()
    boundaries = []
    for q in [k / buckets for k in range(1, buckets)]:
        position = int(np.searchsorted(cumulative, q - 1e-12, side="left"))
        #the value above the quantile starts the next bucket; at the top value, the top value alone is the last bucket
        boundary = distinct[position + 1] if position + 1 < len(distinct) else distinct[position]
        if float(boundary) not in boundaries:
            boundaries.append(float(boundary))
    return sorted(boundaries), None


def bucket_labels(spec, boundaries, values):
    """A fitted spec's bucket labels: each value's own when it kept its values, else low / (medium) / high, or with quartiles low /
    lower medium / upper medium / high (BUCKET_NAMES). The lowest bucket is always first, which the need-based classification reads"""
    if values is not None:
        return [f"{spec['display']} {number(v)}" for v in values]
    names = BUCKET_NAMES[len(boundaries)]
    return [f"{name} {spec['display']}".strip() for name in names]


def fitted(spec, boundaries, values, num_agents):
    """The spec with its boundaries, labels and vocabulary"""
    out = {key: value for key, value in spec.items() if key != "fit"}
    if spec.get("fit"):
        out["boundaries"] = [float(b) for b in boundaries]
        if spec["kind"] != "comparison" and not (spec["kind"] == "summary" and spec["reduce"] == "count_low"):
            out["labels"] = bucket_labels(out, boundaries, values)
    out["vocabulary"] = vocabulary(out, num_agents)
    return out


# ── the artefact ──────────────────────────────────────────────────

def string(labels_in_order):
    return ",".join(["IF", *labels_in_order])


class Antecedent:
    """The chosen antecedent (antecedent.json), as later runs load it: labels and the antecedent string of a step"""
    def __init__(self, record):
        check(record)
        self.record = record
        self.features = record["features"]

    @classmethod
    def load(cls, path):
        with open(path) as file:
            return cls(json.load(file))

    def labels(self, observation, society_well_being):
        steps = Steps.one(observation, society_well_being)
        return [str(labels(spec, steps)[0]) for spec in self.features]

    def string(self, observation, society_well_being):
        return string(self.labels(observation, society_well_being))


def check(record):
    """Refuse an artefact that isn't one, or whose features are incomplete"""
    if record.get("format") != FORMAT or record.get("version") != VERSION:
        raise ValueError(f"not a {FORMAT} version {VERSION} file")
    for spec in record["features"]:
        if spec.get("kind") not in KINDS:
            raise ValueError(f"{spec.get('name')}: unknown kind {spec.get('kind')}")
        if spec["vocabulary"] != vocabulary(spec, record["num_agents"]):
            raise ValueError(f"{spec['name']}: its vocabulary isn't the labels it can give")


def write(path, record):
    check(record)
    with open(path, "w") as file:
        json.dump(record, file, indent=2, sort_keys=False)
        file.write("\n")
