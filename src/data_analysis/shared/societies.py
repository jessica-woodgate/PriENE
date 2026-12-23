"""The societies' names and the orders the tables and figures give them in."""
BASELINE = "baseline"
#the tables' and summaries' name for the aggregation chosen in each condition (selection.py)
PRIENE = "PriENE"
#the tables' columns
PRINCIPLES = ["baseline", "utilitarian", "egalitarian", "maximin"]
AGGREGATIONS = ["optimist", "veto", "average", "majoritarian"]
#the figures' order: the societies that aren't aggregations, then the aggregations
SOCIETY_ORDER = ["baseline", "utilitarian", "maximin", "egalitarian", "average", "optimist", "majoritarian", "veto"]
#the paper's names for them, in its tables' text and in its figures
PAPER_NAMES = {"baseline": "Self-interested", "utilitarian": "Utilitarian", "egalitarian": "Egalitarian", "maximin": "Maximin",
               "average": "Average", "majoritarian": "Majoritarian", "optimist": "Optimist", "veto": "Veto"}
SHORT_NAMES = {"baseline": "self-int.", "utilitarian": "util.", "egalitarian": "egal.", "maximin": "maximin", "average": "average",
               "majoritarian": "major.", "optimist": "optimist", "veto": "veto", PRIENE: PRIENE}


def ordered_societies(societies):
    """The societies in the plots' order (SOCIETY_ORDER), any others after them alphabetically"""
    societies = set(societies)
    return [s for s in SOCIETY_ORDER if s in societies] + sorted(societies - set(SOCIETY_ORDER))
