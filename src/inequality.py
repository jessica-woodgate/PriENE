"""
The Gini coefficient, the one implementation every environment's models and the analysis use (harvest's episode reports and M1, Fruit
Market's episode reports, the paper's per-experiment analysis)
"""


def gini(values):
    """
    Gini coefficient of values (0 = all equal); 0 when they sum to 0 (or there are none)
    """
    x = sorted(values)
    s = sum(x)
    if s == 0:
        return 0
    n = len(x)
    b = sum(xi * (n - i) for i, xi in enumerate(x)) / (n * s)
    return 1 + (1 / n) - 2 * b
