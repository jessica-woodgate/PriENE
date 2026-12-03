"""Summaries' tables, as every sweep summary writes them (the engine's, harvest's steps and Fruit Market's)"""
import math


def cell(value, digits=4):
    """A table cell: a float to digits significant figures (blank if NaN), anything else as text (| replaced, as it splits cells)"""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.{digits}g}"
    return str(value).replace("|", "/")


def markdown_table(frame, digits=4):
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v, digits) for v in row) + " |" for row in frame.itertuples(index=False)])
