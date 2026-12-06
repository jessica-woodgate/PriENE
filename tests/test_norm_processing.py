"""The shared norm processing (src/data_handling/norm_processing.py), with harvest's rules for which norms are cooperative and ignored"""
from src.data_handling.norm_processing import NormProcessing
from src.harvest.data_handling.data_analysis import HARVEST_NORMS


def harvest_norm_processing():
    return NormProcessing(**HARVEST_NORMS)

NORM = "IF,low health,THEN,eat"


def norm_entry(numerosity, **held):
    return {NORM: {"reward": 1, "numerosity": numerosity, "fitness": 1, "adoption": 4, **held}}


def test_merge_norms_summarises_days_held_across_episodes(tmp_path):
    data = {"1": [norm_entry(2, first_day_held=10, last_day_held=50, days_held=40)],
            "2": [norm_entry(3, first_day_held=20, last_day_held=200, days_held=150)]}
    merged = harvest_norm_processing()._merge_norms(data, str(tmp_path / "out"))[NORM]
    assert merged["numerosity"] == 5 and merged["num_instances_across_episodes"] == 2
    assert merged["total_days_held"] == 190
    assert merged["mean_days_held"] == 95
    assert merged["mean_first_day_held"] == 15
    assert merged["mean_last_day_held"] == 125
    assert not {"instances_held", "sum_first_day_held", "sum_last_day_held"} & merged.keys()
    cooperative = harvest_norm_processing()._get_cooperative_norms({"IF,high health,THEN,throw": merged}, str(tmp_path / "out"))
    assert cooperative.loc[0, "mean_days_held"] == 95


def test_merge_norms_without_days_held_fields(tmp_path):
    """Emerged norms files from runs before held days were tracked"""
    merged = harvest_norm_processing()._merge_norms({"1": [norm_entry(2)], "2": [norm_entry(3)]}, str(tmp_path / "out"))[NORM]
    assert merged == {"reward": 2, "numerosity": 5, "fitness": 2, "adoption": 8, "num_instances_across_episodes": 2}


def test_merged_norms_stay_one_json_document_when_written_again(tmp_path):
    """Analysing again into the same folder replaces the merged norms (code review B8)"""
    import json
    out = str(tmp_path / "out")
    harvest_norm_processing()._merge_norms({"1": [norm_entry(2)]}, out)
    harvest_norm_processing()._merge_norms({"1": [norm_entry(3)]}, out)
    with open(out + "_merged.json") as file:
        assert json.load(file)[NORM]["numerosity"] == 3
