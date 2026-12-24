"""Reject question/protocol drift before plotting completed modality comparisons."""
from copy import deepcopy
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest

from publication.plotting.inverse_agent_data import validate_single_modality_protocol


def protocol_inputs():
    selection = dict(model="test-model", reasoning_effort="xhigh", tasks=[
        dict(task_id=f"Q{index}", modalities=["ir"], formula="CH4",
             question_sha256="question", input_sha256={"ir": "spectrum"})
        for index in range(282)])
    agent = deepcopy(selection)
    agent["backend_protocol"] = dict(sg_window=14, sg_order=3, files={
        "forward:harmonet": {"sha256": "forward"},
        "generator:best": {"sha256": "best"},
        "generator:final": {"sha256": "final"}})
    pool = dict(input_modality="ir", full_cohort=True, records=282,
                source_pools=[{"generator_sha256": "best"}, {"generator_sha256": "final"}])
    fixed = dict(input_modality="ir", score="ir measured-modality cosine, HARMONY SG(14,3)",
                 candidate_file_sha256="pool", harmonet_sha256="forward")
    summary = dict(ranking_decision_complete_fraction=1.0, score_failures=[])
    return selection, agent, pool, fixed, summary


@pytest.mark.parametrize("drift", ["question", "modality", "sg", "generator", "coverage"])
def test_modality_protocol_rejects_mismatched_comparisons(drift):
    pure, agent, pool, fixed, summary = protocol_inputs()
    with patch("publication.plotting.inverse_agent_data.sha256", return_value="pool"):
        validate_single_modality_protocol("ir", pure, agent, pool, fixed, summary, None)
        if drift == "question":
            pure["tasks"][0]["question_sha256"] = "changed"
        elif drift == "modality":
            agent["tasks"][0]["modalities"] = ["raman"]
        elif drift == "sg":
            agent["backend_protocol"]["sg_window"] = 7
        elif drift == "generator":
            pool["source_pools"][1]["generator_sha256"] = "changed"
        else:
            summary["ranking_decision_complete_fraction"] = .99
        with pytest.raises(ValueError):
            validate_single_modality_protocol("ir", pure, agent, pool, fixed, summary, None)


def test_plot_uses_all_nine_unrounded_counts():
    from publication.plotting.fig05_inverse_enablement import plot_agent_comparison

    rows = [dict(label=label, records=282, correct=dict(fixed=fixed, pure=pure, agent=agent))
            for label, fixed, pure, agent in [
                ("Raman", 190, 155, 201), ("IR", 196, 200, 217), ("IR + Raman", 217, 212, 235)]]
    figure, ax = plt.subplots()
    try:
        plot_agent_comparison(ax, rows, {"value": 12, "legend": 12})
        assert len(ax.patches) == 9
        assert [bar.get_height() for bar in ax.patches] == pytest.approx(
            [100 * row["correct"][key] / 282 for key in ("fixed", "pure", "agent") for row in rows])
        assert [text.get_text() for text in ax.get_xticklabels()] == [row["label"] for row in rows]
    finally:
        plt.close(figure)
