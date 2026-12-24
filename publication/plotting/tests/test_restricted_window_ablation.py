"""Restricted-window losses preserve pairing, molecular weights and signs."""
import numpy as np
import pandas as pd

from publication.plotting.supplement.restricted_window_ablation import summarize_losses


def test_repeated_measurements_do_not_overweight_one_molecule():
    rows = pd.DataFrame({
        "modality": ["IR"] * 3, "molecule_id": ["A", "A", "B"],
        "full_cosine": [.8, .8, .8], "graph_cosine": [.7, .5, .9],
        "harmonic_cosine": [.9, .9, .9], "metadata_cosine": [.8, .8, .8],
    })
    result = summarize_losses(rows, replicates=100, seed=624).set_index("information")
    assert result.loc["graph", "records"] == 3
    assert result.loc["graph", "molecules"] == 2
    np.testing.assert_allclose(result.loc["graph", "cosine_loss"], .05)
    np.testing.assert_allclose(result.loc["graph", "record_cosine_loss"], .1)
    np.testing.assert_allclose(result.loc["harmonic", ["cosine_loss", "ci95_low", "ci95_high"]].to_numpy(float), -.1)
    np.testing.assert_allclose(result.loc["metadata", ["cosine_loss", "ci95_low", "ci95_high"]].to_numpy(float), 0)


def test_modalities_are_not_pooled_and_bootstrap_is_reproducible():
    rows = pd.DataFrame({
        "modality": ["IR", "IR", "Raman"], "molecule_id": ["A", "B", "A"],
        "full_cosine": [.9, .9, .9], "graph_cosine": [.8, .6, .5],
        "harmonic_cosine": [.8, .6, .5], "metadata_cosine": [.8, .6, .5],
    })
    first = summarize_losses(rows, replicates=100, seed=624)
    pd.testing.assert_frame_equal(first, summarize_losses(rows, replicates=100, seed=624))
    graph = first[first.information.eq("graph")].set_index("modality")
    np.testing.assert_allclose(graph.loc["IR", "cosine_loss"], .2)
    np.testing.assert_allclose(graph.loc["Raman", "cosine_loss"], .4)
