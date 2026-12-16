"""Check the cap ladder and the signed full-precision probe decomposition."""

import numpy as np
import pytest

from shared_test_units.fourier_cap_scan import (
    CAPS,
    REFERENCE_CAP,
    cap_setting,
    score_components,
    summarize_scores,
)


def test_cap_ladder_and_engine_settings():
    assert CAPS == (800, 1200, 1600, 2000, 2400, 2800,
                    3200, 3600, 4000, 4400, 4800)
    assert REFERENCE_CAP == 5000
    assert cap_setting((225, 150, 0, 5), 4800) == (4800, 150, 0, 5)
    assert cap_setting((225, 4000, 1, 2), 4800) == (4800, 4800, 1, 2)
    assert cap_setting((225, 4000, 1, 2), 5000) == (5000, 5000, 1, 2)
    with pytest.raises(ValueError, match="engine"):
        cap_setting((225, 4000, 3, 2), 5000)


def test_signed_cross_and_full_masked_precision():
    # Shear is inert. The gs/gg covariance coupling makes the cross term
    # negative even though each component's own distance is positive.
    precision = np.array([
        [0., 0., 0., 0.],
        [0., 2., -0.5, 0.],
        [0., -0.5, 3., 0.],
        [0., 0., 0., 0.],
    ])
    differences = np.array([[[0., 1., 2., 0.]]])
    scores = score_components(differences, precision, (1, 1, 2))
    np.testing.assert_allclose(scores[0, 0], (12., 12., 2., -2.))
    groups = ["focused"]
    summary = summarize_scores(scores, groups)
    assert summary["focused"]["count"] == 1
    np.testing.assert_allclose(summary["focused"]["maximum"][0],
                               (12., 12., 2., -2.))


def test_shear_change_is_rejected():
    precision = np.eye(3)
    differences = np.array([[[1., 0., 0.]]])
    with pytest.raises(AssertionError, match="cosmic shear"):
        score_components(differences, precision, (1, 1, 1))


def test_cap_display_keeps_results_and_hides_per_rank_details(capsys):
    """Keep diagnostic libraries and worker progress in the tee log."""
    from shared_test_units.terminal_output import show_step

    show_step(
        stage=2,
        name="fourier_cap_preflight",
        ranks=6,
        lines=["ldd CosmoLike /path\n", "OpenMP rank 3\t{}\n",
               "OpenMP checked 6 ranks × 15 cores.\n"],
    )
    shown = capsys.readouterr().out.splitlines()
    assert shown[1:] == ["\tOpenMP checked 6 ranks × 15 cores."]

    lines = [
        "rank 0: point 1/75\n",
        "Resolved CAMB: {}\n",
        "cap_800\t0.03\t0.25\n",
        "First focused cap with all Δχ² < 0.2\t800\n",
        "RuntimeError: changed precision\n",
    ]
    show_step(stage=2, name="fourier_cap_scan", ranks=6, lines=lines)
    text = capsys.readouterr().out
    assert "point 1/75" not in text and "Resolved CAMB" not in text
    assert "800" in text and "0.030" in text and "0.25" in text
    assert "First focused ℓ_max with all Δχ² < 0.2\t800" in text
    assert "RuntimeError: changed precision" in text
