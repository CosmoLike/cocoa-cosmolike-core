"""Tests of the real-space projection scans and quadratic-bias comparisons."""

import os
from pathlib import Path


def scan_module(name):
    """Import the project's scan without keeping its CLI environment changes."""
    from importlib import import_module

    saved = dict(os.environ)
    try:
        return import_module(name)
    finally:
        os.environ.clear()
        os.environ.update(saved)


def build_nonlimber_checks(u, ci, bias, likelihood):
    """Bind the numerical checks to the project's actual scan drivers.

    Arguments:
      u = project test harness with the run-local input lookup.
      ci = project interface.
      bias = the bias study module, including its published FKEM cap.
      likelihood = 3x2pt likelihood name in the project benchmark.

    Returns the input readers and test functions collected by the project.
    """
    def _ordinary_nonlimber_inputs(
        example,  # path of the CPL benchmark relative to the project's tests folder
        tatt,  # this comparison uses nonlinear alignment
    ):
        """Read the CPL 3x2pt fiducial at ordinary likelihood and CAMB settings.

        The shared tolerance suite calls this function for the configuration
        and the point it evaluates.

        Arguments:
          example = path of the CPL benchmark yaml, relative to the project's
                    tests folder.
          tatt    = True asks for TATT intrinsic alignment; this comparison
                    runs with NLA only, so True fails the assertion below.

        Returns:
          (info, point): the Cobaya input dictionary without its sampler
          block, and the {parameter: value} point of its evaluate override.
        """
        from cobaya.yaml import yaml_load_file

        assert not tatt
        # the run's copy in a run of run_end_to_end.sh (its selections write
        # the benchmark there), else the committed benchmark
        path = u.test_input(example)
        info = yaml_load_file(str(path))
        point = info.pop("sampler")["evaluate"]["override"]
        return info, point


    def _benchmark_nonlimber_settings():
        """Return the non-Limber settings the 3x2pt benchmark runs with.

        The focused non-Limber selection of a test run writes the chosen
        tolerances into the run's copy of this benchmark (u.test_input), so the
        expected values are read here, not written as literals: a new default
        needs no edit of this file.

        Returns:
          ((gg tolerance, gs tolerance), lmax_nonlimber) of the benchmark's
          likelihood block.
        """
        from cobaya.yaml import yaml_load_file

        path = u.test_input("fisher_reference/3x2pt/benchmark.yaml")
        block = yaml_load_file(str(path))["likelihood"][likelihood]
        tolerances = (block["nonlimber_tolerance_gg"], block["nonlimber_tolerance_gs"])
        return tolerances, block["lmax_nonlimber"]

    def test_focused_projection_tolerance():
        """A broad disagreement is advisory and a focused value at the limit fails."""
        import numpy as np
        import pytest
        from .nonlimber_bias import check_focused_agreement

        groups = np.repeat(["prior", "focused"], 25)
        distances = np.zeros(len(groups))
        distances[0] = 1.
        check_focused_agreement(
            distances=distances,
            groups=groups,
            limit=.2,
        )
        distances[-1] = .2
        with pytest.raises(ValueError, match="strictly below"):
            check_focused_agreement(
                distances=distances,
                groups=groups,
                limit=.2,
            )


    def test_svd_nonlinear_bias_white_noise_window():
        """Split the SVD white-noise term at high k and recover ordinary clustering.

        With nonzero quadratic bias, k_cut = 4 h/Mpc near the study cap,
        this projection samples spherical Bessel functions far above the
        turning point in their argument. Check both the spectrum near the cap
        and the angular correlation that sums all retained multipoles.
        """
        import numpy as np
        from shared_test_units.projection_suites import W_GG_SCALE_CUT_PARTITION_RTOL

        (
            info,
            center,
            _,
        ) = bias.configuration(u, mode="svd16")
        (
            model,
            ordinary,
            _,
        ) = bias.model_at_center(
            u=u,
            ci=ci,
            info=info,
            center=center,
        )
        with model:
            # Orders below 249 enter the Bessel table; 249–251 straddle the splice.
            cap = bias.STUDY_CAP
            ells = np.array([100., cap - 2., cap - 1., float(cap), cap + 1.])
            for observable in ("spectrum", "angular correlation"):
                pieces = []
                for cut, keep_ir in (
                    (-1., 1),
                    (4., 1),
                    (4., 0),
                ):
                    if observable == "spectrum":
                        part, _ = ci.C_gg_kwindow_tomo_ells(
                            kmax=cut,
                            keep_ir=keep_ir,
                            ells=ells,
                        )
                    else:
                        part = ci.w_gg_kwindow_tomo(kmax=cut, keep_ir=keep_ir)
                    assert np.isfinite(part).all(), observable
                    pieces.append(part)
                (
                    full,
                    infrared,
                    ultraviolet,
                ) = pieces
                scale = np.abs(infrared) + np.abs(ultraviolet)
                residual = np.abs(infrared + ultraviolet - full)
                assert np.all(residual <= W_GG_SCALE_CUT_PARTITION_RTOL * scale), observable
            np.testing.assert_array_equal(
                ordinary,
                bias.prediction(
                    model=model,
                    ci=ci,
                    point=center,
                ),
            )



    def test_scan_reference_stability():
        """Cap 800 is the reference; the cap-600 row is reported without a verdict."""
        import numpy as np

        scan = scan_module("nonlimber_settings_scan")
        assert 800 == scan.REFERENCE_CAP and 600 == scan.STABILITY_CAP
        settings, reference_index = scan.build_settings(space="real")
        assert {"cap": 800, "gg_tol": 0.0, "gs_tol": 0.0} == settings[reference_index]
        # the two reference caps come last in the cheapest-first order
        order = scan.selection_order(settings=settings)
        caps = [settings[index]["cap"] for index in order[-2:]]
        assert [600, 800] == caps
        stability = settings.index({"cap": 600, "gg_tol": 0.0, "gs_tol": 0.0})
        held = np.array([False, True, False])
        deltas = np.zeros((3, len(settings)))
        deltas[:, stability] = [0.001, 0.5, 0.005]
        lines = scan.reference_stability(settings=settings, deltas=deltas, held=held)
        # the largest value, the median and every point, with no verdict
        assert 2 == len(lines)
        assert "maximum delta chi2 0.5 over the 3 points, median 0.005" in lines[0]
        assert lines[1].endswith("0.001 0.5h 0.005")
        for word in ("passed", "FAILED", "limit"):
            assert word not in " ".join(lines)


    def test_scan_postprocessing_fallback():
        """None passes: broad takes the smallest largest, focused the smallest median."""
        import numpy as np

        scan = scan_module("nonlimber_settings_scan")
        settings, _ = scan.build_settings(space="real")
        # the loosest example: every row is eligible on the broad sample too
        example = {"cap": min(setting["cap"] for setting in settings),
                   "gg_tol": max(setting["gg_tol"] for setting in settings),
                   "gs_tol": max(setting["gs_tol"] for setting in settings)}
        order = scan.selection_order(settings=settings)
        held = np.array([False, False, True])
        deltas = np.ones((3, len(settings)))
        # the first row of the order has the smallest median but the largest
        # value 5; the second and third share the largest value 0.3 and the
        # third has the smaller median
        deltas[:, order[0]] = [5.0, 0.01, 0.01]
        deltas[:, order[1]] = [0.3, 0.3, 0.3]
        deltas[:, order[2]] = [0.3, 0.25, 0.25]
        broad = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                    example=example, bank="broad")
        assert order[2] == broad["chosen"]
        assert "smallest largest delta chi2" in broad["warning"][0]
        # the MCMC rule on the focused sample stays the smallest median
        focused = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                      example=example, bank="focused")
        assert order[0] == focused["chosen"]
        assert "smallest median delta chi2" in focused["warning"][0]


    def test_limber_scan_decision(tmp_path):
        """One point at or above 0.2 keeps the non-Limber calculation; post bounds by MCMC.

        Arguments:
          tmp_path = a new empty folder for this test. pytest passes it
                     because the argument has this name (a pytest fixture).
        """
        import numpy as np

        limber = scan_module("nonlimber_limber_scan")
        # lensing: every point below 0.2, the largest just below; clustering:
        # one point exactly at 0.2 (at or above the limit fails)
        deltas = {
            "adopt_limber_gs": np.array([0.01, 0.199999, 0.05]),
            "adopt_limber_gg": np.array([0.0, 0.2, 0.0]),
        }
        focused = limber.decide(deltas=deltas, bank="focused")
        assert {"adopt_limber_gs": 1, "adopt_limber_gg": 0} == focused
        # broad: the same scores with Limber allowed for both in MCMC give the
        # same answer; an MCMC value 0 keeps 0 even when every point passes
        broad = limber.decide(
            deltas=deltas,
            bank="broad",
            mcmc={"adopt_limber_gs": 1, "adopt_limber_gg": 1},
        )
        assert focused == broad
        passing = {
            "adopt_limber_gs": np.array([0.01, 0.02]),
            "adopt_limber_gg": np.array([0.01, 0.02]),
        }
        bounded = limber.decide(
            deltas=passing,
            bank="broad",
            mcmc={"adopt_limber_gs": 0, "adopt_limber_gg": 1},
        )
        assert {"adopt_limber_gs": 0, "adopt_limber_gg": 1} == bounded
        # refusals: no MCMC value on the broad sample, an unknown sample, a
        # non-finite score
        for bad in (
            {"deltas": passing, "bank": "broad", "mcmc": None},
            {"deltas": passing, "bank": "held", "mcmc": None},
            {"deltas": {"adopt_limber_gs": np.array([np.nan]),
                        "adopt_limber_gg": np.array([0.0])},
             "bank": "focused", "mcmc": None},
        ):
            try:
                limber.decide(**bad)
            except ValueError:
                continue
            raise AssertionError(f"decide accepted {bad}")
        # the record line round trip, read back as the broad run and the
        # installer read it
        text = limber.format_selection(focused)
        assert "adopt_limber_gs 1, adopt_limber_gg 0" == text
        record = tmp_path / limber.RECORD_NAMES["focused"]
        record.write_text("# a header\n" + limber.SELECTION_PREFIXES["focused"] + text + "\n")
        bound, source = limber.mcmc_bound(output_dir=str(tmp_path))
        assert focused == bound and "MCMC decision" in source
        record.unlink()
        bound, source = limber.mcmc_bound(output_dir=str(tmp_path))
        assert {"adopt_limber_gs": 0, "adopt_limber_gg": 0} == bound
        assert "absent" in source and "default" in source


    def test_selected_settings_report(tmp_path):
        """Report mode writes no yaml; --from-report applies it or refuses an edited file.

        Arguments:
          tmp_path = a new empty folder for this test (pytest fixture).
        """
        from .survey_settings import apply_report, apply_settings

        block = ("likelihood", likelihood)
        camb = ("theory", "camb", "extra_args")
        first = tmp_path / "first.yaml"
        second = tmp_path / "second.yaml"
        for path in (first, second):
            path.write_text("theory:\n  camb:\n    extra_args:\n      kmax: 10.0\n"
                            f"likelihood:\n  {likelihood}:\n"
                            "    lmax_nonlimber: 225  # the cap\n")
        original = first.read_text()
        report = tmp_path / "recommended_settings.tsv"
        for path in (first, second):
            changes = apply_settings(path, block, {"lmax_nonlimber": 300}, "unit test",
                                     report, False)
            assert [("lmax_nonlimber", "225", "300")] == changes
        # a CAMB row, as the w0wa selection reports it
        changes = apply_settings(first, camb, {"kmax": 20.0}, "unit test", report, False)
        assert [("kmax", "10.0", "20.0")] == changes
        assert original == first.read_text()
        assert original == second.read_text()
        lines = report.read_text().splitlines()
        assert "file\tblock\tkey\tcurrent\trecommended\tselection" == lines[0]
        assert 4 == len(lines)
        # an edit after the run: that file is refused and left as edited,
        # the other file is written (both blocks)
        edited = original.replace("225", "250")
        second.write_text(edited)
        made, refused = apply_report(report=report, change_log=tmp_path / "log.tsv")
        assert [str(second)] == refused
        assert edited == second.read_text()
        assert 2 == len(made)
        assert "lmax_nonlimber: 300  # the cap" in first.read_text()
        assert "kmax: 20.0" in first.read_text()
        # applying again: the yaml already holds every recommendation of
        # first, which is not a refusal; second is still refused
        made, refused = apply_report(report=report)
        assert [] == made
        assert [str(second)] == refused


    def test_bias_compare_caps():
        """The study compares FKEM and SVD at the MCMC cap and at the scan caps 600 and 800."""
        import numpy as np
        from shared_test_units.nonlimber_bias import projection_distances

        scan = scan_module("nonlimber_settings_scan")
        assert (scan.STABILITY_CAP, scan.REFERENCE_CAP) == bias.SCAN_REFERENCE_CAPS
        caps = bias.compare_caps()
        assert caps == bias.study.compare_caps
        assert bias.STUDY_CAP == bias.study.cap
        assert bias.STUDY_CAP not in caps
        assert caps[-2:] == (600, 800) and len(set(caps)) == len(caps)
        if bias.selected_cap() not in (bias.STUDY_CAP, 600, 800):
            assert bias.selected_cap() == caps[0]
        # synthetic layout: shear, galaxy-shear and clustering blocks of two
        sizes = (2, 2, 2)
        base = np.ones((50, 6))
        full = {}
        for suffix, gs in (("", 0.0), ("_cap600", 0.1), ("_cap800", 0.2)):
            for mode, gg in (("fkem", 0.0), ("svd5", 0.01), ("svd16", 0.01)):
                vector = base.copy()
                vector[:, 2:4] += gs
                vector[:, 4:] += gg
                full[mode + suffix] = vector
        pairs, scores, records = projection_distances(
            full=full,
            sizes=sizes,
            precision=np.eye(6),
            compare_caps=(600, 800),
        )
        assert 15 == len(pairs) == len(scores)
        np.testing.assert_allclose(records["fkem_cap800_svd16_cap800"]["focused_max"], 2e-4)
        np.testing.assert_allclose(records["fkem_fkem_cap600"]["focused_max"], 0.02)


    def test_bias_cap_figures(tmp_path):
        """Install publishes the per-cap figures; seeding never copies them.

        Arguments:
          tmp_path = a new empty folder for this test (pytest fixture).
        """
        from shared_test_units.nonlimber_bias import STUDY_INSTALLED, install_study, seed_study

        published = tmp_path / "published"
        run = tmp_path / "run"
        published.mkdir()
        run.mkdir()
        for name in ("fisher.npz", "bias_comparison_cap999.png"):
            (published / name).write_text(name)
        for name in (*STUDY_INSTALLED, "bias_comparison_cap600.png",
                     "bias_comparison_cap600.pdf"):
            (run / name).write_text(name)
        install_study(output=run, published=published)
        assert (published / "bias_comparison_cap600.pdf").is_file()
        assert not (published / "bias_comparison_cap999.png").exists()
        seed_study(output=tmp_path / "seeded", published=published)
        seeded = sorted(path.name for path in (tmp_path / "seeded").iterdir())
        assert ["fisher.npz"] == seeded

    return {
        "ordinary_inputs": _ordinary_nonlimber_inputs,
        "settings": _benchmark_nonlimber_settings,
        "focused_projection_tolerance": test_focused_projection_tolerance,
        "svd_nonlinear_bias_white_noise_window": test_svd_nonlinear_bias_white_noise_window,
        "scan_reference_stability": test_scan_reference_stability,
        "scan_postprocessing_fallback": test_scan_postprocessing_fallback,
        "limber_scan_decision": test_limber_scan_decision,
        "selected_settings_report": test_selected_settings_report,
        "bias_compare_caps": test_bias_compare_caps,
        "bias_cap_figures": test_bias_cap_figures,
    }
