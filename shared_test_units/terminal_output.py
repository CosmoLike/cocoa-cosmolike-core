"""Print short step reports after tee has saved the full command output.

How to read this module
-----------------------
Start at show_step: it chooses the short terminal report for one completed
command. Then read the relevant show_* function, such as
show_ee2_benchmark or show_w0wa_accuracy_line, for its parsed quantities.
Skip line-token helpers until a printed value is wrong. The full output
was already saved by tee; this module selects lines for a human summary
and does not recompute any cosmological prediction.

The covariance and accuracy drivers pipe every command through tee, so
the complete output is already on disk. The show_* functions in this
module read those captured lines and print one short block per step:
what the step measured, the counts of passed, failed and skipped
checks, and the lines a user must see (failures, warnings, advisory
summaries). Parsing the saved text keeps the step summaries identical
to what the commands printed, with no second computation.
"""

import ast
import json
import math
import os
import re
import sys

from .readme_results import dchi2_text


TITLES = {
    "worker_preflight": "Check OpenMP placement in MPI ranks and workers",
    "survey_preflight": "Check OpenMP placement for survey accuracy",
    "fourier_cap_preflight": "Check OpenMP placement for the Fourier scan",
    "fourier_cap_scan": "Compare Fourier predictions with the ℓ = 5000 reference",
    "emulator_shear": "Cosmic shear · EMUL2 vs CAMB",
    "emulator_3x2pt": "3×2pt · EMUL2 vs CAMB",
    "emulator_6x2pt": "6×2pt · EMUL2 vs CAMB",
    "emulator_4x2ptN": "4×2pt+N · EMUL2 vs CAMB",
    "emulator_4x2pt_N": "4×2pt+N · EMUL2 vs CAMB",
    "emulator_6x2pt_N": "6×2pt+N · EMUL2 vs CAMB",
    "ee2_benchmark": "EuclidEmulator2 comparison",
    "baseline_yamls": "Baseline YAMLs",
    "unit_tests": "Unit tests",
    "survey_inputs": "Check joint cosmology and survey priors",
    "benchmark_prepare": "Prepare the selected numerical settings for the benchmarks",
    "thread_checks_ordinary": "Check caches and OpenMP consistency",
    "thread_checks_w0wa": "Check w₀wₐ caches and OpenMP consistency",
    "block_checks_ordinary": "Check each observable’s integration control",
    "block_checks_w0wa": "Check each w₀wₐ observable’s integration control",
    "paired_times_ordinary": "Measure paired CAMB and CosmoLike times",
    "paired_times_w0wa": "Measure paired w₀wₐ CAMB and CosmoLike times",
    "w0wa_native_post": "Select CosmoLike settings for w₀wₐ postprocessing",
    "nmodels_prepare": "Prepare the 75 model predictions",
    "survey_draws": "Draw points inside the Fisher region and across the prior",
    "survey_costs": "Compare numerical costs at the largest broad-prior error",
    "paired_summary": "Compare MCMC and postprocessing at the same broad points",
    "survey_figures": "Plot prediction errors and parameter regions",
    "w0wa_replay_shear": "w0wa shear point reproducibility",
    "w0wa_replay_3x2pt": "w0wa 3×2pt point reproducibility",
    "fisher_summary_tatt_shear": "Cosmic shear Fisher forecast with TATT",
    "fisher_summary_tatt_3x2pt": "3×2pt Fisher forecast with TATT",
    "fisher_summary_nmodels": "3×2pt Fisher forecast for the N-models check",
    "fisher_summary_emulator_shear": "Cosmic shear · CAMB forecast for selecting emulator test points",
    "fisher_summary_emulator_3x2pt": "3×2pt · CAMB forecast for selecting emulator test points",
    "focused_draws": "Draw focused points for the emulator and N-models checks",
    "nmodels_replay": "Verify the saved N-models draws",
    "integration_draws": "Draw focused points for the native integration checks",
    "nonlimber_focused": "Check non-Limber accuracy at focused points",
    "nonlimber_default": "Apply non-Limber settings for this run",
    "nonlimber_scan": "Check non-Limber accuracy at broad and held points",
    "bias_windows": "Compute the clustering windows with FKEM and SVD",
    "bias_preflight": "Check the inputs for the quadratic bias comparison",
    "bias_steps": "Check derivatives of the quadratic bias parameters",
    "bias_fisher": "Compute the Fisher matrix for the bias study",
    "bias_contours": "Draw the Fisher contours for the bias study",
    "nonlimber_boost_focused": "Select the MCMC non-Limber radial resolution",
    "nonlimber_boost_broad": "Select the postprocessing non-Limber radial resolution",
    "nonlimber_boost_default": "Apply the radial resolution to this run’s YAMLs",
    "bias_compare": "Compare FKEM and SVD with quadratic galaxy bias",
    "bias_radial": "Double the radial resolution for FKEM and SVD",
    "cost_dry_run": "Check the inputs for the accuracy and timing comparison",
    "cost_base": "Time the MCMC and postprocessing settings",
    "cost_refined": "Check whether increasing the reference resolution changes Δχ²",
    "cost_plot": "Plot prediction accuracy and time per evaluation",
    "cost_install": "Collect the accuracy and timing results",
    "cost_table": "Compare the MCMC and postprocessing predictions",
    "bias_install": "Update the bias results for this run",
    "grid_install": "Collect the grid accuracy results",
    "grid_plot": "Plot the grid accuracy results",
    "nonlimber_limber_focused": "Test the Limber approximation at focused points",
    "nonlimber_limber_broad": "Test the Limber approximation at broad and held points",
    "nonlimber_joint": "Check non-Limber and integration settings together",
    "nmodels_frozen_broad": "Compute the 50 broad and held reference vectors",
    "nmodels_frozen": "Compute the 25 focused reference vectors",
    "nmodels": "Compare all 75 model predictions with their references",
    "integration_scan": "Select integration settings for postprocessing",
    "fiducial_pytest": "Check the fiducial predictions",
    "fastpt_default": "Compare FAST-PT implementations at default accuracy",
    "fastpt_high": "Compare FAST-PT implementations at raised accuracy",
    "w0wa_preflight": "Check cache and thread consistency for both w0wa probes",
    "bias_points": "Draw 25 broad and 25 focused points for the bias study",
    "integration_focused_shear": "Select cosmic shear integration settings",
    "integration_focused_3x2pt": "Select 3×2pt integration settings",
    "fom_shear": "Check Fisher convergence for cosmic shear",
    "fom_3x2pt": "Check Fisher convergence for 3×2pt",
    "w0wa_lcdm_baseline_shear": "Cosmic shear · ΛCDM MCMC settings on broad w0wa points",
    "w0wa_lcdm_baseline_3x2pt": "3×2pt · ΛCDM MCMC settings on broad w0wa points",
    "w0wa_table1_shear": "Cosmic shear · w0wa postprocessing",
    "w0wa_table1_3x2pt": "3×2pt · w0wa postprocessing",
    "w0wa_retime_both": "Time w0wa and ΛCDM settings for both probes",
    "w0wa_retime_shear": "Time w0wa and ΛCDM settings for cosmic shear",
    "w0wa_retime_3x2pt": "Time w0wa and ΛCDM settings for 3×2pt",
}


def highlight(
    text,  # label to display
    color="34",  # blue, as in setup_cocoa.sh
):
    """Use color on an interactive terminal. Keep redirected output plain."""
    if sys.stdout.isatty() and not os.getenv("NO_COLOR") and "dumb" != os.getenv("TERM"):
        return f"\033[1;{color}m{text}\033[0m"
    return text


def display_paths(text):
    """Use a copyable ROOTDIR prefix for project paths in terminal output."""
    root = os.getenv("ROOTDIR")
    if not root:
        return text
    root = root.rstrip("/")
    if not os.path.isabs(root):
        return text
    absolute = rf"(?<![\w/]){re.escape(root)}(?=/projects/)"
    displayed = re.sub(absolute, "${ROOTDIR}", text)
    relative = r"(?<![\w/.$-])(?:\./)?projects/(?=[^/\s])"
    return re.sub(relative, "${ROOTDIR}/projects/", displayed)


def highlight_counts(text):
    """Color successful and failed counts without changing the numbers."""
    def green_count(match):
        """Color the complete matched pass count green."""
        return highlight(match[0], "32")

    def red_count(match):
        """Color the complete nonzero failure count red."""
        return highlight(match[0], "31")

    text = re.sub(r"\b\d+ passed", green_count, text)
    return re.sub(r"\b[1-9]\d* failed", red_count, text)


def show_initial_checks(
    name,  # step name in the driver
    lines,  # complete step output, already saved by tee
):
    """Present the counts and explain what was checked. Keep errors visible."""
    import time

    start = time.monotonic()
    title = TITLES[name]
    counts = None
    details = []
    purpose = []
    duration = None

    # Keep diagnostic lines in input order. The summary may arrive last when several
    # ranks write to the same log.
    for raw in lines:
        line = raw.rstrip("\n").replace("\033[0m", "")
        if not line or re.fullmatch(r"\[[^]]+\] Rank \d+ bound to (package|socket)\[.+\]", line):
            continue
        if "baseline_yamls" == name:
            if line.startswith("Baseline YAMLs    "):
                counts = line.split("    ", 1)[1]
                purpose = [
                    "Verify that the baseline YAMLs explicitly specify",
                    "- CosmoLike accuracy boosts, integration levels and grid refinements",
                    "- Non-Limber controls, multipole and wavenumber limits",
                    "- CAMB AccuracyBoost, lAccuracyBoost, k_per_logint and kmax",
                    "- Standard CAMB model with HMCode2020 and N_eff = 3.046",
                ]
                continue
            if line.startswith("baseline report: "):
                if line.endswith((" runs the baseline settings", " 0 setting(s) differ")):
                    continue

        # The progress dots carry no counts. Parse the final pytest line even when one
        # category, such as errors, is absent.
        elif "unit_tests" == name:
            if re.fullmatch(r"[.sFE]+ +\[\s*\d+%\]", line):
                continue
            summary = re.fullmatch(r"(.+) in ([\d.]+)s(?: \([\d:]+\))?", line)
            if summary:
                results = re.findall(r"(\d+) (passed|failed|errors?|skipped)\b", summary[1])
                if results:

                    # findall yields (count, status) pairs as text. Index counts by
                    # status so their order in the summary does not matter.
                    totals = {status: int(n) for n, status in results}
                    passed = totals.get("passed", 0)
                    failed = totals.get("failed", 0) + totals.get("errors", totals.get("error", 0))
                    counts = f"{passed+failed} checked, {passed} passed, {failed} failed"
                    if "skipped" in totals:
                        counts += f", {totals['skipped']} skipped"
                    duration = summary[2]
                    purpose = [
                        "Verify the algorithms for",
                        "- Drawing points within the priors and the Fisher forecast region",
                        "- Reusing high-accuracy predictions when the inputs match",
                        "- Recomputing predictions when saved results are invalid",
                        "- Isolating the one-thread w0wa comparison from the race checks",
                    ]
                    continue
        else:
            drawn = re.fullmatch(
                r"[\w×]+: reproduced (\d+) Fisher-region and (\d+) broad-prior points",
                line,
            )
            if drawn:
                total = int(drawn[1]) + int(drawn[2])
                counts = f"{total} checked, {total} passed, 0 failed"
                purpose = [
                    "Regenerate points from the original seeds and compare the saved coordinates.",
                    f"- {drawn[1]} points inside the Fisher forecast region",
                    f"- {drawn[2]} points across the broad prior",
                ]
                continue
        details.append(display_paths(line))

    # Use the measured duration when available. The formatter clock is a fallback for
    # reports without one.
    if duration is None:
        duration = f"{time.monotonic() - start:.2f}"
    if counts is None:
        print(highlight(f"  {title}"))
    else:
        counts = highlight_counts(counts)
        print(f"  {highlight(title.ljust(36))}{counts} in {duration} s")
        for description in purpose:
            print("    " + description)
    for line in details:
        if line.startswith(("FAIL ", "FAILED ", "ERROR ")):
            line = highlight(line, "31")
        elif "warning" in line.lower():
            line = highlight(line, "33")
        print("    " + line)


def show_selection(line):
    """Show one setting per line when a scan reports its choice."""
    selection = re.fullmatch(r"# selected (MCMC|postprocessing) setting: (.+)", line)
    if not selection:
        return False
    if selection[2].startswith(("none", "(")):
        print("      " + line[2:])
        return True
    print(highlight(f"      Selected {selection[1]} setting"))
    for field in selection[2].split(", "):
        key, _, value = field.partition(" ")
        print(f"        {key:<26} {value}")
    return True


def nonlimber_result(
    line,  # one line of the non-Limber record
    sample,  # point category of the scan
):
    """Label the two comparisons separately. The scan keeps the unrounded values."""
    example = re.fullmatch(
        r"# Lambda-CDM example setting: maximum delta chi2 (\S+) "
        r"over the (\d+) (\w+) points against cap (\d+) with both exits off", line,
    )
    if example:
        print(f"      Non-Limber accuracy over {example[2]} {sample}")
        print(f"        {'Comparison':<40} {'Max Δχ²':>10} {'Median Δχ²':>12}")
        name = f"ΛCDM example vs ℓ_max = {example[4]}"
        print(f"        {name:<40} {float(example[1]):>10.2g} {'–':>12}")
        return

    # A choice of approximation and the stability of its reference are separate
    # results.
    stability = re.fullmatch(
        r"# reference stability: cap (\d+) against the reference cap (\d+) "
        r"\(both exits off\): maximum delta chi2 (\S+) over the (\d+) points, "
        r"median (\S+)", line,
    )
    if stability:
        name = f"Reference stability, ℓ_max {stability[1]} vs {stability[2]}"
        print(f"        {name:<40} {float(stability[3]):>10.2g} "
              f"{float(stability[5]):>12.2g}")
        print("      Both early exits are off for the reference calculations.")
        return
    if line.startswith(("# selected ", "# Lambda-CDM example setting:",
                        "# reference stability: cap")):
        print("      " + line[2:].replace("cap ", "ℓ_max "))


def scan_lines(
    lines,  # combined MPI output, already copied to the step log
    interval=30.,  # seconds between progress updates
):
    """Yield scan results and warnings while reporting completed trials.

    Read the pipe on a separate thread so a long trial still gets an
    elapsed-time update. Only the main thread writes to the terminal.
    """
    import queue
    import threading
    import time

    messages = queue.Queue()

    def read_lines():
        """End the stream even when reading from the launcher fails."""
        try:
            for line in lines:
                messages.put(line)
        except Exception as error:
            messages.put(error)
        finally:
            messages.put(None)

    reader = threading.Thread(target=read_lines, daemon=True)
    reader.start()
    start = time.monotonic()
    deadline = start + interval
    started = set()
    finished = set()
    parts = {}
    total = 0
    terminal = sys.stdout.isatty() and "dumb" != os.getenv("TERM")
    live = False
    complete = False
    held = 0

    while True:
        now = time.monotonic()
        if not complete and now >= deadline:
            active = len(started - finished)
            if total:
                status = (f"{len(finished)}/{total} trials complete "
                          f"({len(finished) / total:.0%}) · {active} in progress")
            else:
                status = "Preparing broad points and reference predictions"
            text = f"      {status} · elapsed {now - start:.0f} s"
            if terminal:
                print("\r" + text.ljust(76), end="", flush=True)
                live = True
            else:
                print(text, flush=True)
            deadline = now + interval

        timeout = None if complete else max(0., deadline - time.monotonic())
        try:
            raw = messages.get(timeout=timeout)
        except queue.Empty:
            continue
        if raw is None or isinstance(raw, Exception):
            if live:
                print()
            if isinstance(raw, Exception):
                raise raw
            break

        line = raw.strip()
        event = re.fullmatch(r"NATIVE_(START|FINISH) (\d+) (\d+)(?: (\d+) (\d+))?", line)
        if event:
            task = int(event[2])
            total = int(event[3])
            started.add(task)
            if "FINISH" == event[1]:
                # Each distinct offset counts once, even if a helper finishes first.
                parts.setdefault(task, set()).add(int(event[4] or 0))
                if len(parts[task]) == int(event[5] or 1):
                    finished.add(task)
            if not complete and total == len(finished):
                complete = True
                if live:
                    print("\r" + " " * 76 + "\r", end="")
                    live = False
                elapsed = time.monotonic() - start
                print(f"      {total}/{total} trials complete in {elapsed:.0f} s",
                      flush=True)
            continue
        if line.startswith("NATIVE_PLAN "):
            fields = line.split()
            points = fields[1]
            count = fields[2]
            families = fields[3:]
            total = int(count)
            sample = f"{points} broad points"
            if held:
                sample = f"{int(points) - held} broad points and {held} held draws"
            print(f"      {sample} per model · {len(families)} models · {total} trials")
            print("      A trial checks one integration setting for one model.", flush=True)
            continue

        if line.startswith("seed ") and "held True" in line:
            held += 1
        # Preserve diagnostics while keeping the individual settings,
        # timings and points in the log.
        if not re.search(r"\b(warning|error|failed|failure|traceback|exception)\b", line, re.I):
            if line.startswith(("Native integration points", "broad row ", "seed ",
                                "candidate, largest", "selection order,",
                                "MCMC floor of the postprocessing choice:",
                                "Postprocessing setting {", "likelihood/",
                                "Example YAML overrides", "Report numerical errors")):
                continue
            if (": building the model at " in line or "s for trial)" in line
                    or ": reference store:" in line or ": stored vectors " in line
                    or " reference refinement: largest eligible" in line):
                continue
            if re.match(r"^\(\d+, [\d., ]+\)\s", line):
                continue
        if raw.strip() and live:
            print("\r" + " " * 76 + "\r", end="")
            live = False
        yield raw


_SUMMARY = re.compile(r"((?:\d+ [a-z]+(?:, )?)+|no tests ran) in (\d+(?:\.\d+)?)s")
_COUNT = re.compile(r"(\d+) ([a-z]+)")
_PROGRESS = re.compile(r"(?:[.\s]|\[\s*100%\s*\])*")


def nmodels_lines(lines, ranks):
    """Yield ordinary output and one verdict when every rank agrees."""
    summaries = []
    for line in lines:
        plain = re.sub(r"\x1b\[[0-9;]*m", "", line).strip("\r\n")
        clean = re.sub(r"^(?:[.\s]|\[\s*100%\s*\])+", "", plain)
        match = _SUMMARY.fullmatch(clean)
        if match:
            counts = dict((name, int(count)) for count, name in _COUNT.findall(match[1]))
            summaries.append((counts, float(match[2]), clean))
        elif not _PROGRESS.fullmatch(plain):
            yield line
    if not summaries:
        yield "WARNING  No pytest summary received. See the step log.\n"
        return

    # The set collapses identical per-rank summaries. Conflicting outcomes must stay
    # visible instead of becoming one misleading total.
    outcomes = {tuple(sorted(counts.items())) for counts, _, _ in summaries}
    allowed = {"passed", "failed", "error", "errors", "deselected", "warning", "warnings"}
    if (len(outcomes) != 1 or not set(summaries[0][0]) <= allowed
            or not summaries[0][0] or len(summaries) != ranks):
        yield "WARNING  Incomplete or inconsistent MPI test summaries. See the step log.\n"
        for summary in dict.fromkeys(row[2] for row in summaries):
            yield summary + "\n"
        return
    counts = summaries[0][0]
    passed = counts.get("passed", 0)
    failed = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    duration = max(row[1] for row in summaries)
    yield f"      {passed + failed} checked, {passed} passed, {failed} failed in {duration:g} s"
    warnings = counts.get("warning", 0) + counts.get("warnings", 0)
    if warnings:
        yield f"pytest: {warnings} warning(s); see full log\n"


def cost_lines(name, lines):
    """Show the measured costs once. The log contains the full configuration grid."""
    for raw in lines:
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip()
        if re.search(r"\b(?:warn(?:ing)?|fail(?:ed|ure)?|fatal|critical|exception|error|"
                     r"unverified|invalid|unstable|missing|aborted)\b|Traceback|Error[:(]",
                     line, re.I):
            yield raw
            continue

        # The dry run identifies the point to time. Only the later measurement
        # contains both wall and native costs.
        if name == "cost_dry_run":
            point = re.search(r"--cost-point \w+ is seed (\d+) \(([^,]+), MCMC delta chi2 (\S+)", line)
            if point:
                yield (f"      Seed {point[1]} ({point[2]}) had MCMC Δχ² = {point[3]} "
                       "in the N-models check.")
        elif name == "cost_base":
            measured = re.fullmatch(
                r"(ordinary|native L[^+]+|reference): delta chi2 = ([^;]+); "
                r"CAMB \+ CosmoLike (\S+) s, CosmoLike (\S+) s", line)
            if measured:
                label = measured[1]
                if label == "ordinary":
                    label = "MCMC"
                    yield "      Setting                 Δχ²     Full [s]  CosmoLike [s]"
                elif label.startswith("native"):
                    label = "Postprocessing"
                yield (f"      {label:<20} {float(measured[2]):>6.3g}"
                       f"{measured[3]:>13}{measured[4]:>15}")
            elif line.startswith("Fastest qualifying model:"):
                yield "      " + line

        # A refinement checks the reference itself. Any row whose classification
        # changed must remain visible.
        elif name == "cost_refined":
            match = re.match(r"Reference local×(\S+) stability Δχ²=([^;]+); finer local×(\S+)", line)
            if match:
                angular = re.search(r"; CAMB lAccuracyBoost (\S+)$", line)
                details = f" and CAMB lAccuracyBoost {angular[1]}" if angular else ""
                yield (f"      Reference predictions at ×{match[1]} vs ×{match[3]} "
                       f"integration nodes{details}: Δχ² = {float(match[2]):.3g}")
            if "discordant=" in line and not line.endswith("discordant=[]"):
                yield "      WARNING  " + line
        elif name == "cost_table" and line.startswith((
                "| Configuration |", "| --- |", "| MCMC settings |",
                "| MCMC settings, CAMB", "| postprocessing integration setting |",
                "| postprocessing integration setting, CAMB", "| reference (")):
            yield "      " + line


def worker_errors(lines):
    """Interleaved tracebacks belong in the log. Report each distinct cause once."""
    seen = set()
    traceback = False
    for raw in lines:
        line = raw.replace("\033[0m", "").strip()
        if line.endswith("Traceback (most recent call last):"):
            traceback = True
            continue

        # Skip repeated stack frames but keep the first occurrence of each distinct
        # exception across ranks.
        if traceback:
            if (raw.startswith(("  ", "\t"))
                    and not re.search(r"\b(warn(?:ing)?|error|fatal|critical)\b", line, re.I)):
                continue
            if re.match(r"^[\w.]+(?:Error|Exception|Interrupt)(?::|$)", line):
                if line in seen:
                    continue
                if "returned non-zero exit status" in line and seen:
                    continue
                seen.add(line)
                yield "      FAIL  " + line
                continue
        yield raw


def _diagnostic(line):
    """Return a concise warning or failure, or None for routine setup output.

    The same model loads once per rank. Keep version mismatches visible
    without repeating model notices or pytest node IDs.
    """
    if line.startswith((
        "-- Docs: https://docs.pytest.org/",
        "https://scikit-learn.org/stable/model_persistence.html",
    )):
        return None
    if line.startswith("[prior] *WARNING* External prior ") and "normalized" in line:
        return "WARNING  External priors may be unnormalized. See the log for names."
    if line.startswith("[parameterization] *WARNING* There are repeated parameter labels:"):
        return "WARNING  Some parameters share a plot label. See the log for names."

    # The three captured fields identify the estimator and its training and runtime
    # versions.
    version = re.search(
        r"InconsistentVersionWarning: Trying to unpickle estimator (\S+) "
        r"from version (\S+) when using version ([0-9.]*[0-9])",
        line,
    )
    if version:
        return (f"WARNING  {version[1]} saved with scikit-learn {version[2]}, "
                f"loaded with {version[3]}")

    # Some native failures kill a rank without raising a Python exception. Preserve
    # the MPI signal or abort message too.
    if line.startswith(("E  ", "Traceback ")):
        return display_paths(line)
    if re.search(r"abort|segmentation fault|signal \d+|killed|terminated", line, re.I):
        return display_paths(line)
    if re.search(r"warning|error|failed|fatal|critical|exception|unavailable|^FAIL\b", line, re.I):
        return display_paths(line)
    return None


def _show_diagnostic(
    line,  # producer output without indentation
    seen,  # distinct warnings and errors already shown to the user
):
    """Display one copy of each diagnostic, keeping failures visible in red."""
    message = _diagnostic(line)
    if message and message not in seen:
        seen.add(message)
        color = "33" if re.search("warning|unavailable", message, re.I) else "31"
        print(highlight("\t" + message, color), flush=True)


def show_fiducial(
    lines,  # full pytest output from the ranks
    ranks,  # MPI processes requested for this step
    fastpt=False,  # all ranks contribute to the same sweep
):
    """Count completed fiducial checks, excluding deselected tests.

    Each MPI rank owns its own disjoint group of tests, so the ranks'
    counts add. For FAST-PT only rank zero
    checks the assembled sweeps and any single-point references.
    """
    label = "Fiducial"
    if fastpt:
        label = "FAST-PT"
        print("\tVary intrinsic alignments at the fiducial cosmology.", flush=True)
    else:
        print("\tCheck survey predictions at the fiducial parameter values.", flush=True)
    seen = set()
    assigned = None
    reports = []
    passed = failed = skipped = 0
    elapsed = 0.0
    for raw in lines:
        line = raw.strip()
        if line.startswith(("MPI test rank ", "MPI fixture rank ", "MPI pytest rank ",
                            "MPI FAST-PT rank ")):
            continue
        plan = re.search(r"Fiducial tests per rank: \[([0-9, ]+)\]", line)
        if plan:
            assigned = [int(n) for n in plan[1].split(",") if int(n) > 0]
            continue

        # Other ranks can print progress dots before the count. pytest
        # appends the clock format in parentheses for longer tests.
        clean = re.sub(r"^(?:[.sFxXE=\s]|\[\s*\d+%\])+", "", line)
        clean = re.sub(r"(?: \(\d+:\d+:\d+\))?[ =]*$", "", clean)
        summary = _SUMMARY.fullmatch(clean)
        if not summary:
            # One rank can emit F long before pytest prints the test name.
            if re.fullmatch(r"[.sFxXE\s]*[FE][.sFxXE\s]*(?:\[\s*\d+%\])?", line):
                _show_diagnostic(
                    line="WARNING  Pytest reported a failure. Details follow at rank completion.",
                    seen=seen,
                )
                continue
            # Pytest quotes source lines in the traceback. The actual
            # exceptions start with E, and the short summary names the tests.
            if line.startswith(("=", ">", "The above exception was")):
                continue
            if raw.startswith("    ") and not line.startswith("E "):
                continue
            _show_diagnostic(line=line, seen=seen)
            continue

        counts = {}
        for count, outcome in _COUNT.findall(summary[1]):
            counts[outcome] = int(count)
        good = counts.get("passed", 0)
        bad = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
        omitted = counts.get("skipped", 0)
        total = good + bad + omitted
        if total:
            reports.append(total)
            passed += good
            failed += bad
            skipped += omitted
            elapsed = max(elapsed, float(summary[2]))

    expected = ranks if assigned is None else len(assigned)
    if not reports or len(reports) != expected or (
        assigned is not None and sorted(assigned) != sorted(reports)
    ):
        print(highlight(
            f"\tWARNING  Incomplete {label.lower()} test summaries "
            f"({len(reports)}/{expected} ranks). See the step log.", "33",
        ))
        return
    if fastpt:
        # Worker pytest runs return after the gather. They repeat the
        # sweep count. Only the root can have extra reference checks.
        if failed or skipped or len(set(sorted(reports)[:-1])) > 1:
            print(highlight("\tWARNING  Check the FAST-PT results in the step log.", "33"))
            return
        passed = max(reports)
    note = f", {skipped} skipped" if skipped else ""
    print(highlight_counts(
        f"\t{label} tests\t{passed + failed} checked, {passed} passed, "
        f"{failed} failed{note} in {elapsed:g} s"
    ))


def _emulator_table(samples):
    """Print the two accuracy columns of the survey guide from saved counts.

    The advisory check asks for valid comparisons. A large finite distance
    still belongs in the table. A skipped point never enters a denominator.
    """
    rows = []
    checked = 0
    passed = 0
    for sample in ("Broad prior", "Focused"):
        if sample not in samples:
            continue
        record = samples[sample]
        # The two bins partition finite, nonnegative distances. Negative
        # values are finite but do not describe a valid comparison.
        if "below_four" not in record or "above_four" not in record:
            print(highlight(f"\tWARNING  Incomplete {sample} summary. See the step log.", "33"))
            continue
        checked += record["checked"]
        passed += record["below_four"] + record["above_four"]
        median = record.get("median", "–")
        maximum = record.get("maximum", "–")
        small = record.get("0.2", "–")
        unit = record.get("1.0", "–")
        rows.append(
            f"\t{sample:<13}\t{median:>10}\t{maximum:>7}\t  {small:>9}\t{unit:>7}"
        )

    if not rows:
        return
    print(highlight_counts(
        f"\tValid Δχ²\t{checked} checked, {passed} passed, {checked - passed} failed"
    ))
    print("\tA valid distance is finite and nonnegative. Accuracy is advisory.")
    print("\tSample       \tMedian Δχ²\tMax Δχ²\t  Δχ² < 0.2\tΔχ² < 1")
    for row in rows:
        print(row)


def show_emulator(
    name,  # step name, including the probe and optional _focused suffix
    lines,  # unabridged output of the advisory comparison, saved by tee
):
    """Show route totals, elapsed seconds and EMUL2 distances for each sample.

    Each sample finishes CAMB and EMUL2 before writing its summary. When
    both samples run in one step, the broad calculation calls the focused
    one before printing its own summary. Match summaries in reverse order.
    """
    print("\tCompare EMUL2 and CAMB predictions at the same parameter points.")
    print("\tThe table counts points with Δχ² below 0.2 and 1.", flush=True)
    sample = "Focused" if name.endswith("_focused") else "Broad prior"
    pending = []
    samples = {}
    record = None
    warnings = set()
    shown_settings = []
    for raw in worker_errors(lines):
        line = raw.strip()
        # Per-rank timings stay in the log; repeated settings print once.
        if line.startswith("Effective matched CAMB settings:"):
            if pending:
                sample = "Focused"
            # partition returns the label, separator and remaining text.
            # The last part contains the dictionary of CAMB settings.
            payload = line.partition(":")[2].strip()
            try:
                matched_settings = ast.literal_eval(payload)
            except (SyntaxError, ValueError):
                matched_settings = None
            if not isinstance(matched_settings, dict):
                print(highlight(
                    "\tWARNING  Could not read matched CAMB settings; see the step log.",
                    "33",
                ))
            elif matched_settings not in shown_settings:
                shown_settings.append(matched_settings)
                print("\tEffective matched CAMB settings:")
                for key, value in matched_settings.items():
                    print(f"\t\t{key!r}: {value!r}")
            print(f"\t{sample:<13}\tComputing CAMB predictions…", flush=True)
            continue

        point = re.fullmatch(
            r"(?:[.sFxXE=]|\[\s*\d+%\])*(camb|candidate) "
            r"cosmology (\d+)/(\d+): (.+)",
            line,
        )
        if point:
            model = "CAMB" if point[1] == "camb" else "EMUL2"
            if point[4].startswith("FAILED"):
                reason = point[4].removeprefix("FAILED").strip()
                print(highlight(
                    f"\tFAIL {sample} point {point[2]} ({model})  {display_paths(reason)}",
                    "31",
                ))
            continue

        route = re.fullmatch(
            r"(\S+) (camb|candidate): ([\d.]+) s; (\d+) new points; (\d+) reused\.",
            line,
        )
        if route:
            if route[1] == "local" or route[1].endswith("_focused"):
                sample = "Focused"
            if route[2] == "candidate":
                pending.append(sample)
            model = "CAMB" if route[2] == "camb" else "EMUL2"
            count = int(route[4]) + int(route[5])
            note = f" ({route[5]} reused)" if int(route[5]) else ""
            print(f"\t{sample:<13}\t{model:<5}\t{count} points{note}\t"
                  f"{float(route[3]):.2f} s", flush=True)
            continue

        counts = re.fullmatch(r"\d+/(\d+) pass delta_chi2 < \S+; (\d+) nonfinite", line)
        if counts:
            if pending:
                sample = pending.pop()
            record = {"checked": int(counts[1])}
            if int(counts[2]):
                print(highlight(f"\t{sample}\t{counts[2]} nonfinite distances", "31"))
            samples[sample] = record
            continue
        if record is not None:
            spread = re.fullmatch(r"median=(\S+); maximum=(\S+)", line)
            if spread:
                record["median"] = f"{float(spread[1]):.2f}"
                record["maximum"] = f"{float(spread[2]):.2f}"
                continue
            bins = re.fullmatch(r"delta_chi2 (< 4\.0|>= 4): (\d+)/(\d+)", line)
            if bins:
                if int(bins[3]) == record["checked"]:
                    key = "below_four" if bins[1] == "< 4.0" else "above_four"
                    record[key] = int(bins[2])
                continue
            below = re.fullmatch(r"delta_chi2 < (0\.2|1\.0): (\d+/\d+)", line)
            if below:
                record[below[1]] = below[2]
                continue

        if line.startswith("0 outside "):
            continue
        if re.match(r"[1-9]\d* outside (the sigma8 window|emulator support)", line):
            print(highlight(f"\t{sample}\t{display_paths(line)}", "33"))
            continue
        if line.startswith(("Incomplete reference:", "No eligible finite")):
            print(highlight(f"\tFAIL {sample}\t{display_paths(line)}", "31"))
            continue
        _show_diagnostic(line=line, seen=warnings)

    if pending:
        print(highlight("\tWARNING  Missing EMUL2 summary. See the step log.", "33"))
    _emulator_table(samples)


def show_ee2_benchmark(lines):
    """Show final shear accuracy and boost speed without the setup transcript."""
    print("      Compare the modified and upstream EE2 predictions for cosmic shear.")
    print("      Measure the nonlinear boost time separately after warm-up.")
    accuracy = False
    speed = False
    traceback = False
    settings = False
    for raw in lines:
        line = raw.strip()
        if line.startswith("Traceback (most recent call last):"):
            traceback = True
            settings = False
        if traceback:
            print(display_paths(raw.rstrip("\n")))
            continue

        # The JSON settings span several lines in the log. Tracebacks take priority
        # even if a partial settings block was printed.
        if raw.startswith("{"):
            settings = True
        if settings:
            if raw.startswith("}"):
                settings = False
            continue
        if re.match(r"^Stage \d+ steps\s", line):
            continue

        # split on tabs to keep fields such as implementation names intact. Accuracy
        # and speed use different record layouts.
        if line.startswith("EE2_REPORT "):
            fields = line.split("\t")
            if 5 == len(fields) and fields[0] == "EE2_REPORT accuracy":
                checked = int(fields[1])
                passed = int(fields[2])
                accuracy = True
                print(highlight_counts(
                    f"      Accuracy: {checked} checked, {passed} passed, "
                    f"{checked - passed} failed"))
                print(f"        Maximum Δχ² {float(fields[3]):.3g}    "
                      f"required Δχ² < {float(fields[4]):.3g}")
            elif 5 == len(fields) and fields[0] == "EE2_REPORT speed":
                if not speed:
                    print("      Mean boost time over ten cosmologies")
                    print(f"        {'Implementation':<18} {'Threads':>7} "
                          f"{'Mean [ms]':>11} {'Speed vs upstream':>18}")
                    speed = True
                if fields[1] == "original":
                    label = "Upstream EE2"
                elif re.fullmatch(r"cocoa[0-9]+", fields[1]):
                    label = "Cocoa modified"
                else:
                    label = fields[1]
                print(f"        {label:<18} {fields[2]:>7} "
                      f"{float(fields[3]):>11.3g} {float(fields[4]):>18.3g}×")
            elif 2 == len(fields) and fields[0] == "EE2_REPORT elapsed":
                print(f"      Elapsed {float(fields[1]):.2f} s")
            else:
                print("      WARNING  Incomplete EE2 report line; see the step log.")
            continue
        if re.search(r"warn|fail|error|exception|fatal|critical", line, re.I):
            color = "33" if "warn" in line.lower() else "31"
            print(highlight(display_paths(line), color))
    if not accuracy:
        print("      See the step log for details of the incomplete accuracy check.")


def _show_point_counts(
    sample,  # broad or focused
    total,  # points in this sample
    failed,  # distances at or above the limit
    limit,  # strict upper bound on the distance
    largest,  # largest distance in this sample
    median=None,  # only Table 1 reports the median
):
    """Use the scorer's counts even when a rounded distance looks like the limit."""
    counts = f"{total} checked, {total - failed} passed, {failed} failed"
    print(highlight_counts(f"      {sample:<16} {counts}"))
    maximum = f"{largest:.2g}"
    if float(maximum) == float(limit):
        # Table 1 stores a rounded summary, but counts use unrounded Delta chi^2.
        maximum = f"≥ {limit}" if failed else f"< {limit}"
    line = f"        Maximum Δχ² {maximum}"
    if median is not None:
        line += f"   Median Δχ² {median:.2g}"
    print(line + f"   Required Δχ² < {limit}")


def show_w0wa_accuracy_line(
    name,  # baseline or Table 1 step name
    line,  # one producer line, with terminal reset codes removed
):
    """Print measured w0wa comparisons while leaving other diagnostics visible.

    The producer and its saved record own the decisions. This display rounds
    numbers only after reading the producer's summary line.

    Returns:
      True if the line was displayed or is routine detail kept in the step log.
    """
    if name.startswith("w0wa_lcdm_baseline_"):
        summary = re.fullmatch(
            r"\w+ broad baseline: (\d+) of (\d+) above (\S+) ; maximum (\S+)",
            line,
        )
        if summary:
            _show_point_counts(
                sample="Broad points",
                total=int(summary[2]),
                failed=int(summary[1]),
                limit=summary[3],
                largest=float(summary[4]),
            )
            return True
        if re.fullmatch(
            r"\w+: results.json, preflight receipt and broad reference .+ "
            r"match the current computation",
            line,
        ):
            return True
        return False

    # The LCDM-only baseline and the paired table both report broad scores. Use the
    # step name to choose the format.
    if not name.startswith("w0wa_table1_"):
        return False
    if re.match(r"^\w+ LCDM postprocessing floor: \{", line):
        print("      Check that the settings are at least as strict as ΛCDM postprocessing.")
        return True
    if re.match(r"^\w+ (broad|focused) reference \(", line):
        return True
    if re.match(r"^\w+ (broad_finer|finer): ", line):
        return True
    if re.match(r"^\w+ (?:Table 1|combined postprocessing) setting, likelihood keys that differ from MCMC:", line):
        return True
    score = re.fullmatch(
        r"# (broad|focused): largest delta chi2 (\S+), median (\S+), "
        r"points >= (\S+): (\d+) of (\d+)",
        line,
    )
    if score:
        _show_point_counts(
            sample=score[1].capitalize() + " points",
            total=int(score[6]),
            failed=int(score[5]),
            limit=score[4],
            largest=float(score[2]),
            median=float(score[3]),
        )
        return True

    # The two component times use the same point. Print them together so a slow CAMB
    # call is distinguishable from a slow likelihood.
    timing = re.fullmatch(
        r"# time over the MCMC setting at the broad points \(report only, "
        r"(\d+) OpenMP threads\): CosmoLike (\S+) \(ratio of the means\), "
        r"CAMB (\S+) \(median of the per-point ratios\), CosmoLike \+ CAMB "
        r"(\S+) \(median of the per-point ratios\)",
        line,
    )
    if timing:
        print(f"      Time relative to ΛCDM MCMC on broad w0wa points ({timing[1]} threads)")
        print(f"        CosmoLike  {timing[2]}×   CAMB  {timing[3]}×   Combined  {timing[4]}×")
        return True
    if line.startswith("# not the timing count "):
        print("      " + line[2:])
        return True

    # A row reused from a saved bank has no fresh measurement to report.
    if line.startswith("# rows kept from the previous record "):
        print("      Some rows retain timings from an earlier run.")
        return True
    reused = re.fullmatch(
        r"\w+: (\d+) rows kept from the record; broad rows evaluated: (\[.*\])",
        line,
    )
    if reused:
        print(f"      {reused[1]} rows reused; new broad rows: {reused[2]}.")
        return True
    if re.match(r"^# \w+ w0wa ", line):
        return True
    if line.startswith((
        "# producer: ",
        "# CosmoLike keys: ",
        "# setting, ",
        "# finer reference setting sha256 ",
        "# broad points: ",
        "# focused points: ",
        "# reference store: ",
        "# limit: ",
        "# bank row ",
    )):
        return True
    return False


def _terminal_lines(lines):
    """Hide ANSI codes and routine model notices from the terminal."""
    notice = False
    for line in lines:
        cleaned = re.sub(r"\x1b\[[0-9;]*m", "", line)
        cleaned = cleaned.replace("\x00", "")
        if cleaned != line and not cleaned.strip():
            continue
        line = cleaned
        if line.strip().startswith((
            "EmulatorWarning: [emulmps] Boost model covers k <= ",
            "EmulatorWarning: [emulmps] Nonlinear boost model loaded from ",
        )):
            continue
        if line.strip() == "Classy could not be found in your system.":
            notice = True
            continue
        if notice:
            if line.strip() == "full power spectra, though.":
                notice = False
                continue
            if not line.strip() or line.startswith((
                "Here are some suggestions", "\t -", "\t  ", "NOTICE: Even without classy",
                "        to emulate boost factors.",
            )):
                continue
            notice = False
        # Ranks sometimes splice two native timestamps together. Drop only
        # an intact routine GGL notice when the prefix has been split.
        if re.fullmatch(
            r"[\d\[. :\-]+\] \[info\] init_ntomo_powerspectra: "
            r"GGL pair L\d+-S\d+ is excluded", line.strip(),
        ):
            continue
        if re.match(r"^\[\d{4}-\d{2}-\d{2} [^]]+\] \[(?:info|debug)\]", line):
            if not re.search(r"warning|error|critical|fatal|failed|exception|killed", line, re.I):
                continue
        yield line


def _survey_case(case):
    """Use the survey's probe and intrinsic-alignment labels in headings."""
    names = {
        "shear": "Cosmic shear",
        "2x2pt": "2×2pt",
        "3x2pt": "3×2pt",
        "6x2pt": "6×2pt",
        "4x2pt_N": "4×2pt+N",
        "6x2pt_N": "6×2pt+N",
    }

    # Remove the cosmology prefix and alignment suffix before looking up the probe. An
    # unfamiliar probe keeps its original name.
    model = ""
    if case.startswith("w0wa_"):
        model = "w₀wₐ "
        case = case.removeprefix("w0wa_")
    suffix = ""
    for ending in ("_tatt", "_nla"):
        if case.endswith(ending):
            suffix = " with " + ending[1:].upper()
            case = case.removesuffix(ending)
    return model + names.get(case, case) + suffix


def _step_title(name):
    """Resolve fixed titles first, then the steps repeated for several probes."""
    if name in TITLES:
        return TITLES[name]

    # Each prefix identifies the action. The rest of the step name specifies the probe
    # and alignment model.
    for prefix, action in (
        ("fisher_prepare_", "Prepare the ΛCDM Fisher inputs"),
        ("fisher_summary_lcdm_", "ΛCDM Fisher forecast"),
        ("bias_check_", "Check the quadratic galaxy bias inputs"),
        ("bias_fisher_", "Draw joint Fisher points with quadratic galaxy bias"),
        ("bias_compare_", "Compare FKEM and SVD with quadratic galaxy bias"),
        ("projections_", "Check integration and projection accuracy"),
        ("accuracy_", "Compare numerical settings with the finer reference"),
        ("nmodels_prepare_", "Prepare the 75 model predictions"),
        ("nmodels_", "Compare all 75 model predictions with their references"),
        ("fom_", "Check Fisher convergence"),
    ):
        if name.startswith(prefix) and not name.startswith("nmodels_frozen"):
            return _survey_case(name[len(prefix):]) + " · " + action
    return name.replace("_", " ").capitalize()


def _show_survey_inputs(lines):
    """Display joint or legacy point counts, and mark forecasts not yet drawn."""
    samples = []
    for raw in lines:
        line = raw.strip()
        # Joint draws carry a Fisher forecast; legacy draws can identify the
        # forecast in a later proposal line, so keep their row until then.
        joint = re.fullmatch(
            r"(\w+)\s+(\d+) joint Fisher focused and (\d+) broad points\s+blocks (.+)",
            line,
        )
        pending = re.fullmatch(
            r"(\w+)\s+joint Fisher and points pending\s+blocks (.+)", line,
        )
        legacy = re.fullmatch(
            r"(\w+)\s+(\d+) focused and (\d+) broad points\s+blocks (.+)", line,
        )
        if joint:
            samples.append([
                _survey_case(joint[1]),
                joint[2],
                joint[3],
                joint[4],
                "joint Fisher",
            ])
        elif pending:
            samples.append([
                _survey_case(pending[1]),
                "–",
                "–",
                pending[2],
                "pending",
            ])
        elif legacy:
            samples.append([
                _survey_case(legacy[1]),
                legacy[2],
                legacy[3],
                legacy[4],
                "–",
            ])
        elif (samples and samples[-1][-1] == "–"
              and line.startswith("Proposal uses ")
              and line.endswith("with this example's priors.")):
            source = re.search(r"survey_fisher/(\w+)/reference", line)
            if source:
                samples[-1][-1] = _survey_case(source[1])
            elif "fisher_reference/w0wa " in line:
                samples[-1][-1] = "w₀wₐ"
            else:
                samples[-1][-1] = "shared"
        elif re.fullmatch(r"\d+/\d+ .+: \d+(?:\.\d+)? s", line):
            continue
        elif line:
            print("\t" + highlight_counts(display_paths(line)))
    if samples:
        has_pending = False
        has_draws = False
        for sample in samples:
            if sample[1] == "–":
                has_pending = True
            else:
                has_draws = True
        if has_pending:
            print("\tJoint Fisher forecasts and point draws are pending where marked.")
        if has_draws:
            print("\tDraws use each example’s priors.")
        print(f"\t{'Probe':<26}{'Focused':>8}{'Broad':>8}   {'Observables':<28}   Fisher proposal")
        for label, focused, broad, blocks, source in samples:
            print(f"\t{label:<26}{focused:>8}{broad:>8}   {blocks:<28}   {source}")


def _bias_inputs(lines):
    """Keep the JSON in the step log and summarize only the checked controls."""
    payload = []
    complete = False
    seen = set()
    for raw in lines:
        line = raw.strip()
        if not complete and (payload or line.startswith("{")):
            payload.append(raw.rstrip("\n"))
            complete = raw.rstrip() == "}" or (len(payload) == 1 and line.endswith("}"))
        if not line.startswith(('"', "Traceback ")):
            _show_diagnostic(line=line, seen=seen)

    try:
        # The producer writes JSON across several log lines. Interpret it
        # only after the closing brace, then print a shorter physical summary.
        report = json.loads("\n".join(payload))
        modes = report["modes"]
        quadratic_names = report["quadratic_names"]
        bins = len(quadratic_names)
        lo, hi = report["quadratic_prior"]
        scope = report["focused_scope"]
        methods = []
        for key in modes:
            if key.endswith(("_radial", "_production_caps")):
                continue
            methods.append(key.removesuffix("_matched").upper())
        gg = report["matched_gg_cap"]
        gs = report["matched_gs_cap"]
        start = report["radial_base"]
        end = report["radial_refined"]
        summary = []
        if scope == "Joint Fisher including all active quadratic biases":
            fisher_names = report["fisher_names"]
            focused = report["focused_count"]
            broad = report["broad_count"]
            if (not isinstance(fisher_names, list)
                    or not fisher_names
                    or len(set(fisher_names)) != len(fisher_names)
                    or not set(quadratic_names).issubset(fisher_names)
                    or focused != 25 or broad != 25):
                raise ValueError("inconsistent joint Fisher point report")
            summary.append(
                f"\t{focused} focused points use a joint Fisher over "
                f"{len(fisher_names)} parameters, including {bins} active b₂ biases."
            )
            summary.append(f"\t{broad} separate broad-prior points; b₂ prior [{lo:g}, {hi:g}].")
        elif scope == "Original survey coordinates only; b2 draws use flat prior":
            summary.append(
                f"\tEach point adds {bins} independent b₂ draws "
                f"from a uniform prior on [{lo:g}, {hi:g}]."
            )
            summary.append(
                "\tThe Fisher region applies to the original survey coordinates only."
            )
        else:
            raise ValueError(f"unrecognized focused scope: {scope!r}")
        summary.extend([
            f"\t{len(modes)} configurations   {', '.join(methods)}",
            f"\tMatched ℓ_max   gg {gg}   gs {gs}   Radial boost {start:g} → {end:g}",
        ])
        if "svd2_production_caps" in modes:
            native = modes["svd2_production_caps"]["native"]
            summary.append(f"\tSVD2 production ℓ_max   gg {native['nonlimber_lowrank_lmax']}"
                           f"   gs {native['lmax_nonlimber']}")
    except (ValueError, KeyError, TypeError, AttributeError):
        print(highlight("\tWARNING  Incomplete bias input report. See the step log.", "33"))
        return
    for line in summary:
        print(line)


def _distance_text(value):
    """Use the README notation for maxima while retaining nonfinite diagnostics."""
    try:
        number = float(value)
        if math.isfinite(number):
            return dchi2_text(number)
    except (ValueError, ArithmeticError):
        pass
    return value


def _bias_pair(key):
    """Spell out changes of engine, cap or radial sampling."""
    if key == "svd2_production_caps_vs_svd2_matched":
        return "SVD2 production vs matched caps"
    left, _, right = key.partition("_vs_")
    if right == left + "_radial":
        return left.upper() + " radial refinement"
    left = left.removesuffix("_matched")
    return left.upper() + " vs " + right.upper()


def _survey_messages(lines):
    """Omit MPI shutdown boilerplate and retain each distinct cause."""
    interrupted = False
    traceback = False
    cause = False
    seen = set()
    for raw in lines:
        line = raw.strip()
        # A traceback's indented source lines are useful in the full log;
        # the terminal summary keeps its exception and diagnostic messages.
        if line.startswith("Traceback "):
            traceback = True
            interrupted = True
            continue
        if traceback and raw.startswith(("  ", "\t")):
            if not _diagnostic(line) or line.startswith(("File ", "raise ")):
                continue
        if line.startswith(("MPI_ABORT was invoked", "[exception handler] --",
                            "prterun has exited due to process rank")):
            if not re.search(r"signal \d+|killed", line, re.I):
                interrupted = True
                continue
        if line.startswith(("Errorcode:", "NOTE: invoking MPI_ABORT",
                            "You may or may not see", '"abort". This may have caused',
                            "terminated by signals sent by prterun", "exactly when Open MPI",
                            "Proc: [[", "MPI work for ")):
            continue
        if not line or line.startswith("----"):
            continue
        if re.search(r"Error:|Exception:|\bFAIL\b|failed:|critical|fatal|\bkilled\b|signal \d+", line, re.I):
            cause = True
            if line in seen:
                continue
            seen.add(line)
        if traceback and re.match(r"^[\w.]+(?::|$)", line):
            if not _diagnostic(line):
                yield "FAIL  " + line
                cause = True
                continue
        yield raw
    if interrupted and not cause:
        yield "FAIL  Calculation interrupted. See the step log."


def _projection_report(lines):
    """Show which reference pair or candidate failed and keep the saved row IDs."""
    from .survey_points_and_blocks import COUNT, LIMIT

    seen = set()
    failed = False
    for raw in _survey_messages(lines):
        line = raw.strip()
        # The producer prints one failure per candidate with explicit row IDs.
        # Rephrase only its reason; do not recompute the producer's verdict.
        problem = re.fullmatch(r"FAIL\s+(\w+)\s+(\w+) at rows (\[[\d, ]+\])", line)
        if problem:
            key, reason, points = problem.groups()
            if not failed:
                print(f"\tRequired Δχ² < {LIMIT:g}. Rows 0–{COUNT - 1} are focused, "
                      f"{COUNT}–{2 * COUNT - 1} are broad.")
            pair = re.fullmatch(r"x(\d+)_to_x(\d+)_unstable", reason)
            if pair:
                reason = f"×{pair[1]} and ×{pair[2]} references disagree"
            elif reason == "x2_fails_focused":
                reason = "×2 fails the focused check"
            print(highlight(f"\tFAIL  {key}   {reason} at rows {points}", "31"))
            failed = True
        elif failed and line.endswith("cannot certify the listed projection settings"):
            print("\tProjection settings remain uncertified. See grid_selection.json for the scores.")
        elif (line.startswith(("Block isolation ", "Largest Δχ² vs ordinary settings"))
              or "max Δχ²" in line or re.search(r"\s+[-+.\de]+\s+[-+.\de]+$", line)):
            print("\t" + line)
        else:
            _show_diagnostic(line=line, seen=seen)


def _bias_comparison(lines):
    """Report ranks and samples separately, using only the producer's verdicts.

    The producer checks focused points at full precision. Broad maxima and
    the production-cap comparison are diagnostic. The step log keeps each
    failing point, the complete traceback and MPI's shutdown messages.
    """
    rows = {}
    failures = {}
    counts = None
    seen = set()
    for raw in _survey_messages(lines):
        line = raw.strip()
        # Focused maxima decide certification; broad maxima are displayed as
        # diagnostics and never promoted to a pass/fail decision here.
        row = re.fullmatch(
            r"\w+ (\w+_vs_\w+): focused max (\S+); broad max (\S+)", line,
        )
        if row:
            rows[row[1]] = (row[2], row[3])
            continue
        if line.startswith("Focused comparisons (Δχ² < "):
            counts = line
            continue
        failure = re.match(r"ValueError: \w+ focused projection distances exceed (\S+): ", line)
        if failure:
            limit = failure[1]
            details = line[failure.end():]
            for item in details.split(", "):
                point = re.fullmatch(r"(\w+_vs_\w+) point (\d+): (\S+)", item)
                if not point:
                    print(highlight("\tFAIL  Incomplete focused failure list. See the step log.", "31"))
                    break
                failures.setdefault(point[1], set()).add(int(point[2]))
            continue
        _show_diagnostic(line=line, seen=seen)

    if counts:
        print(highlight_counts("\t" + counts))
    if rows:
        print(f"\t{'Comparison':<34}{'Focused max Δχ²':>17}{'Broad max Δχ²':>17}")
        for key, (focused, broad) in rows.items():
            pair = _bias_pair(key)
            print(f"\t{pair:<34}{_distance_text(focused):>17}{_distance_text(broad):>17}")
        print("\tBroad points are diagnostic only.")
        if "svd2_production_caps_vs_svd2_matched" in rows:
            print("\tThe SVD2 production-cap comparison is also diagnostic.")
    for key, indices in failures.items():
        print(highlight(f"\tFAIL  {_bias_pair(key)}   {len(indices)} focused points "
                        f"with Δχ² ≥ {limit} or nonfinite", "31"))
    if failures:
        print("\tSee the step log for the individual points.")


def _fourier_scan(lines):
    """Align measured maxima and retain the scan's own selection and warnings."""
    seen = set()
    for raw in lines:
        line = raw.strip()
        # Preserve the producer's cap selection; this parser only aligns its
        # focused and broad maxima into a compact terminal table.
        if line.startswith("candidate\t"):
            print(f"\t{'ℓ_max':<16}{'Focused max Δχ²':>18}{'Broad max Δχ²':>18}")
            continue
        row = re.fullmatch(r"(production|cap_\d+)\t(\S+)\t(\S+)", line)
        if row:
            label = row[1].removeprefix("cap_").capitalize()
            print(f"\t{label:<16}{_distance_text(row[2]):>18}{_distance_text(row[3]):>18}")
            continue
        check = re.fullmatch(
            r"(\d+) vs (\d+) max full: focused (\S+), broad (\S+)", line,
        )
        if check:
            print(f"\t{check[1]} vs {check[2]}   Largest Δχ²   "
                  f"focused {_distance_text(check[3])}   broad {_distance_text(check[4])}")
        elif line.startswith("First focused cap with all Δχ² < "):
            print("\t" + line.replace("First focused cap", "First focused ℓ_max"))
        elif not line.startswith(("Resolved CAMB:", "Source hashes:")):
            _show_diagnostic(line=line, seen=seen)


def show_step(
    stage,  # stage number
    name,  # step name in progress.txt
    ranks,  # rank count of the computation
    lines,  # step output from tee
):
    """Show decisions and diagnostics. The log retains every input line."""
    lines = _terminal_lines(lines)
    if name in ("baseline_yamls", "unit_tests", "w0wa_replay_shear", "w0wa_replay_3x2pt"):
        show_initial_checks(name=name, lines=lines)
        return
    emulator = name.startswith("emulator_") and str(stage) == "7"
    title_key = name.removesuffix("_focused") if emulator else name
    title = _step_title(title_key)
    title = title.replace("3x2pt", "3×2pt").replace("W0wa", "w0wa")
    title = title.replace("2x2pt", "2×2pt").replace("6x2pt", "6×2pt")
    title = title.replace("4x2pt n", "4×2pt+N").replace("6×2pt n", "6×2pt+N")
    if emulator or 1 < ranks or name.startswith(("w0wa_lcdm_baseline_", "w0wa_table1_",
                                     "w0wa_retime_")):
        unit = "rank" if 1 == ranks else "ranks"
        title += f"  ·  {ranks} MPI {unit}"
    print(highlight(f"  [{stage}] {title}"))
    if name in ("worker_preflight", "survey_preflight", "fourier_cap_preflight"):
        for line in lines:
            if name != "worker_preflight" and line.startswith("OpenMP libraries"):
                continue
            if line.startswith(("OpenMP checked ", "OpenMP libraries", "skipped: no affinity API",
                                "FAIL ", "RuntimeError:", "ImportError:", "ModuleNotFoundError:")):
                print("\t" + line.strip(), flush=True)
        return
    if name in ("survey_inputs", "survey_draws"):
        _show_survey_inputs(lines)
        return
    if name.startswith("bias_check_"):
        _bias_inputs(lines)
        return
    if name.startswith("bias_fisher_"):
        seen = set()
        reported = False
        for raw in lines:
            line = raw.strip()
            summary = re.fullmatch(
                r"Joint Fisher\s+\d+ parameters\s+\d+ focused points "
                r"\(\d+ inner, \d+ shell\)\s+\d+ broad-prior points",
                line,
            )
            if summary:
                if not reported:
                    print("\t" + line)
                    reported = True
                continue
            if line.startswith(("Traceback ", '"', "{", "}")):
                continue
            _show_diagnostic(line=line, seen=seen)
        if not reported:
            print(highlight(
                "\tWARNING  Missing joint Fisher summary. See the step log.", "33"
            ))
        return
    if name.startswith("bias_compare_"):
        _bias_comparison(lines)
        return
    if name.startswith("projections_"):
        _projection_report(lines)
        return
    if name == "fourier_cap_scan":
        _fourier_scan(lines)
        return
    if name in ("fiducial_pytest", "fastpt_default", "fastpt_high"):
        show_fiducial(
            lines=lines,
            ranks=ranks,
            fastpt=name != "fiducial_pytest",
        )
        return
    if emulator:
        show_emulator(name=name, lines=lines)
        return
    if name == "ee2_benchmark":
        show_ee2_benchmark(lines=lines)
        return
    fisher = name.startswith(("fisher_summary_", "fom_"))
    if fisher or name.startswith("accuracy_"):
        lines = _survey_messages(lines)
    nonlimber = name in ("nonlimber_focused", "nonlimber_scan")
    if nonlimber:
        print("      Non-Limber ℓ_max limits how far the exact calculation runs.")
        print("      Tighter tolerances delay the switch to Limber. Zero disables early exit.")
    if name == "bias_compare":
        print("      Compare clustering predictions at 25 focused and 25 broad points.")
    if name == "bias_radial":
        print("      Recheck the largest FKEM–SVD16 difference in each sample.")
    if name.startswith(("nonlimber_boost_focused", "nonlimber_boost_broad")):
        print("      Increase radial sampling with the early-exit tolerances held fixed.")
    if name == "w0wa_preflight" or name.startswith("thread_checks_"):
        print("      Repeat a focused point, change parameters, then return to it.")
        print("      Compare CosmoLike predictions using one and multiple threads.")
    if name.startswith("w0wa_lcdm_baseline_"):
        print("      Compare predictions with the high-accuracy w0wa reference.")
        print("      Broad points guide postprocessing. They do not set MCMC accuracy.")
    if name.startswith("w0wa_table1_"):
        print("      Compare the combined postprocessing predictions with the high-accuracy w0wa reference.")
    if name.startswith("w0wa_retime_"):
        print("      Time ten points per probe after warm-up.")
        print("      Each point stays on one rank across settings and its ΛCDM twin.")
    if name == "nmodels":
        print("      Compare 50 broad and held draws and 25 focused draws.")
        lines = nmodels_lines(lines, ranks)
    if name.startswith("cost_"):
        lines = cost_lines(name, lines)
    if name.startswith("w0wa_"):
        lines = worker_errors(lines)
    sample = "focused points" if "focused" in name else "broad and held points"
    if "integration_scan" == name:
        lines = scan_lines(lines=lines)
    seen = set()
    for raw in lines:
        line = raw.rstrip("\n").replace("\033[0m", "")
        if not line or re.fullmatch(r"baseline report: .+ runs the baseline settings", line):
            continue
        if re.fullmatch(r"\[[^]]+\] Rank \d+ bound to (package|socket)\[.+\]", line):
            continue
        if re.fullmatch(r"  rank \d+: point \d+/\d+ (?:\([\d.]+ s\)|done)", line):
            continue
        if line.startswith("Prepared ") and name.startswith(("fisher_prepare_", "benchmark_prepare")):
            continue
        if line.startswith(("# time: ", "baseline report: 0 setting", "MPI work for ")):
            continue
        if "bias_points" == name and line.startswith("  broad slot "):
            continue
        if re.search(r"\d+ checked, \d+ passed, \d+ failed", line):
            print(highlight_counts(line))
            continue
        # The grid table describes a numerical error. It is saved in the
        # step log, along with all the other measurements for this grid.
        if name.startswith("grid_") and line.startswith("|") and "| finer reference:" in line:
            continue
        if re.search(r"\b(warn(?:ing)?|error|fail(?:ed|ure)?|fatal|critical|traceback|exception)\b",
                     line, re.I):
            color = "33" if re.search(r"\bwarn(?:ing)?\b", line, re.I) else "31"
            print(highlight(display_paths(line), color))
            continue
        if line.lstrip().lower().startswith(("installed ", "wrote ", "saved ", "pinned ",
                                            "kept ", "published ", "record written: ",
                                            "records written: ", "figure written: ")):
            continue
        if re.fullmatch(r"manifest: \d+ files pinned", line):
            continue
        if name.startswith("bias_"):
            if line == "Removed no burn in" or re.fullmatch(r"\d+/\d+ \S+: [\d.]+ s", line):
                continue
            if line.startswith("Native FKEM/SVD caps, SVD switch and rank:"):
                continue
            if re.match(r"^(BEGIN |END )?(?:fkem|svd\d+)(?:_\w+)? (?:point |fiducial)", line):
                continue
            if "C_gg_lowrank_decomp_work:" in line and "entries clamped to" in line:
                continue
        if name == "integration_scan" and re.fullmatch(
                r"(?:ok|OK|-{5,}|Ran 1 test in [\d.]+s)", line.strip()):
            continue
        if name.startswith(("grid_", "nonlimber_")):
            if line.startswith("plan: "):
                plan = re.search(r"(focused|broad) sample, (\d+) points", line)
                if "plan" not in seen:
                    seen.add("plan")
                    if plan:
                        group = plan[1]
                        if name in ("nonlimber_limber_broad", "nonlimber_boost_broad"):
                            group = "broad and held"
                        print(f"      Checking {plan[2]} {group} points")
                    elif name == "nonlimber_joint":
                        print("      Checking 50 broad and held points and 3 boundary points")
                continue
            if line.startswith(("likelihood: ", "baseline likelihood: ", "CAMB: ",
                                "the example ships ", "reference store, ",
                                "early-exit tolerances in use ")):
                continue
            if name == "nonlimber_joint":
                if re.match(r"^  \w+: \{'level': ", line):
                    continue
                if line.startswith("| joint |"):
                    _, _, broad, boundary, _ = line.split("|")
                    print("      Largest Δχ² (row) comparing both settings together")
                    print(f"        Broad and held   {broad.split('/')[0].strip()}")
                    print(f"        Boundary         {boundary.strip()}")
                    continue
            if show_selection(line):
                continue
            if line.startswith("CHANGED: "):
                print("      Updated " + line[9:].split("; replaced record:")[0])
                continue
            if line.startswith("NLA null check ") and "identical vectors bit for bit" in line:
                print("      NLA predictions are unchanged when the FAST-PT grid changes.")
                continue
        if line.startswith("Native postprocessing setting unchanged:"):
            print("      Postprocessing integration settings unchanged.")
            continue
        if name.startswith("w0wa_"):
            if show_w0wa_accuracy_line(name=name, line=line):
                continue
            if " runs the selection of " in line:
                print("      The example YAML under chains/ already uses the selected settings.")
                continue
            if line.startswith("reference stability (high against finer):"):
                print("      " + line.split(" (every row:")[0].replace("delta chi2", "Δχ²"))
                continue
            if re.match(r"reference \w+ \([^)]*rows\):", line):
                continue
        if line.startswith("working copies: "):
            count = re.search(r"\((\d+) yaml lines changed in ", line)
            if count and "0" == count[1]:
                print("      The YAML copies under chains/ already use the selected settings.")
            elif count:
                print("      Updated this run's YAMLs under chains/. Project defaults unchanged.")
            else:
                print(display_paths(line))
            continue
        if nonlimber and line.startswith("# "):
            if line.startswith("# points: "):
                groups = re.search(r"(\d+) drawn, (\d+) held", line)
                if groups and "0" != groups[2]:
                    sample = f"points ({groups[1]} broad, {groups[2]} held)"
            nonlimber_result(line=line, sample=sample)
            continue
        if "galaxy_shear_limber" == name and re.match(r"^(focused|broad) \d+/", line):
            continue
        if name.startswith("nmodels_frozen"):
            if re.match(r"^  model \d+/\d+: .+ vector \([\d.]+ s\)$", line):
                continue
            if line.startswith(("N-models ", "  building the ", "  built in ",
                                "  native controls ", "  CAMB boost=", "  native OpenMP=")):
                continue
        if "bias_windows" == name:
            cut = re.fullmatch(r"(\w+): (\d+)/(\d+), kcut=\S+ (IR|UV)", line)
            if cut:
                if "UV" == cut[4] and cut[2] == cut[3]:
                    print(f"      {cut[1]} complete ({cut[3]} cutoffs)")
                continue
        if name.startswith(("integration_focused_", "grid_", "nonlimber_")):
            if line.startswith(("# selected ", "# Lambda-CDM example setting:",
                                "# reference stability: cap", "# no candidate")):
                if not line.startswith("# selected MCMC setting: ("):
                    print("      " + display_paths(line[2:]))
                continue
            if line.startswith(("# ", "|", "building the model of ", "Installed ")):
                continue
            if "no stored entry with this key" in line or ": building the model at " in line:
                continue
            trial = re.match(r"^  (\w+) \(.+\): (\d+) points on \d+ ranks", line)
            if trial:
                if trial[1] not in seen:
                    seen.add(trial[1])
                    model = trial[1].split("_")[-1].upper()
                    print(f"      Checking {trial[2]} {sample} with {model}")
                continue
            if re.fullmatch(r"  \w+ \(.+\): [\d.]+ s per evaluation \(first .+\)", line):
                continue
            if re.match(r"^\s*\w+: \(.+\) largest focused delta chi2", line):
                continue
        if name.startswith("integration_focused_"):
            # The readable summary follows the complete machine-readable table.
            if re.fullmatch(r"\d+ \S+ \S+ \S+ \w+ \S+ \S+ \d+ (yes|no)", line):
                continue
            if ": selected MCMC native setting (" in line:
                continue
        if fisher:
            if line.startswith("Running: ") and "/check_fom_convergence.py " in line:
                continue
            # Rank zero reports only its own job indices, not overall progress.
            if re.fullmatch(r"\d+/\d+ \S+: [\d.]+ s", line):
                continue
            if re.fullmatch(r"\w+_accuracy \(.+\): [\d.]+ s\. Model evaluations "
                            r"per rank: \[[\d, ]+\]; total=\d+\.", line):
                continue
            if line.startswith("Estimated FoM shift ") and line.endswith("passed."):
                continue
            if line.startswith(("    1. ", "    2. ", "      Selected ")):
                print(highlight(line))
                continue
            total = re.fullmatch(r"Total standalone Fisher calibration: ([\d.]+) s", line)
            if total:
                print("      Method: “Why one full Fisher calculation is enough” "
                      "in the test guide.")
                print(f"      Fisher time: {float(total[1]):.2f} s")
                continue
            # The driver itself schedules the next draw.
            if line.startswith("Next: fisher_region.py draw --tables "):
                continue

        if line.startswith(("# setting ", "  old payload SHA-256 ", "  new payload SHA-256 ",
                            "Payload SHA-256 of ", "record written: ")):
            continue
        if " already holds the selection of " in line:
            continue
        print(display_paths(line))
