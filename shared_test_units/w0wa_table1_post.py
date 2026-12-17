"""Shared postprocessing evaluation and record production."""

from copy import deepcopy
import json
import os
from pathlib import Path
import numpy as np

ROW_KEYS = ("integration_accuracy", "integration_accuracy_ss",
            "integration_accuracy_gs", "integration_accuracy_gg",
            "lmax_nonlimber", "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs")


def standard_row_explanation(row_label):
    """Describe the selected native row and the high CAMB setting.

    Arguments:
      row_label = selected CosmoLike postprocessing row label.

    Returns:
      lines for the postprocessing record header.
    """
    return [f"# CosmoLike keys: the selected row of cosmolike_postprocessing.json "
            f"({row_label}); kmax_boltzmann and CAMB: the high candidate "
            "of the w0wa scan"]


def table1_setting(probe, ladder, output_root):
    """Return the Table 1 postprocessing setting of one probe.

    The "high" candidate with the ROW_KEYS of the selected row of the
    CosmoLike postprocessing scan; every other CosmoLike key of that row must
    already equal the one of "high".

    Arguments:
      probe       = 'shear' or '3x2pt'.
      ladder      = (name, setting) pairs from accuracy.candidates().
      output_root = the folder of the w0wa records (w0wa_accuracy/).

    Returns:
      (setting, row_label): setting = {'likelihood': dict, 'camb': dict};
      row_label = the label of the selected row in the scan record.

    Raises:
      ValueError when another key of the selected row differs from "high".
    """
    path = output_root / probe / "cosmolike_postprocessing.json"
    record = json.loads(path.read_text())
    row = record["post_controls"]["likelihood"]
    setting = deepcopy(dict(ladder)["high"])
    for key in ROW_KEYS:
        # the shear row's non-Limber keys equal those of high (shear does
        # not read them)
        if key in row:
            setting["likelihood"][key] = row[key]
    differ = []
    for key, value in row.items():
        if "kmax_boltzmann" != key and setting["likelihood"].get(key) != value:
            differ.append(f"{key}: high {setting['likelihood'].get(key)}, row {value}")
    if differ:
        raise ValueError("The selected row and high differ beyond the integration "
                         "and non-Limber keys and kmax_boltzmann: " + "; ".join(differ))
    return setting, record["post_label"]


def summary(accuracy, distance):
    """Return (largest, median, count >= LIMIT) of one set of distances."""
    return (float(np.max(distance)), float(np.median(distance)),
            int(np.count_nonzero(distance >= accuracy.LIMIT)))


def old_record_rows(path, setting_sha, finer_sha, focused_sha, broad_sha):
    """Return {(bank, row): (delta_chi2, cosmolike_s, camb_s)} of an existing record.

    Arguments:
      path        = Path of the existing table1_postprocessing.txt.
      setting_sha = canonical SHA-256 of the current combined postprocessing setting.
      finer_sha   = canonical SHA-256 of the current finer reference
                    setting.
      focused_sha = canonical SHA-256 of the current focused rows.
      broad_sha   = canonical SHA-256 of the previous broad rows in order.

    Raises:
      ValueError when the record holds another setting, finer reference or
      focused points, or times of another OpenMP thread count (then every
      row must be evaluated again).
    """
    text = path.read_text()
    # kept times mix with new ones only at the same thread count
    threads = os.environ["OMP_NUM_THREADS"]
    if f"(report only, {threads} OpenMP threads)" not in text:
        raise ValueError(f"{path} holds times of another thread count than {threads}; "
                         "run without --reuse-rows-from")
    for label, value in (("setting sha256 (canonical JSON)", setting_sha),
                         ("finer reference setting sha256 (canonical JSON)", finer_sha)):
        if f"# {label}: {value}\n" not in text:
            raise ValueError(f"{path} holds another {label}; run without --reuse-rows-from")
    # The old scores are indexed by position. A different order for the
    # same points would silently attach each score to another cosmology.
    for bank, digest in (("focused", focused_sha), ("broad", broad_sha)):
        headers = [line for line in text.splitlines() if line.startswith(f"# {bank} points:")]
        if len(headers) != 1 or not headers[0].endswith(f", rows sha256 {digest}"):
            raise ValueError(f"{path} holds other {bank} points or a different row order. "
                             "Run without --reuse-rows-from.")
    rows = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        bank, row, delta, cosmolike, camb = line.split()
        rows[(bank, int(row))] = (float(delta), float(cosmolike), float(camb))
    return rows


def measure_table(
    accuracy,
    probe,  # shear or 3x2pt
    points,  # ordered broad and focused point lists
    evaluated,  # indices that need new postprocessing predictions
    setting,  # combined postprocessing controls
    baseline,  # ΛCDM MCMC controls used for the time ratios
    work,  # directory of evaluation files
    mpi_comm,  # optional communicator
):
    """Time both broad predictions on the same rank and restore point order.

    Each group uses its original warm-up and its own model. A partial
    refresh retains the original broad point numbers for rank assignment.
    Only rank zero needs the assembled vectors, masks and times.

    Arguments:
      accuracy  = project w0wa accuracy driver module.
      probe     = "shear" or "3x2pt".
      points    = {"broad": [point, ...], "focused": [point, ...]}, each
                  point a {name: value} dict, in bank order.
      evaluated = {"broad": [index, ...], "focused": [index, ...]}: the
                  rows of each bank that need new postprocessing predictions.
      setting   = the combined postprocessing setting, {"likelihood": dict, "camb": dict}.
      baseline  = the LCDM MCMC setting, timed at every broad point for the
                  time ratios.
      work      = Path of the folder of the evaluation files.
      mpi_comm  = MPI communicator, or None for one process.

    Returns:
      (measured, mcmc) on rank 0: measured = {bank: evaluate() result of
      the combined postprocessing setting} for each evaluated bank, mcmc = the evaluate()
      result of the MCMC setting at every broad point; (None, None) on the
      other ranks.
    """
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    # Rank pairing: paired_owners assigns each point of a group to one
    # rank. With the focused rows to evaluate there are two groups, and
    # they take disjoint halves of the ranks. The MCMC job below reuses
    # broad_ranks, so a broad point runs the combined postprocessing setting and the MCMC
    # setting on the same rank: its time ratio compares two times taken on
    # the same cores.
    groups = 2 if evaluated["focused"] else 1
    broad_ranks = accuracy.paired_owners(
        count=len(points["broad"]),
        size=size,
        groups=groups,
    )
    jobs = []
    owners = []
    names = []
    for bank in ("broad", "focused"):
        if not evaluated[bank]:
            continue
        indices = evaluated[bank]
        ranks = broad_ranks
        if bank == "focused":
            ranks = accuracy.paired_owners(
                count=len(points[bank]),
                size=size,
                group=1,
                groups=groups,
            )
        names.append(bank)
        jobs.append({
            "probe": probe,
            "setting": setting,
            "rows": [points[bank][i] for i in indices],
            "target": work / f"table1_post_{bank}.npz",
        })
        # a partial refresh keeps each point's rank of the full bank
        owners.append([ranks[i] for i in indices])
    jobs.append({
        "probe": probe,
        "setting": baseline,
        "rows": points["broad"],
        "target": work / "table1_mcmc_broad.npz",
    })
    owners.append(broad_ranks)
    results = accuracy.evaluate_pairs(
        jobs=jobs,
        owners=owners,
        mpi_comm=mpi_comm,
    )
    # evaluate_pairs returns the results on rank 0 and None elsewhere
    if results is None:
        return None, None
    # the last result is the MCMC job; the others follow names
    measured = dict(zip(names, results[:-1], strict=True))
    return measured, results[-1]


def score(
    accuracy,
    producer,
    project,
    table1_setting,
    row_explanation,
    probe,  # shear or 3x2pt
    output_root,  # directory of each probe's records
    work_root,  # directory of temporary evaluations
    dry_run,  # verify inputs only
    old_table=None,  # optionally reuse previously measured rows
    mpi_comm=None,  # distribute complete point pairs
    records_root=None,  # existing inputs if separate from the destination
):
    """Evaluate and score the combined postprocessing setting of one probe; write its record.

    Arguments:
      accuracy        = project w0wa accuracy driver module.
      producer        = path of the project scorer for provenance.
      project         = project name in the record header.
      table1_setting  = project function that joins native and CAMB controls.
      row_explanation = project function that describes that joined row.
      probe       = "shear" or "3x2pt".
      output_root = destination for the new postprocessing table.
      records_root = existing inputs, defaulting to output_root.
      work_root   = Path of the folder of the evaluation files.
      dry_run     = True stops after the input checks and the reference
                    lookup; nothing is evaluated or written.
      old_table   = Path of the previous broad bank (prior_25.txt); the
                    rows of its unchanged points are kept from the existing
                    record. None evaluates every row.
      mpi_comm    = MPI communicator, or None for one process.

    Returns:
      nothing.

    Raises:
      ValueError when the setting is looser than the LCDM postprocessing
      setting, when its non-Limber cap exceeds the reference's, when the
      preflight receipt or a stored reference does not match, when the
      committed record would get times of another thread count, or when a
      stored reference fails its row check.

    Side effects:
      writes the evaluation files in <work_root>/<probe>/ and, on rank 0,
      <output_root>/<probe>/table1_postprocessing.txt; prints the record
      header.
    """
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    if records_root is None:
        records_root = output_root
    # Step 1: the w0wa example, the ladder, the finer reference and the
    # certified point banks, exactly as the w0wa scan builds them.
    info, like = accuracy.configuration(probe)
    ladder, finer = accuracy.candidates(info, like, probe)
    accuracy.verify_lcdm_start(probe)
    points = accuracy.bank(probe, info)
    setting, row_label = table1_setting(probe, ladder, records_root)
    # The setting must be at least as strict as the LCDM postprocessing
    # setting in every key, so it also serves LCDM chains.
    floor = accuracy.lcdm_post_floor(probe)
    problems = accuracy.lcdm_floor_problems(setting["likelihood"], floor)
    if root:
        print(f"{probe} LCDM postprocessing floor: {floor}", flush=True)
    # CAMB: no key below the LCDM example's, and the k range CAMB computes
    # no smaller. Cobaya's CAMB runs to the larger of the k the likelihood
    # asks for (kmax_boltzmann x accuracyboost) and extra_args kmax.
    lcdm_camb = accuracy.verify_lcdm_start(probe)["CAMB"]
    for key, value in lcdm_camb.items():
        if setting["camb"][key] < value:
            problems.append(f"CAMB {key} {setting['camb'][key]} (floor {value})")
    likelihood = setting["likelihood"]
    asked = likelihood["kmax_boltzmann"] * likelihood["accuracyboost"]
    k_range = max(asked, setting["camb"]["kmax"])
    lcdm_asked = floor["kmax_boltzmann"] * floor["accuracyboost"]
    lcdm_k_range = max(lcdm_asked, lcdm_camb["kmax"])
    if k_range < lcdm_k_range:
        problems.append(f"CAMB k range {k_range} (floor {lcdm_k_range})")
    if problems:
        raise ValueError("The combined postprocessing setting is looser than the LCDM postprocessing "
                         "setting in " + "; ".join(problems) + "; run "
                         "test_w0wa_accuracy.py --cosmolike-postprocessing --reselect "
                         "(stored distances, no model) or --cosmolike-postprocessing "
                         "again")
    # The score measures the setting only when the reference computes the
    # non-Limber terms over at least as many multipoles as the setting.
    cap = setting["likelihood"].get("lmax_nonlimber")
    reference_cap = finer["likelihood"].get("lmax_nonlimber")
    if cap is not None and reference_cap is not None and cap > reference_cap:
        raise ValueError(f"The combined postprocessing setting has the non-Limber cap {cap}, above the "
                         f"cap {reference_cap} of the finer reference; the score would "
                         "measure the reference's truncation, not the setting.")
    # A standalone reselect writes a new scan but performs no preflight.
    # Locate the receipt independently and check its complete provenance.
    receipt = "preflight/runtime_preflight.json"
    receipt_root = records_root
    if records_root != output_root:
        receipt_root = accuracy.accuracy_driver.records_for(probe, receipt)
    problem = accuracy.receipt_problem(
        receipt_root / probe / receipt,
        accuracy.provenance(probe, info, ladder, finer), ladder, finer)
    if problem is not None:
        raise ValueError(problem)

    # Step 2: the finer references of the scan at both banks, from the
    # store: "finer" at the focused rows, "broad_finer" at the broad rows.
    # The keys are those of accuracy.stored_references; the lookup asks
    # for a row check (check=True) of an entry computed with older sources.
    #
    # Only rank 0 reads the store. An error there is caught and turned into
    # text, which bcast then sends to every rank (on the other ranks it
    # replaces their own None): all ranks raise together. A rank-0 error
    # raised alone would leave the other ranks waiting forever in the next
    # collective call (the evaluation of Step 3). store, stored, labels and
    # changed exist on rank 0 only; the other ranks return before Step 4
    # reads them.
    from shared_test_units import reference_store
    problem = None
    try:
        if root:
            store = reference_store.open_store(tests_dir=accuracy.TESTS, producer=producer)
            stored = accuracy.stored_references(probe, like, ladder, finer, points, store)
            labels = {"broad": "broad_finer", "focused": "finer"}
            for rows, label in labels.items():
                entry = reference_store.lookup(context=store, key=stored[label]["key"],
                                               check=True)
                stored[label]["entry"] = entry
                if entry is None:
                    raise ValueError(f"The reference store holds no {label} reference for the "
                                     f"current computation ({stored[label]['key']['reason']}); "
                                     "run test_w0wa_accuracy.py --run first")
                print(f"{probe} {rows} reference ({label}): {entry['file']}, row check "
                      f"{'pending' if entry['check_pending'] else 'not needed'}", flush=True)
            # the likelihood keys of the setting that differ from the MCMC setting
            base = dict(ladder)["base"]["likelihood"]
            changed = {}
            for key, value in setting["likelihood"].items():
                if base.get(key) != value:
                    changed[key] = value
            print(f"{probe} combined postprocessing setting, likelihood keys that differ from MCMC: {changed}; "
                  f"CAMB AccuracyBoost {setting['camb']['AccuracyBoost']}, k_per_logint "
                  f"{setting['camb']['k_per_logint']}, kmax {setting['camb']['kmax']}", flush=True)
    except Exception as error:
        problem = f"Postprocessing inputs for {probe}: {error}"
    if mpi_comm is not None:
        problem = mpi_comm.bcast(problem, root=0)
    if problem is not None:
        raise ValueError(problem)
    # A record explicitly published in the repository holds the time ratios
    # used in the guide, so it requires the published thread count.
    from shared_test_units.common import TIMING_OMP_THREADS
    if (output_root.resolve() == accuracy.PUBLISHED.resolve()
            and os.environ.get("OMP_NUM_THREADS") != TIMING_OMP_THREADS):
        raise ValueError(
            f"The committed record holds published time ratios, and this run uses "
            f"{os.environ.get('OMP_NUM_THREADS', 'unset')} OpenMP threads. Published times use "
            "the timing count: five threads, or every usable core of a machine "
            f"with fewer than five ({TIMING_OMP_THREADS} here). Rerun with "
            f"OMP_NUM_THREADS={TIMING_OMP_THREADS}, or give --output another folder.")
    if dry_run:
        return

    # Step 3: the combined postprocessing setting at both banks and the MCMC setting at the
    # broad bank; each evaluate() call builds a fresh model.
    work = work_root.resolve() / probe
    work.mkdir(parents=True, exist_ok=True)
    # with --reuse-rows-from: the kept rows of the existing record, and the
    # broad rows to evaluate (indices into the bank)
    evaluated = {"broad": list(range(len(points["broad"]))),
                 "focused": list(range(len(points["focused"])))}
    kept = {}
    if old_table is not None:
        from shared_test_units.reference_store import read_point_table
        old_points = read_point_table(old_table)
        previous = output_root / probe / "table1_postprocessing.txt"
        if records_root != output_root and not previous.is_file():
            folder = accuracy.accuracy_driver.records_for(probe, previous.name)
            previous = folder / probe / previous.name
        old_rows = old_record_rows(
            previous, accuracy.canonical(setting), accuracy.canonical(finer),
            accuracy.canonical(points["focused"]), accuracy.canonical(old_points),
        )
        evaluated["focused"] = []
        for index in range(len(points["focused"])):
            kept[("focused", index)] = old_rows[("focused", index)]
        evaluated["broad"] = []
        for index, point in enumerate(points["broad"]):
            if point in old_points:
                kept[("broad", index)] = old_rows[("broad", old_points.index(point))]
            else:
                evaluated["broad"].append(index)
        if root:
            print(f"{probe}: {len(kept)} rows kept from the record; broad rows evaluated: "
                  f"{evaluated['broad']}", flush=True)
    measured, mcmc = measure_table(
        accuracy=accuracy,
        probe=probe,
        points=points,
        evaluated=evaluated,
        setting=setting,
        baseline=dict(ladder)["base"],
        work=work,
        mpi_comm=mpi_comm,
    )
    if not root:
        return

    # Step 4: delta chi2 against the stored finer reference. A pending
    # entry first passes the row check: the finer setting computed again
    # at one stored row (a fresh model), compared with the stored row.
    # reference_result then checks the stored precision digest, mask and
    # row count against the measured setting before lending them.
    distance = {}
    for rows, label in labels.items():
        if not evaluated[rows]:
            continue
        entry = stored[label]["entry"]

        # finer_row reads rows and label of this loop pass; check_stored_row
        # calls it within the pass, so the values cannot change meanwhile
        def finer_row(row):
            """Return the finer data vector at one stored row (n_data,).

            Arguments:
              row = index of the row in points[rows].
            """
            result = accuracy.evaluate(probe, finer, [points[rows][row]],
                                       work / f"table1_check_{label}.npz")
            return result["vectors"][0]

        passed = reference_store.check_stored_row(
            context=store, key=stored[label]["key"], entry=entry,
            precision=measured[rows]["precision"], evaluate_row=finer_row)
        print(f"{probe} {label}: {stored[label]['key']['reason']}", flush=True)
        if not passed:
            raise ValueError(f"The stored {label} reference failed its row check; "
                             "run test_w0wa_accuracy.py --run to compute it again")
        # the reference rows of the evaluated points; the anchor of the
        # stored entry's checks has one row per point of the bank
        anchor = measured[rows]
        if "broad" == rows:
            anchor = mcmc
        # positional arguments of reference_result: the stored entry;
        # measured = None (the reference is read from the store, not
        # computed here); the anchor, whose precision and mask it takes; the
        # store; root = True (only rank 0 reaches this line)
        reference = accuracy.reference_result(stored[label], None, anchor, store, True)
        reference = dict(reference)
        reference["vectors"] = reference["vectors"][evaluated[rows]]
        distance[rows] = accuracy.distances(measured[rows], reference)

    # the rows of every bank, in bank order: (delta chi2, CosmoLike s, CAMB s)
    table = {}
    for rows in ("broad", "focused"):
        table[rows] = []
        for index in range(len(points[rows])):
            if index in evaluated[rows]:
                position = evaluated[rows].index(index)
                cost = measured[rows]["costs"][position]
                table[rows].append((float(distance[rows][position]), float(cost[0]),
                                    float(cost[1])))
            else:
                table[rows].append(kept[(rows, index)])
        distance[rows] = np.array([row[0] for row in table[rows]])

    # Step 5: time ratios over the broad rows (report only), defined as in
    # Table 1: CosmoLike = ratio of the mean times, CAMB = median of the
    # per-row ratios. Column 0 of costs is CosmoLike, column 1 CAMB.
    post_costs = np.array([row[1:] for row in table["broad"]])
    mcmc_costs = mcmc["costs"]
    cosmolike_ratio = float(np.mean(post_costs[:, 0]) / np.mean(mcmc_costs[:, 0]))
    camb_ratio = float(np.median(post_costs[:, 1] / mcmc_costs[:, 1]))
    total_ratio = float(np.median(post_costs.sum(axis=1) / mcmc_costs.sum(axis=1)))

    # Step 6: the record (paths relative to Cocoa/).
    script = str(Path(producer).resolve().relative_to(accuracy.COCOA))
    folder = accuracy.REFERENCE / probe
    lines = [
        f"# {project} w0wa {probe}: the combined postprocessing setting scored as one "
        f"setting against the finer reference of the w0wa scan",
        f"# producer: {script}",
        *row_explanation(row_label),
        f"# setting, likelihood keys that differ from the MCMC setting: "
        f"{json.dumps(changed, sort_keys=True)}",
        f"# setting, CAMB: AccuracyBoost {setting['camb']['AccuracyBoost']}, "
        f"k_per_logint {setting['camb']['k_per_logint']}, kmax {setting['camb']['kmax']}",
        f"# setting sha256 (canonical JSON): {accuracy.canonical(setting)}",
        f"# finer reference setting sha256 (canonical JSON): {accuracy.canonical(finer)}",
        f"# broad points: prior_25.txt sha256 {accuracy.digest(folder / 'prior_25.txt')}, "
        f"rows sha256 {accuracy.canonical(points['broad'])}",
        f"# focused points: focused_25_joint.txt sha256 "
        f"{accuracy.digest(folder / 'focused_25_joint.txt')}, "
        f"rows sha256 {accuracy.canonical(points['focused'])}",
    ]
    for line in reference_store.usage_lines(store):
        lines.append("# " + line)
    lines.append(f"# limit: delta chi2 < {accuracy.LIMIT:g} at every point")
    for rows in ("broad", "focused"):
        largest, median, failures = summary(accuracy, distance[rows])
        lines.append(f"# {rows}: largest delta chi2 {largest:.6g}, median {median:.6g}, "
                     f"points >= {accuracy.LIMIT:g}: {failures} of {len(distance[rows])}")
    lines.append(f"# time over the MCMC setting at the broad points (report only, "
                 f"{os.environ['OMP_NUM_THREADS']} OpenMP threads): CosmoLike "
                 f"{cosmolike_ratio:.3g} (ratio of the means), CAMB {camb_ratio:.3g} "
                 f"(median of the per-point ratios), CosmoLike + CAMB {total_ratio:.3g} "
                 f"(median of the per-point ratios)")
    from shared_test_units.common import TIMING_OMP_THREADS
    if os.environ["OMP_NUM_THREADS"] != TIMING_OMP_THREADS:
        lines.append(f"# not the timing count {TIMING_OMP_THREADS}: these ratios are "
                     "not publication timings")
    lines.append("# bank row delta_chi2 cosmolike_s camb_s")
    if old_table is not None:
        lines.insert(-1, f"# rows kept from the previous record (same setting, finer "
                         f"reference and focused points): every focused row and the broad "
                         f"rows not in {sorted(evaluated['broad'])}; their times come from "
                         f"that run")
    for rows in ("broad", "focused"):
        for index in range(len(table[rows])):
            delta, cosmolike, camb = table[rows][index]
            lines.append(f"{rows} {index} {delta:.17g} {cosmolike:.6g} {camb:.6g}")
    output = output_root / probe / "table1_postprocessing.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    for line in lines:
        if line.startswith("#"):
            print(line, flush=True)
    print(f"wrote {output}", flush=True)


def main(accuracy, score):
    """Parse the project command and call its bound scorer.

    Arguments:
      accuracy = project accuracy module, including the probe roster.
      score = project scorer with its own input and provenance checks.
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path,
                        help="Read and write in this run folder. By default write "
                             "to chains/score_w0wa_table1_post.")
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Evaluation files under the run or chains/w0wa_accuracy")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build the setting and look up the references only")
    parser.add_argument("--reuse-rows-from", type=Path, default=None,
                        help="previous broad bank (prior_25.txt): keep the rows of the "
                             "existing record whose point is unchanged")
    parser.add_argument("--mpi", action="store_true",
                        help="Share postprocessing points across MPI ranks")
    arguments = parser.parse_args()
    comm = None
    # Without --mpi, a run under mpirun stops: the launchers of Open MPI,
    # MPICH, PMIx and MVAPICH set one of the variables below, and any() is
    # True when one of them counts more than one process.
    if arguments.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif any(1 < int(os.environ.get(key, "1")) for key in (
            "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE")):
        parser.error("Use --mpi when launching the Table 1 check on multiple ranks")
    records = arguments.output
    output = arguments.output
    if output is None:
        records = accuracy.accuracy_driver.records_for(
            arguments.probe, "cosmolike_postprocessing.json",
        )
        output = accuracy.PROJECT / "chains" / "score_w0wa_table1_post"
        if os.environ.get("COCOA_TEST_RUN"):
            output = accuracy.OUTPUT
    score(
        probe=arguments.probe,
        output_root=output,
        records_root=records,
        work_root=arguments.work,
        dry_run=arguments.dry_run,
        old_table=arguments.reuse_rows_from,
        mpi_comm=comm,
    )
