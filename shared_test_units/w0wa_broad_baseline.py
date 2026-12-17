"""Shared broad-bank scoring against the stored w0wa reference."""

import json
import numpy as np


def evaluate_broad(accuracy, probe, setting, rows, work, mpi_comm=None):
    """Evaluate and join the broad bank with the shared MPI row helper.

    Arguments:
      accuracy = project w0wa accuracy driver module.
      probe    = 'shear' or '3x2pt'.
      setting  = resolved Lambda-CDM baseline controls.
      rows     = broad points in saved bank order.
      work     = folder for the evaluation file and temporary rank parts.
      mpi_comm = MPI communicator, or None for one process.

    Returns:
      An evaluate() result with one vector and cost pair per broad row.

    Raises:
      ValueError when the shared row helper rejects a part.
    """
    jobs = [
        {
            'probe': probe,
            'setting': setting,
            'rows': rows,
            'target': work / 'base_broad.npz',
        },
    ]
    measured = accuracy.evaluate_all_rows(jobs=jobs, mpi_comm=mpi_comm)
    return measured[0]


def score(
    accuracy,
    producer,
    probe,  # "shear" or "3x2pt"
    output_root,  # folder of <probe>/results.json
    work_root,  # folder of the evaluation file (and of the record without install)
    install,  # True writes the record beside results.json
    dry_run=False,  # True stops after the checks and the reference lookup
    mpi_comm=None,  # MPI communicator, or None for one process
):
    """Score the LCDM MCMC setting at the saved broad w0wa rows of one probe.

    Reads <output_root>/<probe>/results.json, checks its preflight and
    determinism records, evaluates the LCDM setting at the same broad rows
    and writes base_broad_results.json (into <work_root>/<probe>/, or
    beside results.json with install=True). dry_run=True stops after the
    checks and the reference lookup and writes nothing.

    Arguments:
      accuracy   = project w0wa accuracy driver module.
      producer   = path of the project scorer for reference provenance.
      probe       = "shear" or "3x2pt".
      output_root = Path of the folder of <probe>/results.json.
      work_root   = Path of the folder of the evaluation file, and of the
                    record without install.
      install     = True writes the record beside results.json.
      dry_run     = True stops after the checks and the reference lookup.
      mpi_comm    = MPI communicator, or None for one process.

    Returns:
      nothing.

    Raises:
      ValueError when results.json, the preflight receipt or the stored
      broad reference does not match the current computation.

    Side effects:
      writes base_broad.npz and the record (rank 0 only); prints a summary.
    """
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    info, like = accuracy.configuration(probe)
    ladder, finer = accuracy.candidates(info, like, probe)
    accuracy.verify_lcdm_start(probe)
    points = accuracy.bank(probe, info)
    folder = output_root / probe
    result_path = folder / "results.json"
    selected = json.loads(result_path.read_text())
    accuracy.validate_production(probe, info, like, selected)
    if selected["points"]["broad"] != points["broad"]:
        raise ValueError("The committed broad rows differ from the current bank")
    # The thread counts are left out of the identity: a data vector does
    # not depend on them (the preflight checks this bitwise), so a resume
    # with other threads may score the same record. Only the timings
    # depend on them.
    source = accuracy.provenance(probe, info, ladder, finer)
    recorded = accuracy.computation_identity(selected["provenance"])
    current = accuracy.computation_identity(source)
    if recorded != current:
        raise ValueError("The scored model or candidate settings changed")
    # the determinism record of the probe, as the scoring run (--run) checks it
    problem = accuracy.receipt_problem(
        folder / "preflight" / "runtime_preflight.json", source, ladder, finer)
    if problem is not None:
        raise ValueError(problem)

    # The broad reference (the finer setting at the broad rows) comes from
    # the project's reference store, where test_w0wa_accuracy.py --run put
    # it. Its key holds the setting, the rows and the computation identity,
    # so a stored entry always belongs to the current computation.
    from shared_test_units import reference_store
    store = reference_store.open_store(tests_dir=accuracy.TESTS, producer=producer)
    stored = accuracy.stored_references(probe, like, ladder, finer, points, store)
    stored = stored["broad_finer"]
    if stored["entry"] is None:
        raise ValueError(
            "The reference store holds no broad reference for the current "
            f"computation ({stored['key']['reason']}); run "
            "test_w0wa_accuracy.py --run first"
        )
    if root:
        print(f"{probe}: results.json, preflight receipt and broad reference "
              f"({stored['entry']['file']}) match the current computation", flush=True)
    if dry_run:
        return

    # The evaluation file is not a record: it goes to the work folder.
    work = work_root.resolve() / probe
    work.mkdir(parents=True, exist_ok=True)
    baseline = evaluate_broad(
        accuracy=accuracy,
        probe=probe,
        setting=dict(ladder)["base"],
        rows=points["broad"],
        work=work,
        mpi_comm=mpi_comm,
    )
    # every rank took part in the evaluation; only rank 0 scores and
    # writes the record
    if not root:
        return
    # reference_result checks the stored precision, mask and row count
    # against the baseline before it lends them to the stored vectors. Its
    # positional arguments: the stored broad entry; measured = None (the
    # reference is read from the store, not computed here); the anchor
    # (baseline), whose precision and mask it takes; the store; root =
    # True (only rank 0 reaches this line).
    reference = accuracy.reference_result(stored, None, baseline, store, True)
    distance = accuracy.distances(baseline, reference)
    selected_distance = np.asarray(selected["broad"]["selected"]["delta_chi2"])
    if selected_distance.shape != distance.shape:
        raise ValueError("The selected broad record needs the same 25 rows")
    record = {
        "probe": probe,
        "reference": "finer",
        "bank": "25 broad w0wa points from the matched MCMC prior",
        "baseline": "Lambda-CDM MCMC numerical controls on w0wa coordinates",
        "point_bank_sha256": accuracy.canonical(points["broad"]),
        "baseline_controls": dict(ladder)["base"],
        "reference_controls": finer,
        "threshold": accuracy.LIMIT,
        "failures": int(np.count_nonzero(distance >= accuracy.LIMIT)),
        "maximum_delta_chi2": float(distance.max()),
        "draws_improved_by_selected": int(np.count_nonzero(selected_distance < distance)),
        "median_delta_chi2_reduction": float(np.median(distance - selected_distance)),
        "largest_delta_chi2_reduction": float(np.max(distance - selected_distance)),
        "largest_delta_chi2_increase": float(np.max(selected_distance - distance)),
        "delta_chi2": distance.tolist(),
    }
    # the record goes beside the evaluation file, in the work folder
    # (chains/, outside git); install writes it beside results.json
    output = work / "base_broad_results.json"
    if install:
        output = folder / "base_broad_results.json"
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {output}", flush=True)
    print(probe, "broad baseline:", record["failures"], "of", len(points["broad"]), "above",
          accuracy.LIMIT, "; maximum", record["maximum_delta_chi2"])


def main(accuracy, score):
    """Parse the project command and call its bound scorer.

    Arguments:
      accuracy = project accuracy module, including the probe roster.
      score = project scorer with its own input and provenance checks.
    """
    import argparse
    import os
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path,
                        help="Folder of <probe>/results.json, default the local "
                             "measurement or the published record")
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Evaluation files under the run or chains/w0wa_accuracy")
    parser.add_argument("--install", action="store_true",
                        help="Write base_broad_results.json beside results.json "
                             "in --output instead of the work folder")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run the checks and look up the reference; evaluate "
                             "and write nothing")
    parser.add_argument("--mpi", action="store_true",
                        help="Split broad baseline rows over MPI ranks")
    arguments = parser.parse_args()
    mpi_comm = None
    if arguments.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of these;
    # without --mpi every process would repeat the whole run
    launched = 1
    for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
        launched = max(launched, int(os.environ.get(key, '1')))
    if mpi_comm is None and 1 < launched:
        parser.error('Use --mpi when the script runs under mpirun')
    output = arguments.output
    if output is None:
        if arguments.install and not os.environ.get("COCOA_TEST_RUN"):
            output = accuracy.PUBLISHED
        else:
            output = accuracy.accuracy_driver.records_for(arguments.probe, "results.json")
    score(
        probe=arguments.probe,
        output_root=output,
        work_root=arguments.work,
        install=arguments.install,
        dry_run=arguments.dry_run,
        mpi_comm=mpi_comm,
    )
