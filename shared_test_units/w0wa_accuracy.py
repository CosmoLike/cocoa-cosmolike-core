"""Evaluate a survey at fixed points while varying numerical accuracy.

How to read this module
-----------------------
Start with W0waAccuracyCore.configuration and candidates to see which
numerical controls are compared at fixed w0wa points. Then follow bank,
evaluate_all_rows and provenance to see point ownership, scoring and
recorded inputs. Read worker only when tracing process or MPI placement.
A digest is a SHA-256 fingerprint of exact bytes or sorted settings;
readback means asking the compiled CosmoLike code which controls it actually
applied, rather than trusting only the requested dictionary.
Provenance is the saved list of source files, input settings and their digests;
it ties a prediction or timing record to the calculation that produced it.

In a w0wa model the dark energy equation of state varies with the scale
factor a as w(a) = w0 + (1 - a) wa. Each project supplies a likelihood,
its Fisher forecast and two lists of points. The focused points test the
accuracy needed by the sampler. Points across the broad prior test the
stricter settings used to recompute predictions after sampling.

Start with a project's test_w0wa_accuracy.py. Its driver uses this class
to build the requests, run CAMB and CosmoLike, check the saved predictions
and time candidates. The selection rules live in w0wa_scoring.py.
"""

from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys


from .common import CAMB_ANGULAR_POST, CAMB_ANGULAR_FINE, CAMB_ANGULAR_ULTRA
from .common import nonlinear_tolerances
from .worker_process import omp_max_threads, required_omp_threads


class W0waAccuracyCore:
    """Keep the configuration and worker operations of one survey together.

    The project supplies paths and controls as class attributes. An MPI
    rank owns its instance and evaluates its own rows. Only the rank that
    collects the results needs to write a combined reference.
    """

    PRE_CAMB_KMAX = None
    CLUSTER_FREE_BUILD = False  # count every native dependency unless declared otherwise
    CMB_FREE_BUILD = False

    def __init__(self):
        """Track whether this process has reported its OpenMP placement."""
        # One report per process, across every evaluation job.
        self._reported_places = set()

    def digest(self, path):
        """Return the SHA-256 digest of the bytes of one file.

        Provenance and certification checks compare these digests, so one
        changed byte in a source or reference file is detected.

        Arguments:
          path = file to read (str or Path).

        Returns:
          the digest as a 64-character hexadecimal string.
        """
        return sha256(Path(path).read_bytes()).hexdigest()

    def canonical(self, value):
        """Return the SHA-256 digest of a value written as JSON with sorted keys.

        sort_keys=True writes dictionary keys in sorted order, so two dicts with
        the same entries give the same text and the same digest, whatever their
        insertion order. default=str writes values that JSON cannot store (for
        example a Path) as their string form. The records use the digest to
        identify a setting, a list of rows or a mask.

        Arguments:
          value = dict, list or scalar to identify.

        Returns:
          the digest as a 64-character hexadecimal string.
        """
        return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

    def dependencies(self):
        """Import the test helpers, numpy and the Cobaya pieces of this script.

        The project's interface folder (or COCOA_TEST_INTERFACE_DIR when set)
        and tests/ must be on sys.path before cocoa_test_utils and the test
        modules can be imported, so the imports run here and not at the top.

        Returns:
          (u, np, update_info, yaml_load_file, Parameterization, Prior), in
          this order:
            u = the project's cocoa_test_utils module;
            np = numpy;
            update_info = Cobaya function that fills the defaults of an input;
            yaml_load_file = Cobaya yaml reader;
            Parameterization, Prior = Cobaya classes that rebuild the MCMC prior.

        Side effects: puts the interface folder and tests/ at the front of
        sys.path (once per call).
        """
        interface = Path(os.environ.get('COCOA_TEST_INTERFACE_DIR', self.PROJECT / 'interface'))
        sys.path.insert(0, str(interface))
        sys.path.insert(0, str(self.TESTS))
        import cocoa_test_utils as u
        import numpy as np
        from cobaya.input import update_info
        from cobaya.yaml import yaml_load_file
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior
        return u, np, update_info, yaml_load_file, Parameterization, Prior

    def configuration(
        self,
        probe,  # shear or 3x2pt
        path=None,  # optional replacement YAML
    ):
        """Read the w0wa example of one probe and check its physics choices.

        Reads the baseline copy test_yaml('mcmc/EXAMPLE_MCMC<n>.yaml') (n
        from PROBES), or path when given, removes the sampler and
        output blocks, turns on Cobaya's timers (the workers read per-component
        times from them) and fills the defaults with update_info. The physics
        must be the one the selection is made for: one survey likelihood, CAMB
        with HMCode2020 (mead2020) and N_eff = 3.046, no emulator, and the
        project's intrinsic-alignment model.

        Arguments:
          probe = 'shear' or '3x2pt'.
          path  = another yaml of the same probe (the --yaml target of --apply-selection), or None
                  for the baseline copy.

        Returns:
          (info, name): the full Cobaya input dict and the likelihood name.

        Raises:
          ValueError when the example has more than one likelihood, no CAMB, or
          a different nonlinear model, N_eff, emulator or IA choice; KeyError
          when a checked CAMB key is missing.
        """
        (
            u,
            np,
            update_info,
            load,
            parameterization,
            prior,
        ) = self.dependencies()
        source = self.test_yaml(f'mcmc/EXAMPLE_MCMC{self.PROBES[probe]}.yaml')
        if path is not None:
            source = Path(path).resolve()
        info = load(str(source))
        info.pop('sampler', None)
        info.pop('output', None)
        info['timing'] = True
        info = update_info(info)
        if 1 != len(info['likelihood']) or 'camb' not in info['theory']:
            raise ValueError('Require one survey likelihood and CAMB')
        # The single key is the name of the survey likelihood.
        (name,) = info['likelihood']
        extra = info['theory']['camb']['extra_args']
        nonlinear_tolerances(options=extra)
        angular = extra['lAccuracyBoost']
        if not isfinite(angular) or angular <= 0:
            raise ValueError(f'{source}: CAMB lAccuracyBoost must be finite and positive')
        for key, expected in {'halofit_version': 'mead2020', 'nnu': 3.046,
                              'standard_neutrino_neff': 3.046}.items():
            if expected != extra[key]:
                raise ValueError(f'{source}: {key} must equal {expected}')
        like = info['likelihood'][name]
        if (0 != like['use_emulator'] or 2 != like['non_linear_emul'] or
            self.IA_MODEL != like['IA_model']):
            raise ValueError(f'Require CAMB with HMCode2020 and {self.IA_NAME}')
        return info, name

    def lcdm_start_controls(
        self,
        probe,  # shear or 3x2pt
        path=None,  # input file or default survey example
    ):
        """Read the CosmoLike controls the LCDM example runs with.

        The LCDM example (EXAMPLE_MCMC1 shear, EXAMPLE_MCMC2 3x2pt, or
        --lcdm-example) is resolved with Cobaya's update_info, so a control it
        leaves to the likelihood class yaml gets the class default.

        Arguments:
          probe = 'shear' or '3x2pt'.
          path  = the --lcdm-example yaml, or None (lcdm_example()).

        Returns:
          {key: value} for LCDM_START_KEYS.

        Raises:
          KeyError naming a key the resolved likelihood block lacks.
        """
        (
            u,
            np,
            update_info,
            load,
            parameterization,
            prior,
        ) = self.dependencies()

        # Resolve defaults through Cobaya before copying the numerical controls. The
        # sampler and output path do not enter the likelihood.
        source = self.lcdm_example(probe, path)
        current = load(str(source))
        current.pop('sampler', None)
        current.pop('output', None)
        current = update_info(current)
        if 1 != len(current['likelihood']):
            raise ValueError(
                f"{source} has {len(current['likelihood'])} likelihoods. "
                "Choose an LCDM example with exactly one survey likelihood."
            )
        (like,) = current['likelihood'].values()
        controls = {}
        for key in self.LCDM_START_KEYS:
            if key not in like:
                raise KeyError(f'{source}: the resolved likelihood block lacks {key}')
            controls[key] = like[key]
        return controls

    def candidates(
        self,
        info,  # resolved Cobaya input
        like,  # survey likelihood name
        probe,  # shear or 3x2pt
        lcdm_path=None,  # optional baseline example
    ):
        """Build the candidate ladder and the finer reference setting.

        The ladder raises the controls cumulatively: base (the LCDM example's
        controls), zero_early_exit and cap400 (3x2pt only), camb2 and mcmc_high.
        "high" is the stability reference; "finer" raises kmax, the per-probe
        integration accuracy and CAMB once more, and every candidate is
        scored against it.

        Arguments:
          info      = Cobaya input from configuration().
          like      = likelihood name from configuration().
          probe     = 'shear' or '3x2pt'.
          lcdm_path = the --lcdm-example yaml, or None (lcdm_example()).

        Returns:
          (ladder, finer): ladder = list of (name, setting) pairs in the order
          above, setting = {'likelihood': dict, 'camb': dict}; finer = the
          reference setting.
        """
        base = {'likelihood': deepcopy(info['likelihood'][like]),
                'camb': deepcopy(info['theory']['camb']['extra_args'])}
        base['likelihood'].update(self.lcdm_start_controls(probe, lcdm_path))
        base['likelihood']['lmax'] = self.LMAX_BY_PROBE[probe]
        base['camb'].update(self.LCDM_CAMB)

        # deepcopy snapshots both nested dictionaries. Later changes to base must
        # leave every earlier rung intact.
        ladder = [('base', deepcopy(base))]
        if '3x2pt' == probe:
            base['likelihood']['nonlimber_tolerance_gg'] = 0.0
            base['likelihood']['nonlimber_tolerance_gs'] = 0.0
            ladder.append(('zero_early_exit', deepcopy(base)))
            base['likelihood']['lmax_nonlimber'] = 400
            ladder.append(('cap400', deepcopy(base)))

        if self.PRE_CAMB_KMAX is not None:
            base['likelihood']['kmax_boltzmann'] = self.PRE_CAMB_KMAX
            ladder.append((f'kmax{self.PRE_CAMB_KMAX:g}', deepcopy(base)))
        # Increase CAMB accuracy on the same branch before refining the likelihood
        # grids.
        base['camb'].update(AccuracyBoost=2, lAccuracyBoost=CAMB_ANGULAR_POST,
                           k_per_logint=50, kmax=50)
        ladder.append(('camb2', deepcopy(base)))
        base['likelihood'].update(accuracyboost=3, internal_accuracyboost=2,
                                  integration_accuracy=10, lmax=200000,
                                  kmax_boltzmann=40)
        for key in ('ss', 'gs', 'gg'):
            base['likelihood']['integration_accuracy_' + key] = 1.0
        ladder.append(('mcmc_high', deepcopy(base)))
        base['camb']['lAccuracyBoost'] = CAMB_ANGULAR_FINE
        ladder.append(('high', deepcopy(base)))

        # Keep the stricter reference outside the candidate list. It checks the last
        # candidate without competing for selection.
        finer = deepcopy(base)
        finer['likelihood']['kmax_boltzmann'] = 60.0
        for key in ('ss', 'gs', 'gg'):
            finer['likelihood']['integration_accuracy_' + key] = 2.0
        finer['camb'].update(AccuracyBoost=3, lAccuracyBoost=CAMB_ANGULAR_ULTRA,
                            k_per_logint=70, kmax=70)
        return ladder, finer

    def test_yaml(self, relative):
        """Return the yaml the tests read for one example.

        The baseline copy tests/baseline_yamls/<relative>, or the working copy
        of a test run when COCOA_TEST_YAMLS names one (run_end_to_end.sh sets
        it; shared_test_units.baseline_yamls.yaml_path). Never the user's
        example <relative> itself.

        Arguments:
          relative = the example's path relative to the project, for example
                     'mcmc/EXAMPLE_MCMC3.yaml'.

        Returns:
          the Path of the yaml.
        """
        # dependencies() puts cosmolike_core (shared_test_units) on the path
        self.dependencies()
        from shared_test_units.baseline_yamls import yaml_path
        return Path(yaml_path(tests_dir=self.TESTS, relative=relative))

    def test_input(self, relative):
        """Return the run's copy of a published file, else the committed one.

        RUN/tests/<relative> in a run of run_end_to_end.sh (COCOA_TEST_RUN)
        when that file exists, tests/<relative> otherwise
        (shared_test_units.baseline_yamls.test_input).

        Arguments:
          relative = the path relative to tests/.

        Returns:
          the Path of the file.
        """
        # dependencies() puts cosmolike_core (shared_test_units) on the path
        self.dependencies()
        from shared_test_units.baseline_yamls import test_input as run_first
        return Path(run_first(tests_dir=self.TESTS, relative=relative))

    def camb_theory_options(self, info):
        """Return the CAMB theory options of a configuration, extra_args left out.

        The candidate settings of the record hold the CAMB extra_args; the
        other options of the CAMB block (path, stop_at_error, the Cobaya
        defaults update_info filled in) complete the list of CAMB settings.

        Arguments:
          info = Cobaya input from configuration().

        Returns:
          {option: value} of theory.camb without extra_args; a value JSON
          cannot store is written as its text (default=str), so the record
          write after a long --run never fails on it.
        """
        options = {}
        for key, value in info['theory']['camb'].items():
            if 'extra_args' != key:
                text = json.dumps(value, default=str)
                options[key] = json.loads(text)
        return options

    def lcdm_example(
        self,
        probe,  # shear or 3x2pt
        path=None,  # input file or default survey example
    ):
        """Return the path of the LCDM example of one probe.

        Arguments:
          probe = 'shear' or '3x2pt'.
          path  = the --lcdm-example yaml; None selects the baseline copy
                  test_yaml('mcmc/EXAMPLE_MCMC<n>.yaml') with n from LCDM_PROBES.

        Returns:
          Path of the yaml.
        """
        if path is not None:
            return Path(path).resolve()
        return self.test_yaml(f'mcmc/EXAMPLE_MCMC{self.LCDM_PROBES[probe]}.yaml')

    def lcdm_twin_values(
        self,
        probe,  # shear or 3x2pt
        info,  # resolved Cobaya input
        path=None,  # input file or default survey example
    ):
        """Return the fixed values that turn a w0wa point into its LCDM twin.

        The LCDM timing rows are the focused w0wa rows with every coordinate
        that the w0wa example samples and the LCDM example fixes set to the
        LCDM value (for the lsst_y1 examples w = -1 and w0pwa = -1, that is
        w0 = -1 and wa = 0). The names come from the two yamls, so another
        dark-energy model needs only its own LCDM example (--lcdm-example).

        Arguments:
          probe = 'shear' or '3x2pt'.
          info  = Cobaya input of the w0wa example (configuration()).
          path  = the --lcdm-example yaml, or None (lcdm_example()).

        Returns:
          {name: value} of the coordinates to fix.

        Raises:
          ValueError when the LCDM example fixes none of the w0wa sampled names.
        """
        (
            u,
            np,
            update_info,
            load,
            parameterization,
            prior,
        ) = self.dependencies()
        source = self.lcdm_example(probe, path)
        current = load(str(source))
        current.pop('sampler', None)
        current.pop('output', None)
        current = update_info(current)
        # Cobaya's sampled names of the w0wa example and fixed values of the
        # LCDM example (constant_params: {name: value})
        sampled = parameterization(info['params']).sampled_params()
        fixed = parameterization(current['params']).constant_params()
        twin = {}
        for name in sampled:
            if name in fixed:
                twin[name] = float(fixed[name])
        if not twin:
            raise ValueError(f'{source} fixes none of the sampled w0wa parameters '
                             f'{list(sampled)}; pass the LCDM example with --lcdm-example')
        return twin

    def verify_lcdm_start(
        self,
        probe,  # shear or 3x2pt
        path=None,  # input file or default survey example
    ):
        """Check that the LCDM example still holds the first candidate's controls.

        The ladder starts at the LCDM example's CosmoLike controls
        (lcdm_start_controls, read from the example) and at LCDM_CAMB, written
        in this file. When the LCDM example (EXAMPLE_MCMC1 shear, EXAMPLE_MCMC2
        3x2pt) changes its CAMB settings, the ladder no longer starts where the
        LCDM examples run, so the script stops.

        Arguments:
          probe = 'shear' or '3x2pt'.
          path  = the --lcdm-example yaml, or None (lcdm_example()).

        Returns:
          {'source': yaml path, 'native': CosmoLike controls with lmax,
          'CAMB': LCDM_CAMB}, printed by --dry-run.

        Raises:
          ValueError naming the first control that differs.
        """
        (
            u,
            np,
            update_info,
            load,
            parameterization,
            prior,
        ) = self.dependencies()
        source = self.lcdm_example(probe, path)
        current = load(str(source))
        current.pop('sampler', None)
        current.pop('output', None)
        current = update_info(current)
        if 1 != len(current['likelihood']):
            raise ValueError(
                f"{source} has {len(current['likelihood'])} likelihoods. "
                "Choose an LCDM example with exactly one survey likelihood."
            )
        (like,) = current['likelihood'].values()

        # Compare both parts of the model. The likelihood can match even when the
        # transfer-function settings differ.
        expected = self.lcdm_start_controls(probe, path)
        expected['lmax'] = self.LMAX_BY_PROBE[probe]
        for key, value in expected.items():
            if like[key] != value:
                raise ValueError(f'{source}: LCDM {key} differs from its frozen starting control')
        extra = current['theory']['camb']['extra_args']
        for key, value in self.LCDM_CAMB.items():
            if extra[key] != value:
                raise ValueError(f'{source}: LCDM CAMB {key} differs from its frozen control')
        return {'source': str(source), 'native': expected, 'CAMB': self.LCDM_CAMB}

    def bank(
        self,
        probe,  # shear or 3x2pt
        info,  # resolved Cobaya input
    ):
        """Load the focused and broad points and prove they are the certified ones.

        The points are read from the Fisher reference folder, never drawn here.
        Before they are used, every input they depend on is checked: the
        certification of the Fisher reference, the hashes of the MCMC prior and
        physics, of the benchmark, Fisher matrix, covariance and convergence
        record, the Fisher center, the prior of every row, and the 95% radius
        of every focused row.

        Both banks are then drawn again from their fixed seeds and must come
        out identical, rejection counts included, so the stored files cannot
        differ from the documented procedure.

        Arguments:
          probe = 'shear' or '3x2pt'.
          info  = Cobaya input from configuration(); its params and prior blocks rebuild the MCMC
                  prior.

        Returns:
          {'focused': 25 dicts {name: value}, 'broad': 25 dicts,
           'metadata': the reference.json contents}.

        Raises:
          ValueError naming the failed check; AssertionError when a redrawn
          bank differs from the stored rows.
        """
        (
            u,
            np,
            update_info,
            load,
            Parameterization,
            Prior,
        ) = self.dependencies()
        root = self.REFERENCE / probe
        metadata = json.loads((root / 'reference.json').read_text())
        from mcmc_w0wa_fisher import USABLE_QUALITIES, check_certification
        check_certification(reference=root, metadata=metadata)
        if metadata['quality'] not in USABLE_QUALITIES:
            raise ValueError(f'{root}: Fisher reference quality must be one of {USABLE_QUALITIES}')
        from mcmc_w0wa_fisher import mcmc_support_hash
        if mcmc_support_hash(probe) != metadata['mcmc_support_sha256']:
            raise ValueError('Matched MCMC priors or physics changed; rebuild Fisher reference')
        if self.digest(root / 'benchmark.yaml') != metadata['benchmark_sha256']:
            raise ValueError('Matched Fisher benchmark hash changed')
        prior = Prior(parameterization=Parameterization(info_params=info['params']),
                      info_prior=info.get('prior'))
        names = metadata['names']
        prior_names = list(prior.params)
        if set(names) != set(prior_names) or len(names) != len(prior_names):
            raise ValueError('Fisher names must contain every sampled MCMC name exactly once')
        prior_order = []
        for name in prior_names:
            prior_order.append(names.index(name))
        if not metadata['sampling_valid']:
            raise ValueError('Fisher sampling has not been certified')
        for filename, key in [('fisher.txt', 'fisher_sha256'),
                              ('bounded_covariance.txt', 'covariance_sha256')]:
            if self.digest(root / filename) != metadata[key]:
                raise ValueError(f'Matched reference bytes changed: {filename}')
        gate = root / 'fisher' / 'fom_accuracy.tsv'
        if self.digest(gate) != metadata['convergence_sha256']:
            raise ValueError('Fisher convergence record differs from its certification')
        bank_metadata = metadata['bank_metadata']
        if (25 != len(bank_metadata['proposal_indices']) or
            len(set(bank_metadata['proposal_indices'])) != 25):
            raise ValueError('Require 25 distinct accepted proposal indices')
        # the Fisher center must be the fiducial of the matched benchmark, its
        # evaluate override, at every Fisher name
        benchmark = load(str(root / 'benchmark.yaml'))
        override = benchmark['sampler']['evaluate']['override']
        for index, key in enumerate(names):
            value = override.get(key)
            if value != metadata['center'][index]:
                raise ValueError(f'Fisher center {key} must equal the benchmark value '
                                 f'{value}')
        result = {}
        for label, filename, count in [('focused', 'focused_25_joint.txt', 25),
                                        ('broad', 'prior_25.txt', 25)]:
            path = root / filename
            table = np.loadtxt(path, ndmin=2, dtype=np.float64)
            header = path.read_text().splitlines()[0].lstrip('# ').split()
            if header != names or (count, len(names)) != table.shape:
                raise ValueError(f'{path}: require complete ordered names and {count} rows')
            if not np.isfinite(table).all() or count != len(np.unique(table, axis=0)):
                raise ValueError(f'{path}: rows must be finite and unique')
            for index, row in enumerate(table):
                if not np.isfinite(prior.logps(x=row[prior_order])).all():
                    raise ValueError(f'{path}: row {index} violates the actual MCMC prior')
            if 'focused' == label:
                # Joint 95% test: with C = L L^T (Cholesky), z = L^-1 (x - center)
                # has unit covariance, so z^T z is the squared Fisher distance of
                # the row; it must not exceed the chi2 quantile of the 95% region.
                covariance = np.loadtxt(root / 'bounded_covariance.txt', ndmin=2)
                root_matrix = np.linalg.cholesky(covariance)
                offsets = table - np.asarray(metadata['center'])
                normalized = np.linalg.solve(root_matrix, offsets.T).T
                radii = np.sum(normalized * normalized, axis=1)
                from shared_test_units.common import FOCUSED_RADIUS_TOLERANCE
                outer = bank_metadata['joint_95_limit'] * (1 + FOCUSED_RADIUS_TOLERANCE)
                if np.any(radii > outer):
                    raise ValueError('Focused bank contains a row outside joint Fisher 95%')
                # 13 rows inside the joint 68% region, 12 between 68% and 95%
                inner_rows = int(np.sum(
                    radii <= bank_metadata['inner_limit'] * (1 + FOCUSED_RADIUS_TOLERANCE)))
                counts = (bank_metadata['inner_count'], bank_metadata['shell_count'])
                if (13, 12) != counts or 13 != inner_rows:
                    raise ValueError('Focused sample needs 13 inner and 12 shell rows')
                np.testing.assert_array_equal(table, bank_metadata['focused_rows'])
            result[label] = []
            for row in table:
                # dict(zip(...)) pairs the i-th name with the i-th value:
                # {name: value} for one point, the form Cobaya evaluates
                result[label].append(dict(zip(names, row.tolist())))
        # The two fixed seeds distinguish shear from the joint survey.
        # The offset starts the broad draws on a separate reproducible stream.
        seed = 314159 if 'shear' == probe else 271828
        if seed != bank_metadata['seed'] or seed + 10000 != bank_metadata['broad_seed']:
            raise ValueError('Point-bank seeds differ from the fixed probe seeds')
        # Broad bank replay: draw 25 prior points with the N-models generator and
        # compare them, in the Fisher name order, with the stored rows.
        from shared_test_units.common import draw_nmodels_prior_rows
        expected_broad = []
        for point in result['broad']:
            # the values of one point, listed in the Fisher name order
            expected_broad.append([point[name] for name in names])
        if self.BROAD_SEED_REPLACEMENTS and 'broad_seeds' in bank_metadata:
            # A bank with the sigma8 window (mcmc_w0wa_fisher.bank): row i keeps
            # seed broad_seed + i, or its replacement took the next seed from
            # broad_seed + 25 on. Each row is drawn again from its own seed (no
            # CAMB runs); the replacement and skipped seeds must form one
            # contiguous run in row order, and every recorded sigma8 must lie
            # inside the window.
            seeds = bank_metadata['broad_seeds']
            # row index -> its replacement record
            replaced = {entry['row']: entry for entry in bank_metadata['broad_replacement']}
            # the skipped seeds; the replacement seeds join them in the loop
            run = [entry['seed'] for entry in bank_metadata['broad_rejected_seeds']]
            low, high = bank_metadata['sigma8_window']
            for index in range(25):
                if index in replaced:
                    run.append(seeds[index])
                    if replaced[index]['new_seed'] != seeds[index]:
                        raise ValueError(f'Broad row {index}: replacement seed record differs')
                elif seeds[index] != seed + 10000 + index:
                    raise ValueError(f'Broad row {index} must keep seed {seed + 10000 + index}')
                sigma8 = bank_metadata['broad_sigma8'][index]
                if np.isfinite(sigma8) and not low <= sigma8 <= high:
                    raise ValueError(f'Broad row {index}: sigma8 {sigma8} outside the window')
                drawn_names, drawn = draw_nmodels_prior_rows(
                    info=info, n_models=1, seed=seeds[index])
                # the drawn row, reordered to the Fisher name order
                row = [drawn[0, list(drawn_names).index(name)] for name in names]
                np.testing.assert_array_equal(row, expected_broad[index])
            new_seeds = [seeds[index] for index in sorted(replaced)]
            if (sorted(run) != list(range(seed + 10025, seed + 10025 + len(run)))
                    or new_seeds != sorted(new_seeds)):
                raise ValueError('Broad replacement seeds do not form one contiguous run')
        else:
            drawn_names, drawn = draw_nmodels_prior_rows(
                info=info, n_models=25, seed=seed + 10000)
            draw_order = []
            for name in names:
                draw_order.append(list(drawn_names).index(name))
            np.testing.assert_array_equal(drawn[:, draw_order], expected_broad)
        # Focused bank replay: redraw the focused points with the same function
        # and seed that wrote them (shared_test_units.common.draw_focused_rows:
        # 13 inside the joint 68% Fisher region, 12 between 68% and 95%). The
        # rows, their proposal indices and the rejection counts must all match.
        from shared_test_units.common import draw_focused_rows
        covariance = np.loadtxt(root / 'bounded_covariance.txt', ndmin=2)
        root_matrix = np.linalg.cholesky(covariance)

        def check_row(row):
            """Return '' when the row (Fisher name order) is inside the MCMC prior, else 'prior'.

            Arguments:
              row = 1D array of parameter values in the Fisher name order.

            Returns:
              '' (accepted) or 'prior', the rejection reason that
              draw_focused_rows counts.
            """
            if not np.isfinite(prior.logps(x=row[prior_order])).all():
                return 'prior'
            return ''

        drawn = draw_focused_rows(
            proposal={'kind': 'gaussian', 'center': metadata['center'],
                      'root': root_matrix, 'root_of': 'covariance'},
            check_row=check_row, seed=seed)
        # rows to FOCUSED_REPLAY_RTOL (BLAS builds round center + L g by
        # ~1e-14); the proposal indices and rejection counts stay exact
        from shared_test_units.common import FOCUSED_REPLAY_RTOL
        np.testing.assert_allclose(drawn['rows'], bank_metadata['focused_rows'],
                                   rtol=FOCUSED_REPLAY_RTOL, atol=0)
        if (drawn['proposal_indices'] != bank_metadata['proposal_indices']
                or drawn['rejected'] != bank_metadata['rejected']):
            raise ValueError('Fisher proposal indices or rejection accounting differs')
        result['metadata'] = metadata
        return result

    def provenance(
        self,
        probe,  # shear or 3x2pt
        info,  # resolved Cobaya input
        ladder,  # ordered numerical candidates
        finer,  # strict reference controls
    ):
        """Fingerprint every file and setting that can change the numbers.

        The record lists the SHA-256 digest of every source file of the
        project, CosmoLike, Cobaya, CAMB and the survey data, build products
        and caches excluded (BUILD_SUFFIXES, .git, build/, __pycache__).

        The project yamls go to a separate 'raw_sources' entry:
        computation_identity() drops it, so editing a yaml comment does not
        void the recorded times, while 'prior_physics_sha256' still catches a
        change of priors or physics. The candidate hashes and the thread counts
        complete the record.

        Arguments:
          probe  = 'shear' or '3x2pt'.
          info   = Cobaya input (not read; kept for the call signature).
          ladder = (name, setting) pairs from candidates().
          finer  = the finer reference setting.

        Returns:
          {'raw_sources': {path: digest}, 'files': {path: digest},
           'prior_physics_sha256', 'candidates', 'finer', 'omp_threads',
           'blas_threads'}, paths relative to COCOA.

        Raises:
          ValueError when a source folder is missing or holds no files.
        """
        if self.CLUSTER_FREE_BUILD or self.CMB_FREE_BUILD:
            makefile = self.PROJECT / 'interface/MakefileCosmolike'
            recipe = makefile.read_text()
            if self.CMB_FREE_BUILD and ('_cmb.' in recipe or 'cmb_data_vector/' in recipe):
                raise ValueError(
                    f'{makefile} lists CMB code. Remove CMB_FREE_BUILD '
                    'from the w0wa driver and repeat preflight.'
                )
            if self.CLUSTER_FREE_BUILD and (
                '_cluster.' in recipe or 'cluster_data_vector/' in recipe
            ):
                raise ValueError(
                    f'{makefile} lists cluster code. Remove CLUSTER_FREE_BUILD '
                    'from the w0wa driver and repeat preflight.'
                )

        from mcmc_w0wa_fisher import mcmc_support_hash
        paths = [self.SCRIPT, self.TESTS / 'cocoa_test_utils.py',
                 self.TESTS / 'mcmc_w0wa_fisher.py']
        for root in [self.PROJECT / 'likelihood', self.PROJECT / 'interface', self.PROJECT / 'mcmc',
                     self.REFERENCE / probe,
                     self.COCOA / 'external_modules/code/cosmolike_core/shared_test_units',
                     self.COCOA / 'external_modules/code/cosmolike_core/cosmolike_notebook_utils',
                     self.COCOA / 'external_modules/code/cosmolike_core/cosmolike',
                     self.COCOA / 'external_modules/code/cosmolike_core/cfastpt',
                     self.COCOA / 'external_modules/code/cosmolike_core/theory',
                     self.COCOA / 'cobaya/cobaya',
                     self.COCOA / 'external_modules/code/CAMB',
                     self.COCOA / 'external_modules/data' / self.DATA_NAME]:
            if not root.exists():
                raise ValueError(f'Required provenance source missing: {root}')
            count = 0
            for path in sorted(root.rglob('*')):
                # Test the parts below the root, so the checkout's own folder
                # names (for example /scratch/build/cocoa) never matter.
                parts = path.relative_to(root).parts
                skip = ('.git' in parts or '__pycache__' in parts or 'build' in parts
                        or 'Releaselib' in parts or path.suffix in self.BUILD_SUFFIXES)
                for part in parts:
                    if part.endswith('.egg-info'):
                        skip = True
                if path.is_file() and not skip:
                    paths.append(path)
                    count += 1
            if 0 == count:
                raise ValueError(f'Provenance source has no files: {root}')
        files = {}
        raw_sources = {}
        for path in paths:
            relative = str(path.relative_to(self.COCOA))
            if path.suffix in ('.yaml', '.yml') and self.PROJECT in path.parents:
                raw_sources[relative] = self.digest(path)
            else:
                files[relative] = self.digest(path)
        return {'raw_sources': raw_sources, 'files': files,
                'prior_physics_sha256': mcmc_support_hash(probe),
                'candidates': self.canonical(self.runtime_ladder(ladder)),
                'finer': self.canonical(finer),
                'omp_threads': required_omp_threads(), 'blas_threads': 1}

    def computation_identity(self, record):
        """Return the part of a provenance record the computation depends on.

        Arguments:
          record = a provenance() record.

        Returns:
          a new dict with the digests of the files under COMPUTATION_ROOTS, the
          prior and physics hash and the candidate and finer settings. The test
          scripts, shared_test_units, the 3PCF sources, the point samples, the
          project yaml text and the thread counts are left out: the preflight
          and the recorded times are checked against this part only (a record
          keeps its thread counts; timing_problem compares the timing count).
        """
        native = Path('external_modules/code/cosmolike_core/cosmolike')
        cluster = ('_cluster.c', '_cluster.h', '_cluster.cpp', '_cluster.hpp')
        cmb_module = native / 'cmb_data_vector'
        cmb_suffix = ('_cmb.c', '_cmb.h', '_cmb.cpp', '_cmb.hpp')
        files = {}
        for path in sorted(record['files']):
            if not path.startswith(self.COMPUTATION_ROOTS) or path.startswith(
                self.THREE_POINT_ROOT
            ):
                continue
            # Keep the full record. Only the comparison omits the separate
            # cluster kernels when the project's interface does not use them.
            if self.CLUSTER_FREE_BUILD:
                # Old records use the flat file names. The covariance
                # folder is separate and must still be compared.
                source = Path(path)
                if native / "cluster_data_vector" in source.parents:
                    continue
                if source.parent == native and path.endswith(cluster):
                    continue
            if self.CMB_FREE_BUILD:
                source = Path(path)
                if cmb_module in source.parents:
                    continue
                if source.parent == native and path.endswith(cmb_suffix):
                    continue
            files[path] = record['files'][path]
        return {'files': files,
                'prior_physics_sha256': record['prior_physics_sha256'],
                'candidates': record['candidates'],
                'finer': record['finer']}

    def _check_worker_places(self, ci):
        """Check that the OpenMP threads of this rank have a core each (Linux only).

        OpenMP "places" are the sets of CPUs to which the runtime may bind its
        threads; with OMP_PLACES=cores each place is one core. When the MPI
        launcher binds a rank to fewer cores than OMP_NUM_THREADS, the threads
        share cores and every time measured on that rank is too long. The
        check runs on Linux only: macOS does not bind threads to cores.

        Arguments:
          ci = the compiled interface module (its __file__ is the .so).

        Returns:
          nothing. Prints the thread count, place count and binding once per
          process, on MPI rank 0 only. Returns at once on macOS, or when the
          OpenMP runtime has no omp_get_num_places (a function of OpenMP 4.5).

        Raises:
          RuntimeError when the threads are bound, OMP_PLACES=cores and there
          are fewer places than threads.
        """
        if not sys.platform.startswith('linux'):
            return
        from ctypes import CDLL

        # CDLL opens the interface library that Python already loaded (the
        # loader returns that same copy). Its omp_* symbols resolve to the
        # OpenMP runtime the library links, the one CosmoLike's loops use.
        runtime = CDLL(ci.__file__)
        expected = required_omp_threads()
        if not hasattr(runtime, 'omp_get_num_places'):
            return
        places = runtime.omp_get_num_places()
        # 0 when the threads are not bound to places (omp_proc_bind_false),
        # else the binding policy (1 true, 2 primary, 3 close, 4 spread)
        bound = runtime.omp_get_proc_bind()
        # Every worker validates its own team. Report the normal count once.
        # Open MPI sets OMPI_COMM_WORLD_RANK in each rank's environment; a
        # process started without mpirun has no such variable and counts as 0.
        if not self._reported_places and os.getenv('OMPI_COMM_WORLD_RANK', '0') == '0':
            print(f'MPI work for {Path(sys.argv[0]).name}: OpenMP threads {expected}, '
                  f'places {places}, binding {bound}', flush=True)
            self._reported_places.add((expected, places, bound))
        if bound and 0 < places < expected and 'cores' == os.getenv('OMP_PLACES'):
            raise RuntimeError(
                f'OpenMP has {places} places for {expected} threads. '
                'Check the MPI core binding and OMP_PLACES=cores before timing.')

    def grid_node_readback(
        self,
        like,  # initialized likelihood object
        ci,  # compiled survey interface
        np,  # NumPy module
    ):
        """Return optional grid counts after checking their controls.

        Arguments:
          like = initialized project likelihood.
          ci   = the compiled project interface.
          np   = the NumPy module used by the active worker.

        Returns:
          None for a project without this grid readback.
        """
        return None

    def validate_grid_readback(self, readback):
        """Check optional grid counts in a preflight archive.

        Arguments:
          readback = decoded archive readback dictionary.

        Returns:
          nothing for a project without this grid readback.
        """
        return None

    def worker(
        self,
        request,  # one setting, its ordered points and optional CosmoLike thread count
        output,  # path of the result archive
    ):
        """Evaluate one setting at a list of points in this process and save it.

        Each call builds a fresh Cobaya model for the setting on this MPI rank.
        The warm-up point runs first and is neither timed nor saved: the first
        evaluation of a model pays one-time set-up costs. The rows then run in
        order; each gets its data vector and its CosmoLike and CAMB times.

        Ordinary evaluation (no 'threads' key): model.logposterior(point,
        cached=False) ignores every stored result, so CAMB and CosmoLike run
        in full at every row.

        Preflight (a 'threads' key): Cobaya may reuse CAMB at a repeated
        cosmology, but the likelihood cache is emptied, so CosmoLike runs at
        every row with 'threads' OpenMP threads. The rows A, A, B, A test that
        a repeat and a revisit give the vector of A bit for bit; a single row A
        with one thread tests the thread count.

        Trials (a 'trials' key): other integration multipliers, evaluated at
        each row on the CAMB output of that row
        (shared_test_units.w0wa_scoring.integration_sweep); one archive per trial.

        Arguments:
          request = {'probe', 'setting', 'rows', 'warmup'} read from the JSON
                    request file. Optional keys: 'threads', the CosmoLike team
                    of a preflight check (CAMB keeps the full team), and
                    'trials', a list of (archive path, {multiplier key: value}).
          output  = .npz file to write.

        Returns:
          nothing. Writes output with vectors (rows x N), precision (N x N),
          costs (rows x 2: CosmoLike and CAMB seconds), mask (N) and readback
          (JSON text: the controls read back from the running likelihood and
          from CAMB). N is the length of the full data vector; the precision
          (masked inverse covariance) is zero in the rows and columns of the
          masked entries.

        Raises:
          ValueError when a check fails (nonfinite prediction, readback or shape
          differs, wrong nonlinear model or N_eff, malformed preflight request);
          AssertionError when the mask changes between rows or a preflight
          vector differs; RuntimeError when the OpenMP or BLAS team differs.
        """
        # dependencies() returns (u, np, update_info, yaml_load_file,
        # Parameterization, Prior); the worker needs only the first two.
        loaded = self.dependencies()
        u = loaded[0]
        np = loaded[1]
        # _interface imports the compiled interface module (ci);
        # _masked_vector_fn returns read(), which returns the masked theory
        # vector of the last evaluation; _check_native_threads checks the
        # OpenMP team size and one thread per BLAS pool.
        from shared_test_units.projection_suites import (
            _interface, _masked_vector_fn, _check_native_threads)
        ci = _interface(u)
        self._check_worker_places(ci)
        read = _masked_vector_fn(u, ci)
        # Step 1: the request. allocated_threads is the OpenMP team of this
        # rank; CAMB always runs with it.
        allocated_threads = required_omp_threads()
        preflight_threads = request.get('threads')
        trials = request.get('trials', [])
        # trial archive path -> (vectors, times), filled row by row by
        # integration_sweep
        extra = {}
        if trials:
            from shared_test_units.w0wa_scoring import integration_sweep
            if preflight_threads is not None:
                raise ValueError('Thread checks require independent predictions.')
            for target, rule in trials:
                extra[target] = ([], [])
        # A preflight request is either the cache check (rows A, A, B, A with
        # the full team) or the thread check (row A with one thread); the
        # warm-up is A in both.
        if preflight_threads is not None:
            rows = request['rows']
            if 2 > allocated_threads or len(rows) not in (1, 4):
                raise ValueError('Preflight needs a team of at least two threads '
                                 'and either four cache rows or one comparison row.')
            expected = 1 if 1 == len(rows) else allocated_threads
            if expected != preflight_threads or request['warmup'] != rows[0]:
                raise ValueError(f'Preflight needs {expected} CosmoLike threads '
                                 'and the first focused point as warm-up.')
            if 4 == len(rows) and (rows[0] != rows[1] or rows[0] != rows[3]
                                  or rows[2] == rows[0]):
                raise ValueError('Preflight requires the ordered points A, A, B, A.')
        # Step 2: the Cobaya input of the example with this setting's CosmoLike
        # controls and CAMB extra_args written over it.
        info, like_name = self.configuration(request['probe'])
        setting = request['setting']
        info['likelihood'][like_name].update(setting['likelihood'])
        info['theory']['camb']['extra_args'].update(setting['camb'])
        # One entry per row, in row order. Preflight only: native_maxima and
        # before_theory hold the OpenMP team size read during each call,
        # camb_counts the number of calls of each CAMB component.
        vectors = []
        costs = []
        native_maxima = []
        before_theory = []
        camb_counts = {}
        if preflight_threads is not None:
            # omp_max_threads(runtime) reads the team size of the OpenMP
            # runtime CosmoLike uses (see _check_worker_places for CDLL).
            from ctypes import CDLL
            runtime = CDLL(ci.__file__)
        # The model is a context manager: leaving the with block, also through
        # an exception, closes its likelihood and theory components.
        with u.make_model(info) as model:
            like = model.likelihood[like_name]
            # Cobaya runs CAMB as two theory components, 'camb' and
            # 'camb.transfers' (the transfer functions). The CAMB time of a
            # row is the sum of their timers (configuration() turns timing
            # on): timer.time_sum accumulates seconds, timer.n counts calls.
            camb_parts = []
            for name, component in model.theory.items():
                if 'camb' == name or name.startswith('camb.'):
                    camb_parts.append(component)
            if not camb_parts:
                raise ValueError('CAMB timers missing')
            if preflight_threads is not None:
                # Cobaya can reuse CAMB at repeated cosmologies. Its likelihood
                # cache must stay empty so the repeat and revisit reach CosmoLike.
                # The likelihood's with_omp_threads wrapper reads
                # _cosmolike_omp_threads and sets that CosmoLike team before
                # every set_cosmo_related (likelihood/_cosmolike_prototype_base.py).
                like.set_cache_size(0)
                like._cosmolike_omp_threads = preflight_threads

            def predict(point):
                """Evaluate one point; in preflight, also capture its vector.

                Ordinary mode: cached=False recomputes every component; the
                caller reads the vector after its timers.

                Preflight mode: the full team is set before the call, so CAMB
                runs with allocated_threads; the likelihood's wrapper then
                switches CosmoLike to preflight_threads. The vector is read
                before the finally block gives the full team back to CAMB, and
                its chi2 must equal -2 log L of the same call.

                Arguments:
                  point = {name: value} of the sampled parameters.

                Returns:
                  (result, vector): Cobaya's LogPosterior (logpost, loglikes)
                  and the masked theory vector (None in ordinary mode).
                """
                if preflight_threads is None:
                    return model.logposterior(point, cached=False), None

                # Only the first visit to each cosmology should call CAMB.
                # The likelihood's wrapper sets its own team after CAMB finishes.
                ci.set_omp_threads(n=allocated_threads)
                try:
                    # before_theory: the team the call starts with (CAMB's)
                    _check_native_threads(ci=ci, expected=allocated_threads)
                    before_theory.append(omp_max_threads(runtime))
                    result = model.logposterior(point, cached=True)
                    if not np.isfinite(result.logpost):
                        raise ValueError('Nonfinite preflight prediction')
                    # native_maxima: the CosmoLike team, still set after the
                    # call and after the vector read
                    _check_native_threads(ci=ci, expected=preflight_threads)
                    native_maxima.append(omp_max_threads(runtime))
                    vector = np.array(read(), dtype=np.float64)
                    _check_native_threads(ci=ci, expected=preflight_threads)
                    native_maxima.append(omp_max_threads(runtime))
                    # the vector read is the one the likelihood scored: its chi2
                    # equals -2 log L (one likelihood, loglikes[0])
                    np.testing.assert_allclose(
                        ci.compute_chi2(vector),
                        -2. * result.loglikes[0],
                        rtol=1.e-12,
                        atol=1.e-9,
                    )
                    return result, vector
                finally:
                    # runs also after an exception: the rank gets its full team
                    # back before anything else
                    ci.set_omp_threads(n=allocated_threads)
                    _check_native_threads(ci=ci, expected=allocated_threads)

            # Step 3: the warm-up (not timed, not saved), then the data set:
            # precision = masked inverse covariance (N x N), mask = 1 for a
            # kept entry and 0 for a cut one (N).
            warm, warm_vector = predict(request['warmup'])
            if not np.isfinite(warm.logpost):
                raise ValueError('Nonfinite warm-up prediction')
            _check_native_threads(ci=ci, expected=allocated_threads)
            precision = np.asarray(ci.get_inv_cov_masked())
            mask = np.asarray(ci.get_mask())
            if (mask.ndim != 1 or not np.isin(mask, [0, 1]).all()
                    or precision.shape != (len(mask), len(mask))
                    or not np.isfinite(precision).all()):
                raise ValueError('Runtime mask and retained precision shape disagree')
            # Readback: every listed control of the running likelihood must
            # equal the requested value, so the archive belongs to the setting
            # it is scored as.
            controls = ('accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
                        'integration_accuracy_ss', 'integration_accuracy_gs',
                        'integration_accuracy_gg', 'lmax', 'kmax_boltzmann',
                        *self.EXTRA_READBACK_KEYS,
                        'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                        'lmax_nonlimber', 'use_emulator', 'non_linear_emul', 'IA_model',
                        'data_file', 'path')
            for key in controls:
                value = setting['likelihood'][key]
                if getattr(like, key) != value:
                    raise ValueError(f'Likelihood readback differs: {key}')
            grid_nodes = self.grid_node_readback(like, ci, np)
            # CAMB's own result object of the last transfer computation; its
            # Params hold the values CAMB used. The effective kmax may exceed
            # the requested one (Cobaya raises it to the largest k a likelihood
            # asks for), so only a smaller kmax fails.
            _, transfer = model.theory['camb.transfers'].get_CAMB_transfers()
            params = transfer.Params
            tolerance_values = nonlinear_tolerances(
                options=setting['camb'],
                model=params.NonLinearModel,
            )
            if (params.Accuracy.AccuracyBoost != setting['camb']['AccuracyBoost'] or
                params.Transfer.k_per_logint != setting['camb']['k_per_logint'] or
                params.Transfer.kmax < setting['camb']['kmax']):
                raise ValueError('CAMB numerical readback differs')
            angular = setting['camb']['lAccuracyBoost']
            if params.Accuracy.lAccuracyBoost != angular:
                raise ValueError(f'Runtime CAMB lAccuracyBoost '
                                 f'{params.Accuracy.lAccuracyBoost} differs from {angular}')
            # Step 4: the rows in order. A row's CosmoLike time is the growth of
            # the likelihood timer's total across the call, its CAMB time the
            # growth of the CAMB timers (sum(... for ...) adds the totals of the
            # two components): pair = [CosmoLike, CAMB] seconds.
            for index, point in enumerate(request['rows']):
                native_before = like.timer.time_sum
                camb_before = sum(part.timer.time_sum for part in camb_parts)
                result, vector = predict(point)
                pair = [like.timer.time_sum - native_before,
                        sum(part.timer.time_sum for part in camb_parts) - camb_before]
                # Ordinary mode reads the vector here, outside the timed call.
                # In preflight the first row repeats the warm-up point A, so
                # its vector must equal the warm-up vector bit for bit.
                if preflight_threads is None:
                    vector = np.asarray(read(), dtype=np.float64)
                elif 0 == index:
                    np.testing.assert_array_equal(warm_vector, vector)
                if not np.isfinite(result.logpost) or not np.isfinite(vector).all():
                    raise ValueError(f'Nonfinite prediction at exact row {index}: {point}')
                if not np.array_equal(precision, np.asarray(ci.get_inv_cov_masked())):
                    raise ValueError('Survey precision changed across rows')
                if vector.shape != (len(mask),):
                    raise ValueError('Runtime full vector shape differs from the mask')
                np.testing.assert_array_equal(mask, np.asarray(ci.get_mask()))
                vectors.append(vector.copy())
                costs.append(pair)
                # Trials: CosmoLike again at this row with each other rule, on
                # the same CAMB output; integration_sweep then restores the
                # original rule and checks that its vector comes back unchanged.
                if trials:
                    integration_sweep(
                        ci=ci,
                        like=like,
                        read=read,
                        baseline=vectors[-1],
                        trials=trials,
                        extra=extra,
                        precision=precision,
                    )
            # With trials, each CAMB component ran once per row plus the
            # warm-up: the trials reused CAMB and never called it.
            if trials:
                for component in camb_parts:
                    if component.timer.n != len(request['rows']) + 1:
                        raise ValueError('Unexpected CAMB call count in integration scan.')
                np.testing.assert_array_equal(mask, ci.get_mask())
                np.testing.assert_array_equal(precision, ci.get_inv_cov_masked())
            # Preflight call counts for the receipt, warm-up included
            # (_validate_preflight_readback states the expected values).
            if preflight_threads is not None:
                native_count = like.timer.n
                for name, component in model.theory.items():
                    if 'camb' == name or name.startswith('camb.'):
                        camb_counts[name] = component.timer.n
        # Step 5: the readback saved with the vectors: the CosmoLike controls,
        # the CAMB values read from CAMB itself and the OpenMP team. The run
        # must also use the physics the selection is made for: N_eff = 3.046
        # (setting['camb']['nnu']) and HMCode2020 (mead2020).
        readback = {'native': {}, 'CAMB': {
            'AccuracyBoost': params.Accuracy.AccuracyBoost,
            'lAccuracyBoost': params.Accuracy.lAccuracyBoost,
            'k_per_logint': params.Transfer.k_per_logint,
            'effective_kmax': params.Transfer.kmax,
            'nnu': params.N_eff,
            'nonlinear_model': str(type(params.NonLinearModel)),
            'halofit_version': params.NonLinearModel.halofit_version,
            **tolerance_values},
            'omp_threads': required_omp_threads()}
        if grid_nodes is not None:
            readback['grid_nodes'] = grid_nodes
        if not np.isclose(params.N_eff, setting['camb']['nnu'], rtol=0, atol=1.e-12):
            raise ValueError('Runtime CAMB neutrino convention differs')
        if params.NonLinearModel.halofit_version != 'mead2020':
            raise ValueError('Runtime CAMB nonlinear route differs from HMCode2020')
        for key in controls:
            readback['native'][key] = getattr(like, key)
        if preflight_threads is not None:
            readback.update({
                'method': self.PREFLIGHT_METHOD,
                'allocated_threads': allocated_threads,
                'cosmolike_threads': preflight_threads,
                'native_maxima': native_maxima,
                'before_theory': before_theory,
                'native_calls': native_count,
                'camb_calls': camb_counts,
            })
            self._validate_preflight_readback(
                readback=readback,
                cosmolike_threads=preflight_threads,
                allocated_threads=allocated_threads,
            )
        # One compressed .npz archive; the readback is stored as a JSON string
        # (a 0-d text array). Then one archive per trial: the same precision and
        # mask, the trial's vectors and times (CAMB time 0), and a readback with
        # the trial's multipliers and shared_camb = True.
        np.savez_compressed(output, vectors=vectors, precision=precision, costs=costs,
                            mask=mask, readback=json.dumps(readback))
        for target, rule in trials:
            other = deepcopy(readback)
            other['native'].update(rule)
            other['shared_camb'] = True
            predictions, times = extra[target]
            np.savez_compressed(
                target,
                vectors=predictions,
                precision=precision,
                costs=times,
                mask=mask,
                readback=json.dumps(other),
            )

    def evaluate(
        self,
        probe,  # shear or 3x2pt
        setting,  # CosmoLike and CAMB numerical controls
        rows,  # ordered parameter dictionaries
        target,  # output NPZ path
        warmup=None,  # optional untimed point
        threads=None,  # CosmoLike team for a preflight comparison
        read_result=True,  # load this rank's archive immediately
        run_model=None,  # optional two-argument test evaluator
        trials=None,  # additional quadratures sharing the same CAMB output
    ):
        """Build one model, run the ordered rows and optionally read the saved arrays.

        The request is written to <target>.json, and run_model receives it
        after a JSON round trip (json.dumps, then json.loads), so the worker
        sees exactly what the file holds. The last row warms up the model
        unless warmup is given. MPI batches (evaluate_all) call this with
        read_result=False and read the archives once all ranks finish.

        Arguments:
          probe       = 'shear' or '3x2pt'.
          setting     = {'likelihood': dict, 'camb': dict} of one candidate.
          rows        = ordered list of points {name: value}.
          target      = .npz path of the result (a Path).
          warmup      = untimed first point; None selects rows[-1].
          threads     = CosmoLike team of a preflight check; None for an
                        ordinary evaluation.
          trials      = list of (archive path, {multiplier key: value}): other
                        quadrature rules sharing this setting's CAMB output;
                        None for none.

          read_result = True reads the archive back and returns it.
          run_model   = the function that evaluates the request (worker; a unit
                        test passes a recorder).

        Returns:
          {array name: numpy array} of the archive when read_result is True,
          else None.

        Side effects:
          writes <target>.json and, through run_model, target.
        """
        # Accessing worker through self binds the survey to the method.
        # Both the bound method and a test evaluator take (request, output).
        if run_model is None:
            run_model = self.worker
        if not rows:
            raise ValueError(
                f"{probe} has no rows to evaluate. Supply at least one point "
                "from the focused or broad bank."
            )
        if warmup is None:
            warmup = rows[-1]
        request = {
            'probe': probe,
            'setting': setting,
            'rows': rows,
            'warmup': warmup,
        }
        if threads is not None:
            request['threads'] = threads
        # an absolute path, still valid after the chdir below
        target = target.resolve()
        if trials:
            request['trials'] = trials
        # The payload is the request written as JSON text. The worker receives
        # that same decoded text; a tuple, for example, arrives as a list.
        payload = json.dumps(request)
        target.with_suffix('.json').write_text(payload)
        # chdir(COCOA) makes Cocoa/ the working folder inside the with block
        # (the yamls give their data paths relative to it) and restores the
        # previous folder at its end.
        from contextlib import chdir
        with chdir(self.COCOA):
            run_model(json.loads(payload), target)
        if read_result:
            import numpy as np
            # allow_pickle=False reads plain arrays only; the dict comprehension
            # copies every array out before the with block closes the file
            with np.load(target, allow_pickle=False) as saved:
                return {key: saved[key] for key in saved.files}

    def test_evaluate_worker_environment(self, tmp_path):
        """Every job stays on its rank and passes only its CosmoLike thread count.

        evaluate() calls a recording function in place of worker() three times
        (ordinary, one-thread comparison, ordinary). Each call must run in
        Cocoa/ with the environment unchanged and receive the request that its
        JSON file holds; the working folder and the environment must be
        restored afterwards.

        Arguments:
          tmp_path = pytest-provided setup: a fresh empty folder for this test.
        """
        original = os.environ.copy()
        original_cwd = Path.cwd()
        calls = []

        def direct(
            request,  # worker input after JSON decoding
            target,  # worker output archive
        ):
            """Record one worker request and check its folder and environment.

            Arguments:
              request = the request dict that evaluate() passes to run_model.
              target  = the .npz path that evaluate() passes.
            """
            assert Path.cwd() == self.COCOA
            assert os.environ == original
            assert json.loads(target.with_suffix('.json').read_text()) == request
            calls.append((target.name, request.get('threads'), request['warmup']))

        # Bracket the one-thread call with two ordinary calls to detect a thread limit
        # that leaks into the next evaluation.
        for threads, name in ((None, 'first'), (1, 'comparison'), (None, 'last')):
            self.evaluate(
                probe='shear', setting={}, rows=[{'x': 1}],
                target=tmp_path / f'{name}.npz',
                threads=threads,
                run_model=direct,
                read_result=False,
            )
        assert calls == [('first.npz', None, {'x': 1}),
                         ('comparison.npz', 1, {'x': 1}),
                         ('last.npz', None, {'x': 1})]
        assert os.environ == original
        assert Path.cwd() == original_cwd

    def evaluate_all(
        self,
        jobs,  # ordered evaluation requests
        mpi_comm=None,  # MPI communicator or None
        root_only=False,  # collect results only on rank zero
        owners=None,  # optional rank assignments
    ):
        """Run evaluate() for every job, split over MPI ranks, and read all results.

        Each rank runs the jobs it owns, one after another, and writes one
        archive per job. The ranks then exchange their outcomes with allgather,
        a collective call: every rank sends one value and receives the list of
        the values of all ranks.

        A collective call returns only when every rank has reached it. So a
        failing job is caught and reported, never raised at once: a rank that
        left early would never reach the call, and the other ranks would wait
        for it forever.

        A failed speculative job (a broad evaluation started before the
        selection knows whether it needs that setting) is deferred: its
        result is {'deferred_error': message}, which w0wa_jobs.prediction()
        raises only if the selection asks for the setting. Any other failure
        stops the batch on all ranks.

        Rank 0 then reads the archives in request order, and bcast (broadcast)
        sends its outcome to every rank.

        Arguments:
          jobs      = keyword arguments of evaluate(), one dict per evaluation;
                      each names its own output file. An optional 'speculative'
                      key marks a deferrable job.
          mpi_comm  = MPI communicator, or None for serial execution.
          root_only = True returns the results on rank 0 only (None on the
                      others), so the large arrays are not sent to every rank.
          owners    = rank of each job, or None for round-robin assignment.

        Returns:
          list of evaluate() results in job order (dicts of arrays, or
          {'deferred_error': text}); None on ranks other than 0 when root_only.

        Raises:
          ValueError when owners does not give one valid rank per job;
          RuntimeError on every rank when a required evaluation or a read fails.
        """
        import time
        import numpy as np
        rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
        size = 1 if mpi_comm is None else mpi_comm.Get_size()
        # round robin: job i goes to rank i mod size
        if owners is None:
            owners = [index % size for index in range(len(jobs))]
        if len(owners) != len(jobs) or any(not 0 <= owner < size for owner in owners):
            raise ValueError('Each evaluation job needs one owner within the MPI communicator.')
        # time.monotonic() is a wall clock that never jumps when the system
        # clock is reset. rows counts the rows this rank evaluates; problem
        # keeps the first failure of a required job; deferred maps the target
        # of a failed speculative job to its message.
        start = time.monotonic()
        rows = 0
        problem = None
        from shared_test_units.w0wa_scoring import worker_jobs
        deferred = {}
        # worker_jobs yields the jobs this rank owns; jobs that share one CAMB
        # output (an 'integration_group') arrive as one job with 'trials'.
        for job in worker_jobs(jobs=jobs, owners=owners, rank=rank):
            speculative = job.pop('speculative', False)
            try:
                began = time.monotonic()
                # CPU seconds of the whole process, all threads together:
                # CPU/wall near the thread count means the team was busy
                cpu_start = time.process_time()
                self.evaluate(**job, read_result=False)
                trial_count = 1 + len(job.get('trials', []))
                rows += trial_count * len(job['rows'])
                elapsed = time.monotonic() - began
                usage = ''
                if elapsed > 0:
                    usage = f", CPU/wall {(time.process_time() - cpu_start) / elapsed:.2f}"
                if trial_count > 1:
                    usage += f", {trial_count} rules per CAMB prediction"
                print(f"MPI work for {job['probe']}/{job['target'].stem} on rank {rank}: "
                      f"{len(job['rows'])} rows in {elapsed:.2f} s{usage}", flush=True)
            except Exception as failure:
                # Catch every error: this rank must still reach the allgather
                # below, or the other ranks would wait for it forever.
                message = f'{job["target"].name}: {failure}'
                if speculative:
                    deferred[job['target']] = message
                    print(f'Deferred broad evaluation error: {message}', flush=True)
                    continue
                problem = message
                break
        # Stop the clock before the first collective, not after the slowest rank.
        timing = (rows, round(time.monotonic() - start, 2))
        # allgather: every rank sends its (problem, timing, deferred) and
        # receives the list of the values of all ranks, in rank order.
        if mpi_comm is not None:
            reports = mpi_comm.allgather((problem, timing, deferred))
            if 0 == rank:
                timings = [item[1] for item in reports]
                print(f'MPI work for {jobs[0]["target"].stem if jobs else "empty batch"} '
                      f'(rows, seconds) by rank: {timings}', flush=True)
            for _, _, failures in reports:
                deferred.update(failures)
            errors = [item[0] for item in reports if item[0] is not None]
            if errors:
                raise RuntimeError('; '.join(errors))
        elif problem is not None:
            raise RuntimeError(problem)

        # Rank 0 reads every archive in request order; a deferred job gives
        # {'deferred_error': message} in its place.
        results = []
        if 0 == rank:
            # probe -> the first precision matrix read for it
            precisions = {}
            try:
                for job in jobs:
                    if job['target'] in deferred:
                        results.append({'deferred_error': deferred[job['target']]})
                        continue
                    with np.load(job['target'], allow_pickle=False) as saved:
                        result = {key: saved[key] for key in saved.files}
                    # Retain one copy of a common precision without hiding a mismatch.
                    # setdefault stores the first precision of each probe and
                    # returns it; an equal later one is replaced by that same
                    # array object, so the N x N matrix is held once in memory.
                    # A different one stays, and distances() refuses the pair.
                    first = precisions.setdefault(job['probe'], result['precision'])
                    if np.array_equal(first, result['precision']):
                        result['precision'] = first
                    results.append(result)
            except Exception as failure:
                problem = f'Cannot read {job["target"]}: {failure}'
        # bcast sends the value of rank 0 to every rank, so a read failure on
        # rank 0 stops all ranks together.
        if mpi_comm is not None:
            problem = mpi_comm.bcast(problem, root=0)
        if problem is not None:
            raise RuntimeError(problem)
        if root_only:
            return results if 0 == rank else None
        if mpi_comm is not None:
            return mpi_comm.bcast(results, root=0)
        return results

    def native_helpers(self):
        """Return the integration rules used for both scheduling and selection."""
        from . import projection_suites
        return projection_suites

    def _row_cost(self, job):
        """Estimate the relative work of one evaluation, for MPI placement only.

        The weights only balance the load of the ranks; they never enter a
        score or a selection, so a rough fixed estimate is enough (a poor
        weight only leaves some ranks idle for longer).

        One ordinary evaluation costs about 1. The raised CAMB settings
        (AccuracyBoost 2 or 3) dominate where present; with CAMB at the MCMC
        setting the cost grows with the radial nodes of the projection
        integrals (accuracyboost times the node counts of the integration
        setting) and, for 3x2pt, with the non-Limber cap lmax_nonlimber.

        Arguments:
          job = evaluate() keyword dict; reads job['probe'] and the controls of
                job['setting'].

        Returns:
          the work of one row relative to one ordinary evaluation (float > 0).
        """
        controls = job['setting']['likelihood']
        camb = job['setting']['camb']
        angular = camb['lAccuracyBoost']
        # Relative to one ordinary evaluation. The high reference asks CAMB
        # for a wider k range than the trial changing only its sampling.
        if 3 <= camb['AccuracyBoost']:
            return 45. * angular
        if 2 <= camb['AccuracyBoost']:
            if 40 <= controls['kmax_boltzmann']:
                return 14. * angular
            return 7. * angular

        # With CAMB fixed, longer radial sums dominate the high-level rows.
        suites = self.native_helpers()
        # (level, m_ss, m_gs, m_gg) of this job: the generator inside tuple()
        # reads one control per key of NATIVE_KEYS
        setting = tuple(controls[key] for key in suites.NATIVE_KEYS)
        boost = controls['accuracyboost']
        # Count panels as well as per-panel nodes. The longer non-Limber
        # sum magnifies the cost of the most accurate galaxy quadratures.
        # galaxy, shear = Gauss-Legendre node counts of the galaxy rules (gs
        # plus gg) and of the shear rule, each divided below by the count of
        # the finest level ([-1]). The weights 0.14, 0.6 and 0.8 are fixed
        # rough ratios: they only decide which rank gets which job.
        galaxy, shear = suites._native_node_counts(setting=setting)
        work = 1. + 0.14 * boost * shear / suites.NATIVE_SHEAR_NODES[-1]
        if '3x2pt' == job['probe']:
            nodes = suites.NATIVE_GGL_NODES[-1] + suites.NATIVE_CLUSTERING_NODES[-1]
            radial = 0.6 + 0.8 * controls['lmax_nonlimber'] / 800
            work += radial * boost * galaxy / nodes
        return work + angular - 1.

    def evaluate_all_rows(
        self,
        jobs,  # ordered evaluation requests
        mpi_comm=None,  # MPI communicator or None
        root_only=False,  # collect results only on rank zero
    ):
        """Distribute ordered accuracy rows with one original warm-up per group.

        evaluate_row_jobs (shared_test_units.w0wa_scoring) splits the rows
        of a job into strided groups when ranks would otherwise sit idle; each
        group starts with the job's own warm-up point (its warmup, else its
        last row). The groups are placed by the fixed weights of _row_cost,
        and rank 0 puts the rows back in their original order.

        Arguments:
          jobs      = evaluate() keyword dicts, each with ordered rows and its
                      own target.
          mpi_comm  = MPI communicator, or None.
          root_only = True returns the results on rank 0 only; only rank 0
                      needs the large CosmoLike postprocessing batch.

        Returns:
          list of evaluate() results in job order; None on the other ranks
          when root_only.
        """
        from shared_test_units.w0wa_scoring import evaluate_row_jobs
        return evaluate_row_jobs(
            jobs=jobs,
            mpi_comm=mpi_comm,
            run_jobs=self.evaluate_all,
            costs=[self._row_cost(job) for job in jobs],
            root_only=root_only,
        )

    def distances(
        self,
        candidate,  # trial predictions
        reference,  # comparison predictions
    ):
        """Return the prediction distance delta chi2 of a candidate at every row.

        delta chi2_i = r_i^T C^-1 r_i with r_i = candidate vector minus reference
        vector at row i and C^-1 the retained precision matrix (the full matrix,
        not its diagonal). Both evaluations must use the same mask and
        precision, or the comparison would mix different data sets.

        Arguments:
          candidate = evaluate() result of the candidate.
          reference = evaluate() result of the reference, same rows.

        Returns:
          1-D float array, one delta chi2 per row.

        Raises:
          ValueError when masks, precisions or shapes differ, or a distance is
          nonfinite or negative.
        """
        import numpy as np
        if not np.array_equal(candidate['mask'], reference['mask']):
            raise ValueError('Candidate and reference retained masks differ')
        if not np.array_equal(candidate['precision'], reference['precision']):
            raise ValueError('Candidate and reference precision differ')
        if candidate['vectors'].shape != reference['vectors'].shape:
            raise ValueError('Candidate and reference vector shapes differ')
        residual = candidate['vectors'] - reference['vectors']
        precision = reference['precision']
        if residual.ndim != 2 or precision.shape != (residual.shape[1],)*2:
            raise ValueError('Prediction vector or precision shape differs')
        # einsum computes, for every row i, sum_jk residual[i,j] P[j,k] residual[i,k]
        scores = np.einsum('ij,jk,ik->i', residual, precision, residual)
        if not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError('Prediction distances must be finite and nonnegative')
        return scores

    def stored_references(
        self,
        probe,  # shear or 3x2pt
        like,  # survey likelihood name
        ladder,  # ordered numerical candidates
        finer,  # strict reference controls
        points,  # sampled parameter rows
        store,  # reference store and source identity
    ):
        """Look up the three references of --run in the project's reference store.

        The key of each reference (shared_test_units.reference_store) is the
        likelihood name with the label, the full setting (the resolved
        likelihood block and CAMB extra_args of candidates()), the points and
        the computation identity: the source files of the computation and the
        prior and physics hash of the example (provenance_support).

        The candidate ladder and the thread count are not part of the key, so
        a change of the LCDM default that changes the ladder keeps the
        references.

        Arguments:
          probe  = 'shear' or '3x2pt'.
          like   = likelihood name, from configuration().
          ladder = (name, setting) pairs from candidates(); the last is "high".
          finer  = the finer reference setting.
          points = {'focused': rows, 'broad': rows} from bank().
          store  = the store context (reference_store.open_store).

        Returns:
          {label: {'key', 'entry', 'setting', 'rows'}} for the labels of
          REFERENCE_JOBS; 'entry' is the stored entry or None (compute it).
        """
        from shared_test_units import reference_store
        physics = self.provenance_support(probe)
        settings = {'high': ladder[-1][1], 'finer': finer, 'broad_finer': finer}
        references = {}

        # The reference label selects both the numerical setting and the ordered rows
        # it was computed on.
        for label, rows in self.REFERENCE_JOBS:
            key = reference_store.reference_key(
                context=store,
                name=f'test_w0wa_accuracy/{probe}/{like}/{label}',
                setting=settings[label],
                points=points[rows],
                physics_sha256=physics,
            )
            entry = reference_store.lookup(context=store, key=key)
            references[label] = {'key': key, 'entry': entry, 'setting': settings[label],
                                 'rows': rows}
        return references

    def reused_reference(
        self,
        probe,  # shear or 3x2pt
        like,  # survey likelihood name
        label,  # reference or curve identifier
        setting,  # numerical controls
        rows,  # requested parameter rows
        old_rows,  # rows of the previous sample
        store,  # reference store and source identity
        work,  # folder for rank-local evaluations
        mpi_comm=None,  # MPI communicator or None
        root=True,  # true on the writing rank
        anchor=None,  # live precision and mask
    ):
        """Return a broad reference from the rows an older bank shares, plus the new rows.

        With --reuse-rows-from, a broad bank in which some rows were replaced
        takes the stored reference vectors of its kept rows from the entry of
        the old bank. Steps:
          1. evaluate the rows the old bank does not hold, split over the
             ranks; their result gives the precision and mask of this run;
          2. reference_store.reuse_rows looks up the old entry and returns its
             vectors of the kept rows (an entry computed with other sources is
             first checked by computing one old row again, evaluate_old_row);
          3. without a usable entry, evaluate the kept rows too; with one,
             require its precision digest and mask to equal those of step 1;
          4. merge the vectors in the row order of this bank.

        Arguments:
          probe, like    = as in stored_references.
          label          = the reference label ('broad_finer', 'post_reference', ...).
          setting        = the reference setting.
          rows           = the broad points of this run.
          old_rows       = the broad points of the old bank.
          store          = the store context.
          work           = folder of the evaluation files.
          anchor         = live candidate supplying precision and mask when
                           every requested point belongs to the old bank.
          mpi_comm, root = as in evaluate_all.

        Returns:
          {'vectors', 'precision', 'mask'} as evaluate() returns them.

        Raises:
          ValueError when the new rows give another precision or mask than the
          stored entry.
        """
        import numpy as np
        from shared_test_units import reference_store
        rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
        size = 1 if mpi_comm is None else mpi_comm.Get_size()

        def evaluate_rows(
            indices,  # row numbers to evaluate
            tag,  # name for these temporary archives
        ):
            """Evaluate the given rows, split over the MPI ranks.

            Arguments:
              indices = indices into rows of the points to evaluate.
              tag     = text in the archive names: 'new_rows' or 'kept_rows'.

            Returns:
              ({row index: data vector}, the first job's evaluate() result,
              which carries the precision matrix and the mask).
            """
            jobs = []
            chunks = []
            for part in range(size):
                # indices[part::size] takes every size-th entry from position
                # part: the rows are dealt round robin, one job per rank
                chunk = indices[part::size]
                if chunk:
                    chunks.append(chunk)
                    jobs.append({'probe': probe, 'setting': setting,
                                 'rows': [rows[index] for index in chunk],
                                 'target': work / f'{label}_{tag}_{part}.npz'})
            measured = self.evaluate_all(jobs, mpi_comm)
            # zip pairs each chunk with its result; position is the place of
            # a row inside its job
            vectors = {}
            for chunk, result in zip(chunks, measured):
                for position, index in enumerate(chunk):
                    vectors[index] = result['vectors'][position]
            return vectors, measured[0]

        # Step 1: the rows of this bank that the old bank does not hold (the
        # points are compared as {name: value} dicts)
        missing = []
        for index, point in enumerate(rows):
            if dict(point) not in [dict(old) for old in old_rows]:
                missing.append(index)
        if not rows:
            raise ValueError(f'{label}: the requested reference bank is empty')
        if missing:
            vectors, first = evaluate_rows(missing, 'new_rows')
        elif anchor is not None:
            # The store saves a mask and a digest of the precision matrix.
            # Check both against a live candidate before using any cached rows.
            vectors, first = {}, anchor
        else:
            # A standalone caller without a live candidate needs one row to
            # obtain the precision. Keep the result in case the store misses.
            vectors, first = evaluate_rows([0], 'data_check')

        def evaluate_old_row(row):
            """Return the reference vector at one old point (each rank writes its own file).

            reuse_rows runs on every rank, so every rank may call this.

            Arguments:
              row = index of the point in old_rows.

            Returns:
              the data vector of that point (1D array).
            """
            result = self.evaluate(probe, setting, [old_rows[row]],
                              work / f'{label}_check_rank{rank}.npz')
            return result['vectors'][0]

        # Step 2: the key the reference had at the old points (same name,
        # setting and physics as in this run)
        old_key = reference_store.reference_key(
            context=store, name=f'test_w0wa_accuracy/{probe}/{like}/{label}',
            setting=setting, points=old_rows, physics_sha256=self.provenance_support(probe))
        reused = reference_store.reuse_rows(
            context=store, old_key=old_key, old_points=old_rows, new_points=rows,
            precision=first['precision'], evaluate_row=evaluate_old_row, write=root)
        if root:
            count = 0 if reused is None else len(reused['rows'])
            print(f'reference {label}: {len(missing)} new rows evaluated, {count} rows '
                  f'reused from the old bank ({old_key["reason"]})', flush=True)
        # Step 3: no usable old entry: evaluate the kept rows too. Else the old
        # entry must belong to the same data: its precision digest and its mask
        # (stored as int8) must equal those of step 1.
        if reused is None:
            kept = [index for index in range(len(rows)) if index not in vectors]
            if kept:
                more, measured = evaluate_rows(kept, 'kept_rows')
                if not vectors:
                    first = measured
                vectors.update(more)
        else:
            if (not reference_store.same_precision(entry=reused, precision=first['precision'])
                    or not np.array_equal(np.asarray(first['mask']).astype('int8'),
                                          reused['mask'])):
                raise ValueError(f'{label}: {reused["file"]} belongs to other data')
            vectors.update(reused['rows'])
        # Step 4: one array (rows, N) in the row order of this bank
        merged = np.array([vectors[index] for index in range(len(rows))])
        return {'vectors': merged, 'precision': first['precision'], 'mask': first['mask']}

    def reference_result(
        self,
        reference,  # lookup for one reference setting
        measured,  # newly evaluated predictions
        anchor,  # live precision and mask
        store,  # reference store and source identity
        root,  # true on the writing rank
    ):
        """Return one reference as an evaluate() result, from the store or measured.

        A stored reference has no precision and mask of its own: it takes those
        of a candidate measured in the same run (anchor), after
        reference_store.check_entry has compared the stored precision digest,
        mask and row count with them. A measured reference is written into the
        store by rank 0.

        Arguments:
          reference = one value of stored_references().
          measured  = the evaluate() result of the reference, or None when it is stored.
          anchor    = an evaluate() result of a candidate at the same rows.
          store     = the store context.
          root      = True on MPI rank 0 (the only rank that writes).

        Returns:
          {'vectors', 'precision', 'mask'} as distances() reads them.

        Raises:
          ValueError from reference_store.check_entry when the stored entry
          does not belong to this run's data.
        """
        from shared_test_units import reference_store
        entry = reference['entry']
        if entry is not None:
            # An entry found in an earlier successful test run ('previous', set
            # by w0wa_jobs.previous_references) is checked and copied into this
            # run's store by rank 0; any other stored entry is only checked.
            if reference.get('previous') and root:
                reference_store.save_previous_entry(
                    context=store,
                    key=reference['key'],
                    entry=entry,
                    precision=anchor['precision'],
                    mask=anchor['mask'],
                    count=len(anchor['vectors']),
                )
            else:
                reference_store.check_entry(
                    entry=entry,
                    precision=anchor['precision'],
                    mask=anchor['mask'],
                    count=len(anchor['vectors']),
                )
            return {'vectors': entry['vectors'], 'precision': anchor['precision'],
                    'mask': anchor['mask']}
        if root:
            reference_store.save(
                context=store,
                key=reference['key'],
                vectors=measured['vectors'],
                precision=measured['precision'],
                mask=measured['mask'],
            )
        return measured

    def runtime_ladder(self, ladder):
        """Return the settings that require runtime preflight evidence."""
        return ladder

    def preflight_jobs(
        self,
        probe,  # shear or 3x2pt
        ladder,  # ordered numerical candidates
        finer,  # strict reference controls
        points,  # sampled parameter rows
        output,  # output file or folder
    ):
        """Build the two independent jobs for each setting of this probe.

        For every ladder setting and for finer:
          - the cache job evaluates the focused points A, A, B, A (A = the
            first focused point, B = the second) with the full team as the
            CosmoLike team: the repeat and the revisit must give the vector of
            A bit for bit, and B must differ;
          - the thread job evaluates A once with a CosmoLike team of one
            thread: its vector must equal the first vector of the cache job.
        The four calls of the cache check stay together in one job, so one
        model on one worker sees the whole sequence.

        Arguments:
          probe  = 'shear' or '3x2pt'.
          ladder = (name, setting) pairs from candidates().
          finer  = the finer reference setting.
          points = bank() result; its first two focused points are used.
          output = folder of the job files (created when missing).

        Returns:
          (jobs, other_threads): the evaluate() keyword dicts, two per setting
          (<name>.npz, then <name>_other_threads.npz), and the CosmoLike team
          of the thread jobs (1).

        Raises:
          ValueError when OMP_NUM_THREADS is below 2 (the check needs two
          different team sizes).
        """
        allocated_threads = required_omp_threads()
        if 2 > allocated_threads:
            raise ValueError('Preflight needs OMP_NUM_THREADS at least 2 to compare '
                             'distinct CosmoLike teams; increase the MPI allocation')
        output.mkdir(parents=True, exist_ok=True)
        # No job sets 'warmup': evaluate() then warms up with the last row,
        # which is A in both jobs, as worker() requires.
        first = points['focused'][0]
        sequence = [first, first, points['focused'][1], first]
        other_threads = 1
        settings = ladder + [('finer', finer)]
        # Keep both complete sequences. Their names identify the results.
        jobs = []
        for name, setting in settings:
            cache_job = {'probe': probe, 'setting': setting, 'rows': sequence,
                         'target': output / (name + '.npz'),
                         'threads': allocated_threads}
            thread_job = {'probe': probe, 'setting': setting, 'rows': [first],
                          'target': output / (name + '_other_threads.npz'),
                          'threads': other_threads}
            jobs.append(cache_job)
            jobs.append(thread_job)
        return jobs, other_threads

    def _validate_preflight_readback(
        self,
        readback,  # measured counts from this independent model
        cosmolike_threads,  # one for the comparison or the allocated count
        allocated_threads,  # OpenMP threads available to CAMB
    ):
        """Require actual evaluations of A, A, A, B, A or A, A including warm-up.

        The counts include the warm-up. A cache job (CosmoLike team =
        allocated_threads) sees A (warm-up), A, A, B, A: five CosmoLike calls
        and two CAMB calls, since Cobaya reuses CAMB at the repeated A. A
        thread job (team 1) sees A (warm-up), A: two CosmoLike calls and one
        CAMB call.

        Every call must start with the full team (before_theory, the team CAMB
        gets) and run CosmoLike with the requested team (two readings per call
        in native_maxima).

        Arguments:
          readback          = the readback dict of one preflight archive.
          cosmolike_threads = CosmoLike team of that job: 1, or allocated_threads.
          allocated_threads = OpenMP threads of the rank (the team of CAMB), >= 2.

        Returns:
          nothing when every count matches.

        Raises:
          ValueError naming the first count that differs.
        """
        if not isinstance(allocated_threads, int) or 2 > allocated_threads:
            raise ValueError('Preflight requires at least two allocated threads')

        # Only CosmoLike changes its team size. CAMB should see the full allocation
        # even on the one-thread comparison.
        native_calls = 2 if 1 == cosmolike_threads else 5
        camb_calls = 1 if 1 == cosmolike_threads else 2
        if readback.get('before_theory') != [allocated_threads] * native_calls:
            raise ValueError('Preflight did not restore the allocated OpenMP team')
        if readback.get('method') != self.PREFLIGHT_METHOD:
            raise ValueError('Preflight readback method differs')
        if (readback.get('allocated_threads') != allocated_threads or
                readback.get('omp_threads') != allocated_threads or
                readback.get('cosmolike_threads') != cosmolike_threads):
            raise ValueError('Preflight allocated or CosmoLike thread readback differs')

        # The native team size is read twice per call. A matching environment variable
        # alone cannot verify the actual team.
        maxima = readback.get('native_maxima')
        if (not isinstance(maxima, list) or len(maxima) != 2 * native_calls or
                any(value != cosmolike_threads for value in maxima)):
            raise ValueError('Preflight native team readback differs')
        if readback.get('native_calls') != native_calls:
            raise ValueError('Preflight CosmoLike call count differs')
        self.validate_grid_readback(readback)
        counts = readback.get('camb_calls')
        if (not isinstance(counts, dict) or
                set(counts) != {'camb', 'camb.transfers'} or
                any(value != camb_calls for value in counts.values())):
            raise ValueError('Preflight CAMB component call counts differ')

    def preflight_results(
        self,
        settings,  # one setting per job
        jobs,  # ordered evaluation requests
        measured,  # newly evaluated predictions
        other_threads,  # comparison team size
    ):
        """Check the repeat, revisit and other-thread predictions for one probe.

        For every setting: B differs from A; the repeat (row 1) and the
        revisit (row 3) equal row 0 bit for bit; the one-thread vector equals
        row 0; the precision and the mask agree between the two jobs and
        across settings; both readbacks pass _validate_preflight_readback.

        Arguments:
          settings      = (name, setting) pairs: the ladder, then ('finer', finer).
          jobs          = the preflight_jobs() list of this probe.
          measured      = the evaluate() results of jobs, in the same order.
          other_threads = CosmoLike team of the thread jobs (1).

        Returns:
          {name: receipt entry}: settings hash, method, both readbacks, mask
          hash, vector shape and the two bitwise verdicts (True: a failed check
          raises before).

        Raises:
          ValueError or AssertionError at the first failed check.
        """
        import numpy as np

        # file name -> result, so each check finds its job whatever the order
        results = {}
        for index in range(len(jobs)):
            results[jobs[index]['target'].name] = measured[index]
        baseline = None
        records = {}
        for name, setting in settings:
            result = results[name + '.npz']
            other = results[name + '_other_threads.npz']
            if np.array_equal(result['vectors'][0], result['vectors'][2]):
                raise ValueError(f'{name}: changed point B produced the same vector as A')
            # check 1: the repeat (row 1) and the revisit (row 3) equal row 0
            for row in (1, 3):
                np.testing.assert_array_equal(result['vectors'][0], result['vectors'][row])
            # check 2: the other thread count gives the same first vector
            np.testing.assert_array_equal(result['vectors'][:1], other['vectors'])
            np.testing.assert_array_equal(result['precision'], other['precision'])
            np.testing.assert_array_equal(result['mask'], other['mask'])
            # every setting shares the data mask and the precision matrix
            if baseline is not None:
                np.testing.assert_array_equal(result['precision'], baseline['precision'])
                np.testing.assert_array_equal(result['mask'], baseline['mask'])
            baseline = result
            readback = json.loads(str(result['readback']))
            other_readback = json.loads(str(other['readback']))
            angular = setting['camb']['lAccuracyBoost']
            for report in (readback, other_readback):
                if report.get('CAMB', {}).get('lAccuracyBoost') != angular:
                    raise ValueError(f'{name}: readback CAMB lAccuracyBoost differs')
            allocated = readback.get('allocated_threads')
            if not isinstance(allocated, int) or 2 > allocated:
                raise ValueError(f'{name}: invalid allocated thread readback')
            self._validate_preflight_readback(
                readback=readback,
                cosmolike_threads=allocated,
                allocated_threads=allocated,
            )
            self._validate_preflight_readback(
                readback=other_readback,
                cosmolike_threads=other_threads,
                allocated_threads=allocated,
            )
            records[name] = {'settings_sha256': self.canonical(setting),
                             'method': self.PREFLIGHT_METHOD,
                             'readback': readback,
                             'other_readback': other_readback,
                             'mask_sha256': self.canonical(result['mask'].tolist()),
                             'vector_shape': list(result['vectors'].shape),
                             'repeat_change_revisit_bitwise': True,
                             'cross_thread_bitwise': True,
                             'other_threads': other_threads}
        return records

    def run_preflight(
        self,
        args,  # parsed command options
        mpi_comm,  # MPI communicator or None
    ):
        """Schedule both probes together without splitting a cache sequence.

        Each probe keeps its own input bank, controls and receipt. The jobs of
        both probes share one MPI batch, placed by fixed weights. Only rank
        zero reads the output arrays, verifies them and writes the receipts.

        Arguments:
          args     = parsed options; reads probe, lcdm_example, work and output.
          mpi_comm = MPI communicator, or None.

        Returns:
          nothing.

        Side effects:
          writes the job files under <work>/<probe>/preflight/ and, on rank 0,
          <output>/<probe>/preflight/runtime_preflight.json.
        """
        probes = tuple(self.PROBES) if args.probe == 'both' else (args.probe,)
        if mpi_comm is None or 0 == mpi_comm.Get_rank():
            count = required_omp_threads()
            print(f'      CAMB keeps {count} threads and reuses repeated cosmologies. '
                  'CosmoLike recomputes each prediction.', flush=True)
        jobs = []
        checks = []
        for probe in probes:
            info, like = self.configuration(probe)
            ladder, finer = self.candidates(info, like, probe, args.lcdm_example)
            self.verify_lcdm_start(probe, args.lcdm_example)
            points = self.bank(probe, info)
            source = self.provenance(probe, info, ladder, finer)
            folder = args.work.resolve() / probe / 'preflight'
            runtime_ladder = self.runtime_ladder(ladder)
            batch, threads = self.preflight_jobs(probe, runtime_ladder, finer, points, folder)
            checks.append((probe, source, runtime_ladder + [('finer', finer)], batch, threads))
            jobs.extend(batch)

        # Fixed weights for placing the jobs. The sequence job makes 2 CAMB and
        # 5 CosmoLike calls. Its one-thread partner makes 1 CAMB call and 2
        # CosmoLike calls, each counted as OMP_NUM_THREADS calls: one thread
        # does the work of the whole team.
        from shared_test_units.w0wa_scoring import _plan_row_jobs
        size = 1 if mpi_comm is None else mpi_comm.Get_size()
        costs = []
        for job in jobs:
            if 4 == len(job['rows']):
                calls = 2 + 5
            else:
                calls = 1 + 2 * required_omp_threads()
            costs.append(calls * self._row_cost(job))
        # counts of 1: _plan_row_jobs never splits a job, so a cache sequence
        # stays on one rank; group[0] is the rank of each job
        plan = _plan_row_jobs(counts=[1] * len(jobs), costs=costs, size=size)
        measured = self.evaluate_all(
            jobs=jobs,
            mpi_comm=mpi_comm,
            root_only=True,
            owners=[group[0] for group in plan],
        )
        if mpi_comm is not None and 0 != mpi_comm.Get_rank():
            return
        # measured follows the order of jobs, probe after probe; [start:stop]
        # is the part of one probe
        start = 0
        for probe, source, settings, batch, threads in checks:
            stop = start + len(batch)
            runtime = self.preflight_results(settings, batch, measured[start:stop], threads)
            start = stop
            receipt = {'provenance': source, 'runtime': runtime}
            path = args.output / probe / 'preflight' / 'runtime_preflight.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(receipt, indent=2) + '\n')
            print(f'      {probe} settings: {len(settings)} checked, '
                  f'{len(settings)} passed, 0 failed', flush=True)

    def validate_production(
        self,
        probe,  # shear or 3x2pt
        info,  # resolved Cobaya input
        like,  # survey likelihood name
        record,  # saved result to check
        mcmc=None,  # baseline sampler controls
    ):
        """Check that the shipped example still runs the committed selection.

        Compares every CosmoLike control of NATIVE_NUMERICAL and every CAMB key
        of LCDM_CAMB in the example yaml with 'selected_controls' of the record,
        and the prior and physics hash with the one the selection was scored on.

        Arguments:
          probe  = 'shear' or '3x2pt'.
          info   = Cobaya input of the example, from configuration().
          like   = likelihood name, from configuration().
          record = the committed results.json contents.
          mcmc   = the yaml of info (--yaml, for example the user's example), whose prior and
                   physics hash is compared; None for the baseline copy (the default).

        Returns:
          nothing when everything matches.

        Raises:
          ValueError listing each changed control or naming a different
          prior and physics fingerprint.
        """
        differences = self.selection_differences(info, like, record)
        if differences:
            lines = ["The example differs from the saved selection."]
            for (
                block,
                key,
                current,
                selected,
            ) in differences:
                lines.append(f"  {block} {key} = {current}, selection {selected}")
            lines.append("Set these values in the YAML or repeat the selection.")
            raise ValueError("\n".join(lines))
        from mcmc_w0wa_fisher import mcmc_support_hash
        shipped = mcmc_support_hash(probe, mcmc=mcmc)
        if record['provenance']['prior_physics_sha256'] != shipped:
            raise ValueError('Production prior or physics differs from the scored model')

    def selection_differences(
        self,
        info,  # resolved Cobaya input
        like,  # survey likelihood name
        record,  # saved result to check
    ):
        """List the controls of the example yaml that differ from a selection.

        Arguments:
          info   = Cobaya input of the example, from configuration().
          like   = likelihood name, from configuration().
          record = a results.json of --run (its 'selected_controls').

        Returns:
          a list of (yaml block, key, value in the example, selected value);
          empty when the example runs the selection. The yaml block is
          'likelihood: <like>' for a CosmoLike control and
          'theory: camb: extra_args' for a CAMB one.
        """
        current = info['likelihood'][like]
        selected = record['selected_controls']
        differences = []
        for key in self.NATIVE_NUMERICAL:
            if current[key] != selected['likelihood'][key]:
                differences.append(('likelihood: ' + like, key, current[key],
                                    selected['likelihood'][key]))
        for key in self.LCDM_CAMB:
            shipped = info['theory']['camb']['extra_args'][key]
            saved = selected['camb'][key]
            if shipped != saved:
                differences.append(('theory: camb: extra_args', key, shipped,
                                    saved))
        return differences

    def provenance_support(self, probe):
        """Return the hash of the prior and physics of the probe's w0wa example.

        mcmc_support_hash() digests the example's params, prior, likelihood
        options and CAMB block with every numerical accuracy control removed, so
        the hash changes with the model and not with the settings scanned here.

        Arguments:
          probe = 'shear' or '3x2pt'.

        Returns:
          the digest as a 64-character hexadecimal string.
        """
        from mcmc_w0wa_fisher import mcmc_support_hash
        return mcmc_support_hash(probe)

    def committed(self, path):
        """Check that a file on disk equals its version in the last commit.

        --validate-production compares the example with the committed
        selection only, so the shipped example is checked against a fixed,
        reviewed record; warn_if_uncommitted uses the same comparison to
        print a warning. git show HEAD:<path> prints the committed bytes,
        which must equal the bytes on disk.

        Arguments:
          path = file inside the git repository that holds PROJECT.

        Returns:
          nothing when the bytes match.

        Raises:
          ValueError when the bytes differ (or path is outside the repository);
          subprocess.CalledProcessError when git does not know the file at HEAD.
        """
        root = subprocess.check_output(
            ['git', 'rev-parse', '--show-toplevel'],
            cwd=self.PROJECT,
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        relative = path.resolve().relative_to(Path(root))
        saved = subprocess.check_output(
            ['git', 'show', 'HEAD:' + str(relative)],
            cwd=root,
            stderr=subprocess.PIPE,
        )
        if saved != path.read_bytes():
            raise ValueError(f'{relative} differs from its version in the last commit (HEAD)')

    def warn_if_uncommitted(self, path):
        """Print a warning when a record differs from its version in the last commit.

        The plots use generated records under the active run's tests folder.
        Only independent project inputs have a committed version to compare.

        Arguments:
          path = file inside the git repository that holds PROJECT.

        Returns:
          True for an expected run output or a matching file, False on warning.
        """
        run = os.environ.get('COCOA_TEST_RUN')
        if run and path.resolve().is_relative_to(Path(run).resolve() / 'tests'):
            return True
        try:
            self.committed(path)
        except (OSError, ValueError, subprocess.CalledProcessError):
            print(f'WARNING: Could not verify {path} against Git. '
                  'The plot uses the file on disk.', flush=True)
            return False
        return True

    def receipt_problem(
        self,
        receipt_path,  # preflight JSON file
        source,  # expected input identity
        ladder,  # ordered numerical candidates
        finer,  # strict reference controls
    ):
        """Return why the runtime preflight receipt does not cover this computation.

        Arguments:
          receipt_path = preflight/runtime_preflight.json of the probe.
          source       = provenance() of the current computation.
          ladder       = (name, setting) pairs from candidates().
          finer        = the finer reference setting.

        Returns:
          None when the receipt has the computation identity of source and a
          passing determinism entry with the same settings for every
          candidate and for finer; otherwise the reason (text), which names
          the stage to repeat.
        """
        if not receipt_path.is_file():
            return f'{receipt_path} does not exist; run --preflight'
        receipt = json.loads(receipt_path.read_text())
        if self.computation_identity(receipt['provenance']) != self.computation_identity(source):
            return 'Runtime preflight provenance differs; repeat --preflight'

        # The list addition includes the independent finer reference without altering
        # the candidate ladder.
        for name, setting in self.runtime_ladder(ladder) + [('finer', finer)]:
            checked = receipt['runtime'].get(name)
            if checked is None:
                return f'{name}: no runtime preflight entry; repeat --preflight'
            if (checked['settings_sha256'] != self.canonical(setting)
                    or not checked['repeat_change_revisit_bitwise']
                    or not checked['cross_thread_bitwise']):
                return f'{name}: matching runtime and determinism preflight required'
            if checked.get('method') != self.PREFLIGHT_METHOD or checked.get('other_threads') != 1:
                return f'{name}: missing thread comparison, repeat --preflight'

            # Check each thread count against its own readback. Both runs must start
            # theory calculations with the same full allocation.
            allocated = receipt['provenance'].get('omp_threads')
            angular = setting['camb']['lAccuracyBoost']
            try:
                for key, count in (('readback', allocated), ('other_readback', 1)):
                    report = checked.get(key)
                    if not isinstance(report, dict):
                        return f'{name}: missing {key}, repeat --preflight'
                    if report.get('CAMB', {}).get('lAccuracyBoost') != angular:
                        return f'{name}: {key} CAMB lAccuracyBoost differs, repeat --preflight'
                    self._validate_preflight_readback(
                        readback=report,
                        cosmolike_threads=count,
                        allocated_threads=allocated,
                    )
            except ValueError as problem:
                return f'{name}: {problem}, repeat --preflight'
        return None

    def test_preflight_receipt_threads(self, tmp_path):
        """Reject lost thread or call counts, even with matching physics.

        A receipt entry with the counts of a five-thread rank passes
        receipt_problem; the same entry without its method name, with an
        unknown one, or with one wrong count in the thread-check readback is
        refused.

        Arguments:
          tmp_path = pytest-provided setup: a fresh empty folder for this test.
        """
        source = {
            'files': {},
            'prior_physics_sha256': 'model',
            'candidates': 'ladder',
            'finer': 'finer',
            'omp_threads': 5,
        }
        finer = {'camb': {'lAccuracyBoost': CAMB_ANGULAR_ULTRA}}
        check = {
            'settings_sha256': self.canonical(finer),
            'method': self.PREFLIGHT_METHOD,
            'repeat_change_revisit_bitwise': True,
            'cross_thread_bitwise': True,
            'other_threads': 1,
        }
        # The two components of CAMB both run once per distinct cosmology.
        for key, team, calls, theories in (
            ('readback', 5, 5, 2),
            ('other_readback', 1, 2, 1),
        ):
            check[key] = {
                'method': self.PREFLIGHT_METHOD,
                'allocated_threads': 5,
                'omp_threads': 5,
                'cosmolike_threads': team,
                'before_theory': [5] * calls,
                'native_maxima': [team] * (2 * calls),
                'native_calls': calls,
                'camb_calls': {'camb': theories, 'camb.transfers': theories},
                'CAMB': {'lAccuracyBoost': CAMB_ANGULAR_ULTRA},
            }
        path = tmp_path / 'preflight.json'

        def problem(record):
            """Check a single setting through the reader used by the scoring run.

            Arguments:
              record = the receipt entry of the setting 'finer'.

            Returns:
              the answer of receipt_problem: None, or the reason text.
            """
            receipt = {'provenance': source, 'runtime': {'finer': record}}
            path.write_text(json.dumps(receipt))
            return self.receipt_problem(
                receipt_path=path,
                source=source,
                ladder=[],
                finer=finer,
            )

        assert problem(check) is None
        broken = deepcopy(check)
        del broken['method']
        assert problem(broken)
        broken['method'] = 'unrecognized'
        assert problem(broken)
        broken = deepcopy(check)
        del broken['readback']['CAMB']['lAccuracyBoost']
        assert 'lAccuracyBoost' in problem(broken)
        broken = deepcopy(check)
        broken['other_readback']['CAMB']['lAccuracyBoost'] = CAMB_ANGULAR_FINE
        assert 'lAccuracyBoost' in problem(broken)
        for key, value in (
            ('native_calls', 1),
            ('before_theory', [1, 1]),
            ('native_maxima', [1, 1, 1, 5]),
            ('camb_calls', {'camb': 1, 'camb.transfers': 2}),
        ):
            broken = deepcopy(check)
            broken['other_readback'][key] = value
            assert problem(broken)

    def paired_owners(
        self,
        count,  # number of points measured by this group
        size,  # total MPI ranks
        group=0,  # first or second independent set of measurements
        groups=1,  # two when measuring both probes or both Table 1 samples
    ):
        """Assign each point to one rank for the duration of the comparison.

        The ranks are cut into `groups` contiguous blocks, block g holding the
        ranks from g*size//groups up to (g+1)*size//groups - 1 (// is integer
        division); the points of group g are dealt round robin over its block.
        Separate groups therefore use disjoint ranks when possible. With 18
        ranks each probe gets nine for its ten timing points. A single process
        handles both groups in order.

        Arguments:
          count  = number of points measured by this group.
          size   = total number of MPI ranks.
          group  = index of this group, 0 <= group < groups.
          groups = number of groups (two when timing both probes).

        Returns:
          list of count rank numbers: the rank of each point.

        Raises:
          ValueError when group is outside [0, groups) or groups > size.
        """
        if 1 == size:
            return [0] * count
        if not 0 <= group < groups <= size:
            raise ValueError(f'Cannot assign group {group} of {groups} to {size} ranks.')
        first = group * size // groups
        stop = (group + 1) * size // groups
        return [first + index % (stop - first) for index in range(count)]

    def test_paired_owners(self):
        """Use both rank groups for ten timing points and for the 25-point samples."""
        for size in (1, 2, 9, 18):
            for count in (10, 25):
                first = self.paired_owners(count=count, size=size, group=0, groups=2)
                second = self.paired_owners(count=count, size=size, group=1, groups=2)
                assert count == len(first) == len(second)
                assert set(range(size)) == set(first + second)
                if 1 < size:
                    assert set(first).isdisjoint(second)
        assert [0, 1, 2, 3, 4, 5, 6, 7, 8, 0] == self.paired_owners(
            count=10,
            size=18,
            groups=2,
        )

    def evaluate_pairs(
        self,
        jobs,  # ordered settings with a fixed warm-up and point list
        owners,  # original rank of each point, once per job
        mpi_comm,  # MPI communicator or None
    ):
        """Return complete ordered measurements on rank zero, and None elsewhere.

        evaluate_row_jobs groups the rows of each job by their owner rank;
        each group starts with the warm-up point of the job, then runs its rows
        in order. Rank 0 puts the rows back in their original order.

        Arguments:
          jobs     = evaluate() keyword dicts with 'rows', 'warmup' and 'target'.
          owners   = one list per job: the rank of each row (paired_owners).
          mpi_comm = MPI communicator, or None.

        Returns:
          list of evaluate() results in job order on rank 0; None elsewhere.
        """
        from shared_test_units.w0wa_scoring import evaluate_row_jobs

        return evaluate_row_jobs(
            jobs=jobs,
            mpi_comm=mpi_comm,
            run_jobs=self.evaluate_all,
            row_owners=owners,
            root_only=True,
        )

    def run_retime(
        self,
        args,  # probe, optional LambdaCDM example, work and output directories
        mpi_comm,  # MPI communicator or None
    ):
        """Time paired LambdaCDM and w0wa predictions for selection on this machine.

        The first 11 focused points are used: point 0 warms each model up
        (untimed), points 1-10 are timed. Their LambdaCDM twins are the same points
        with the dark-energy coordinates at their LambdaCDM values
        (lcdm_twin_values).

        A point stays on one rank across the whole ladder, including its LambdaCDM
        twin, so a cost difference between candidates is not a difference
        between ranks. Each model on that rank gets the original untimed
        point. Only the measured rows enter the two ordered ten-by-two time
        arrays ([CosmoLike, CAMB] seconds) of each candidate.

        Arguments:
          args     = parsed options; reads probe ('shear', '3x2pt' or 'both'),
                     lcdm_example, work and output.
          mpi_comm = MPI communicator, or None.

        Returns:
          nothing.

        Raises:
          RuntimeError when OMP_NUM_THREADS is not the timing thread count;
          ValueError when the preflight receipt does not match
          (receipt_problem) or the measured times fail timing_problem.

        Side effects:
          writes the timing.json of each probe (paired_timing_path) on rank 0,
          through a temporary file renamed into place.
        """
        probes = tuple(self.PROBES) if args.probe == 'both' else (args.probe,)
        size = 1 if mpi_comm is None else mpi_comm.Get_size()
        jobs = []
        owners = []
        checks = []
        for group, probe in enumerate(probes):
            info, like = self.configuration(probe)
            from shared_test_units.common import require_timing_threads

            # Times compare only at one fixed thread count, TIMING_OMP_THREADS
            # (five, or every core of a smaller machine).
            require_timing_threads(threads=required_omp_threads())
            ladder, finer = self.candidates(
                probe=probe,
                info=info,
                like=like,
                lcdm_path=args.lcdm_example,
            )
            self.verify_lcdm_start(probe, args.lcdm_example)
            points = self.bank(probe, info)['focused']
            source = self.provenance(probe, info, ladder, finer)
            # times are measured only after the preflight passed for these
            # exact sources and settings
            receipt = args.output / probe / 'preflight' / 'runtime_preflight.json'
            problem = self.receipt_problem(receipt, source, ladder, finer)
            if problem is not None:
                raise ValueError(problem)
            path = self.paired_timing_path(probe=probe, work=args.work)
            work = args.work.resolve() / probe
            work.mkdir(parents=True, exist_ok=True)
            twin = self.lcdm_twin_values(probe, info, args.lcdm_example)
            # deepcopy makes independent copies, so the update below leaves
            # the w0wa points as they are
            lcdm = deepcopy(points[:11])
            for point in lcdm:
                point.update(twin)
            # the rank of each of the ten timed points, inside the block of
            # ranks of this probe; every job of the probe uses this list
            ranks = self.paired_owners(
                count=10,
                size=size,
                group=group,
                groups=len(probes),
            )
            checks.append((path, source, ladder, points, ranks))
            # two jobs per candidate: the w0wa points, then their LCDM twins
            for name, setting in ladder:
                for prefix, sample in (('timing_', points), ('timing_lcdm_', lcdm)):
                    jobs.append({
                        'probe': probe,
                        'setting': setting,
                        'rows': sample[1:11],
                        'warmup': sample[0],
                        'target': work / (prefix + name + '.npz'),
                    })
                    owners.append(ranks)

        measured = self.evaluate_pairs(
            jobs=jobs,
            owners=owners,
            mpi_comm=mpi_comm,
        )
        # only rank 0 receives the results and writes the files
        if measured is None:
            return
        # measured follows the order of jobs: per probe, per candidate, the
        # w0wa job then the LCDM job; index walks it two at a time
        index = 0
        for path, source, ladder, points, ranks in checks:
            timing = {
                'provenance': source,
                'mpi_ranks': size,
                'rank_by_point': ranks,
                'candidates': {},
            }
            for name, setting in ladder:
                timing['candidates'][name] = {
                    'settings_sha256': self.canonical(setting),
                    'timing_rows_sha256': self.canonical(points[1:11]),
                    'warmup_sha256': self.canonical(points[0]),
                    'component_order': ['CosmoLike', 'CAMB'],
                    'CAMB': json.loads(str(measured[index]['readback']))['CAMB'],
                    'lcdm_CAMB': json.loads(str(measured[index + 1]['readback']))['CAMB'],
                    'paired_seconds': measured[index]['costs'].tolist(),
                    'lcdm_paired_seconds': measured[index + 1]['costs'].tolist(),
                }
                index += 2
            problem = self.timing_problem(
                timing=timing,
                source=source,
                ladder=ladder,
                focused=points,
            )
            if problem is not None:
                raise ValueError(problem)
            # Write a temporary file, then rename it over timing.json: the
            # rename is one atomic step, so a reader never sees half a file.
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(timing, indent=2) + '\n')
            temporary.replace(path)

    def paired_timing_path(
        self,
        probe,  # shear or 3x2pt
        work,  # standalone directory of temporary evaluation files
    ):
        """Keep the timing handoff outside the records published from tests/.

        The times belong to the machine that measured them, so they stay out of
        tests/, whose records are published: in a run of run_end_to_end.sh
        (COCOA_TEST_RUN set) under <run>/w0wa_timings/, else under work.

        Arguments:
          probe = 'shear' or '3x2pt'.
          work  = folder of the temporary evaluation files (--work).

        Returns:
          the resolved Path <folder>/<probe>/timing.json.

        Raises:
          ValueError when that path lies inside tests/ or inside the tests/
          copy of the run.
        """
        run = os.environ.get('COCOA_TEST_RUN')
        folder = Path(work).resolve()
        if run:
            folder = Path(run).resolve() / 'w0wa_timings'
        path = (folder / probe / 'timing.json').resolve()
        if (path.is_relative_to(self.TESTS)
                or (run and path.is_relative_to(Path(run).resolve() / 'tests'))):
            raise ValueError('Choose --work outside tests/ for the local timing files.')
        return path

    def read_paired_timings(
        self,
        path,  # timing file written by --retime for this probe
        source,  # provenance of the check
        ladder,  # ordered (candidate name, controls) pairs
        focused,  # warm-up point followed by the ten changing timing points
        mpi_comm=None,  # optional communicator for the scoring step
    ):
        """Read the measured costs once and give the same decision inputs to all ranks.

        Rank 0 (or the single process) reads and checks the file
        (timing_problem); bcast then sends (costs, problem) to every rank, so
        all ranks make the same selection, and a read failure reaches all
        ranks before scoring.

        Arguments:
          path     = timing.json of this probe (paired_timing_path).
          source   = provenance() of the current computation.
          ladder   = (name, setting) pairs from candidates().
          focused  = the focused points: the warm-up, then the ten timed points.
          mpi_comm = MPI communicator, or None.

        Returns:
          (costs, None) when the file matches, with costs = {candidate name:
          timing entry}; else (None, the reason to repeat the measurement).
        """
        costs = None
        problem = None
        if mpi_comm is None or 0 == mpi_comm.Get_rank():
            try:
                timing = json.loads(path.read_text())
                problem = self.timing_problem(
                    timing=timing,
                    source=source,
                    ladder=ladder,
                    focused=focused,
                )
                if problem is None:
                    costs = timing['candidates']
            except (OSError, ValueError, TypeError, KeyError, AttributeError,
                    OverflowError) as error:
                problem = f'Cannot read paired times in {path} ({error}). Repeat --retime.'

        # bcast sends the same costs or failure to all ranks. A worker must never
        # continue on an independently selected setting.
        if mpi_comm is not None:
            return mpi_comm.bcast((costs, problem), root=0)
        return costs, problem

    def timing_problem(
        self,
        timing,  # single-rank measurement for the current run
        source,  # provenance of this computation
        ladder,  # candidate controls in the fixed selection order
        focused,  # points of the probe being scored
    ):
        """Require ten positive time pairs per model on the same points and settings.

        The record must have the computation identity of source, the timing
        thread count with one BLAS thread and, for every candidate, the
        current settings hash, the same warm-up and ten timed points, and ten
        positive [CosmoLike, CAMB] pairs for the w0wa rows and for the LCDM
        rows, in that component order.

        Arguments:
          timing  = the timing.json contents.
          source  = provenance() of the current computation.
          ladder  = (name, setting) pairs from candidates().
          focused = the focused points of the probe (warm-up first).

        Returns:
          None when everything matches, else the reason (text ending in
          "Repeat --retime.").
        """
        import numpy as np
        from shared_test_units.common import TIMING_OMP_THREADS

        measured = timing['provenance']
        if self.computation_identity(measured) != self.computation_identity(source):
            return 'Timing inputs differ. Repeat --retime.'
        if (str(measured['omp_threads']) != TIMING_OMP_THREADS
                or 1 != measured['blas_threads']):
            return 'Timing thread counts differ. Repeat --retime.'
        for name, setting in ladder:
            record = timing['candidates'].get(name)
            if record is None or self.canonical(setting) != record.get('settings_sha256'):
                return f'{name} needs timings for the current settings. Repeat --retime.'
            angular = setting['camb']['lAccuracyBoost']
            for key in ('CAMB', 'lcdm_CAMB'):
                if record.get(key, {}).get('lAccuracyBoost') != angular:
                    return f'{name} {key} timing lAccuracyBoost differs. Repeat --retime.'
            if (self.canonical(focused[0]) != record.get('warmup_sha256')
                    or self.canonical(focused[1:11]) != record.get('timing_rows_sha256')):
                return f'{name} used different timing points. Repeat --retime.'
            for key in ('paired_seconds', 'lcdm_paired_seconds'):
                # dtype.kind: 'f' float, 'i' signed and 'u' unsigned integer
                costs = np.asarray(record[key])
                if (costs.shape != (10, 2) or costs.dtype.kind not in 'fiu'
                        or not np.isfinite(costs).all() or (costs <= 0).any()):
                    return f'{name} needs ten positive pairs in {key}. Repeat --retime.'
            if record['component_order'] != ['CosmoLike', 'CAMB']:
                return f'{name} timing component order differs. Repeat --retime.'
        return None

    def affordable(
        self,
        scores,  # prediction distances by candidate
        timing,  # paired evaluation cost records
        ladder,  # ordered numerical candidates
    ):
        """Return the base and the later candidates that pass and cost little.

        Arguments:
          scores = focused prediction distances of every candidate.
          timing = recorded paired CosmoLike and CAMB seconds of every candidate.
          ladder = (name, setting) pairs in the fixed order of the script.

        The base is the first candidate that passes at every focused row. A later
        candidate qualifies when it also passes and adds, in CosmoLike time and in
        CAMB time each, under 10% of the base or under 0.01 s per evaluation. The
        ladder raises controls cumulatively, so each candidate is stricter than
        the base.

        Returns:
          (base, cheap): the base name and the qualifying later names, in ladder
          order.
        """
        import numpy as np
        passing = []
        for name, setting in ladder:
            if np.all(np.asarray(scores[name]) < self.LIMIT):
                passing.append(name)
        if not passing:
            failing = {}
            for name, setting in ladder:
                failing[name] = np.flatnonzero(np.asarray(scores[name]) >= self.LIMIT).tolist()
            raise ValueError(
                'No candidate passes every focused row (rows of focused_25_joint.txt); '
                f'failing rows per candidate: {failing}. Add a stricter candidate to '
                'candidates() or check the reference stability.')

        # Mean along axis 0 averages over points and retains one value per timing
        # component. Both components must meet the cost rule.
        base = passing[0]
        baseline = np.mean(timing[base]['paired_seconds'], axis=0)
        cheap = []
        for name in passing[1:]:
            incremental = np.mean(timing[name]['paired_seconds'], axis=0) - baseline
            if np.all((incremental < .1 * baseline) | (incremental < .01)):
                cheap.append(name)
        return base, cheap

    def test_local_paired_times(self, tmp_path):
        """Only matching points and two complete sets of measurements can select.

        A timing file of two candidates is read and passed to affordable(): an
        upgrade at no extra cost qualifies, one with 50% more CosmoLike time
        does not. Changing one field of the record (warm-up, timed points,
        settings, a missing LCDM row, a zero time) makes the reader ask for
        --retime.

        Arguments:
          tmp_path = pytest-provided setup: a fresh empty folder for this test.
        """
        from shared_test_units.common import TIMING_OMP_THREADS

        source = {
            'files': {},
            'prior_physics_sha256': 'physics',
            'candidates': 'candidates',
            'finer': 'reference',
            'omp_threads': int(TIMING_OMP_THREADS),
            'blas_threads': 1,
        }

        # Use the same ten rows for every candidate. Only the measured costs should
        # change the affordability decision.
        focused = [{'x': index} for index in range(11)]
        ladder = [('base', {'camb': {'lAccuracyBoost': 1.0}}),
                  ('higher', {'camb': {'lAccuracyBoost': CAMB_ANGULAR_POST}})]
        timing = {'provenance': source, 'candidates': {}}
        for name, setting in ladder:
            timing['candidates'][name] = {
                'settings_sha256': self.canonical(setting),
                'warmup_sha256': self.canonical(focused[0]),
                'timing_rows_sha256': self.canonical(focused[1:]),
                'component_order': ['CosmoLike', 'CAMB'],
                'CAMB': dict(setting['camb']),
                'lcdm_CAMB': dict(setting['camb']),
                'paired_seconds': [[1., 2.]] * 10,
                'lcdm_paired_seconds': [[1., 2.]] * 10,
            }
        path = tmp_path / 'timing.json'

        def read():
            """Exercise the same serial reader as the MPI root."""
            return self.read_paired_timings(
                path=path,
                source=source,
                ladder=ladder,
                focused=focused,
            )

        # An absent file cannot supply a baseline. A valid file permits a comparison
        # on the paired rows.
        assert read()[0] is None
        path.write_text(json.dumps(timing))
        costs, problem = read()
        assert problem is None
        scores = {'base': [0.15], 'higher': [0.01]}
        assert self.affordable(scores, costs, ladder) == ('base', ['higher'])
        timing['candidates']['higher']['paired_seconds'] = [[1.5, 2.]] * 10
        path.write_text(json.dumps(timing))
        costs, problem = read()
        assert problem is None
        assert self.affordable(scores, costs, ladder) == ('base', [])

        # Each trial corrupts one field on a fresh copy. A failure cannot be inherited
        # from the preceding trial.
        for field, value in (
            ('warmup_sha256', 'different'),
            ('timing_rows_sha256', 'different'),
            ('settings_sha256', 'different'),
            ('CAMB', {}),
            ('lcdm_CAMB', {'lAccuracyBoost': CAMB_ANGULAR_POST}),
            ('lcdm_paired_seconds', [[1., 1.]] * 9),
            ('paired_seconds', [[1., 0.]] * 10),
        ):
            broken = deepcopy(timing)
            broken['candidates']['base'][field] = value
            path.write_text(json.dumps(broken))
            costs, problem = read()
            assert costs is None and '--retime' in problem

    def median_gain(
        self,
        scores,  # prediction distances by candidate
        broad_scores,  # distances over the full prior
        base,  # baseline candidate name
        name,  # candidate name
    ):
        """Larger of the focused and broad median gains of one candidate.

        Arguments:
          scores       = focused prediction distances of every candidate.
          broad_scores = broad prediction distances of the base and the candidate.
          base         = name of the base candidate.
          name         = name of the candidate.

        Returns:
          The base's median prediction distance minus the candidate's, over the
          same rows, taking the larger of the focused and the broad value.
        """
        import numpy as np
        focused = np.median(scores[base]) - np.median(scores[name])
        broad = np.median(broad_scores[base]) - np.median(broad_scores[name])
        return float(max(focused, broad))
