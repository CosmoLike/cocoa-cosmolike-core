"""Shared w0wa accuracy selection, postprocessing and record stages."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from .w0wa_accuracy_core import W0waAccuracyCore


class W0waAccuracyDriver(W0waAccuracyCore):
    def select(self, scores, broad_scores, base, cheap):
        """Return the selected candidate by golden rule 1.

        Arguments:
          scores       = focused prediction distances of every candidate.
          broad_scores = broad prediction distances of the base and of every candidate in cheap.
          base         = name of the base candidate (see affordable).
          cheap        = affordable candidates, in ladder order (see affordable).

        Returns:
          The last candidate in cheap whose median gain reaches GAIN_LIMIT, or
          the base when none does. This script holds the example's only
          selection, and the ladder starts at the LCDM setting, so the base is
          the LCDM start whenever that setting passes; rule 1's shared budget
          equals the per-candidate cost test, and the selected setting already
          passed at every focused row.
        """
        selected = base
        for name in cheap:
            if self.GAIN_LIMIT <= self.median_gain(scores, broad_scores, base, name):
                selected = name
        return selected

    def postprocessing(self, probe, ladder, selected, points, broad_reference, broad_scores,
                       broad_costs, out, mpi_comm=None, prepared=None):
        """Choose the postprocessing setting: the first in ladder order below LIMIT.

        Under MPI, prepared maps filenames to broad results computed ahead
        of the walk. Only a requested setting can affect the verdict.
        Stop at the first setting that passes all broad points. Only distances
        determine the choice.

        Arguments:
          probe           = 'shear' or '3x2pt'.
          ladder          = (name, setting) pairs, cheapest first (candidates()).
          selected        = the MCMC setting chosen by select().
          points          = the focused and broad rows (bank()).
          broad_reference = the finer setting evaluated on the broad rows.

          broad_scores    = broad distances by name, filled in place.
          broad_costs     = the matching measured seconds, filled in place.
          out             = folder of the evaluation files.

          mpi_comm        = MPI communicator, or None for serial execution.
          prepared        = {archive name: evaluate() result} of the broad
                            evaluations run ahead of the walk, or None to
                            evaluate a missing candidate here.

        Returns:
          (name, warning). When no candidate passes, name has the smallest
          largest broad distance (the candidate whose worst broad row is the
          least bad; ties: smaller median, then earlier) and warning lists the
          rows still at or above LIMIT.
        """
        import numpy as np
        settings = dict(ladder)
        order = list(settings)
        order = order[order.index(selected):]
        for name in order:
            if name not in broad_scores:
                job = {
                    'probe': probe,
                    'setting': settings[name],
                    'rows': points['broad'],
                    'target': out / (name + '_broad.npz'),
                }
                if prepared is None:
                    result = self.evaluate_all_rows(jobs=[job], mpi_comm=mpi_comm)[0]
                else:
                    from shared_test_units.w0wa_jobs import prediction
                    result = prediction(prepared[job['target'].name])
                broad_scores[name] = self.distances(result, broad_reference)
                broad_costs[name] = result['costs']
            if np.all(broad_scores[name] < self.LIMIT):
                return name, ''
        # No candidate passes: the smallest largest broad distance. The pair
        # (largest, median) is compared as a whole, so the median only breaks a
        # tie; a strict < keeps the earlier candidate on a full tie.
        best = None
        for name in order:
            key = (float(np.max(broad_scores[name])), float(np.median(broad_scores[name])))
            if best is None or key < best_key:
                best = name
                best_key = key
        # list every failing broad row with its distance, as rule 1 asks
        failing = []
        for row in np.flatnonzero(broad_scores[best] >= self.LIMIT):
            failing.append(f'{int(row)}: {float(broad_scores[best][row]):.3g}')
        warning = (f'WARNING: no candidate brings every broad row below {self.LIMIT:g}; '
                   f'postprocessing uses {best} (smallest largest delta chi2), which still '
                   f'fails at '
                   f'broad rows (counted from 0, with delta chi2) {", ".join(failing)}')
        return best, warning

    def test_ladder_postprocessing_fallback(self):
        """The --run postprocessing walk: first passing candidate, else smallest largest."""
        import numpy as np
        ladder = [('base', {}), ('cap400', {}), ('camb2', {}), ('high', {})]
        # every candidate already scored, so the walk evaluates nothing
        scores = {'base': np.array([0.5, 0.01, 0.01]),
                  'cap400': np.array([0.3, 0.3, 0.3]),
                  'camb2': np.array([0.1, 0.1, 0.1]),
                  'high': np.array([0.0, 0.0, 0.0])}
        name, warning = self.postprocessing('3x2pt', ladder, 'cap400', {'broad': []}, None,
                                       scores, {}, None)
        assert 'camb2' == name and '' == warning
        # none passes: base has the smallest median but the larger largest
        # value; cap400 and camb2 share the largest value 0.3 and camb2 has the
        # smaller median; high comes later with the same pair as camb2
        scores['camb2'] = np.array([0.3, 0.05, 0.05])
        scores['high'] = np.array([0.3, 0.05, 0.05])
        name, warning = self.postprocessing('3x2pt', ladder, 'base', {'broad': []}, None,
                                       scores, {}, None)
        assert 'camb2' == name
        assert warning.startswith('WARNING') and 'smallest largest' in warning
        assert '0: 0.3' in warning

    def native_helpers(self):
        """Import the native integration grid and its ordering helpers.

        The unit test runs without cocoa_test_utils, which otherwise puts the
        cosmolike_core folder on sys.path; this function puts it there itself
        (once), as figure_helpers() does.

        Returns:
          the module shared_test_units.projection_suites, whose
          NATIVE_EXTENDED_CANDIDATES is the 20-setting grid of the native scan.
        """
        core = str(self.COCOA / 'external_modules/code/cosmolike_core')
        if core not in sys.path:
            sys.path.insert(0, core)
        from shared_test_units import projection_suites
        return projection_suites

    def post_rung(self, mcmc, changes):
        """Return the MCMC setting with some CosmoLike controls changed.

        The likelihood asks CAMB for k up to kmax_boltzmann x accuracyboost.
        kmax_boltzmann is set to the MCMC k range divided by the new
        accuracyboost, so a raised boost leaves the CAMB request, and what
        CAMB computes, the same as in the MCMC setting.

        Arguments:
          mcmc    = the MCMC setting {'likelihood': dict, 'camb': dict}.
          changes = {likelihood key: value} to apply.

        Returns:
          a new setting.

        Raises:
          ValueError when the new kmax_boltzmann does not give back the MCMC
          k range exactly.
        """
        setting = deepcopy(mcmc)
        setting['likelihood'].update(changes)
        k_range = mcmc['likelihood']['kmax_boltzmann'] * mcmc['likelihood']['accuracyboost']
        kmax = k_range / setting['likelihood']['accuracyboost']
        if kmax * setting['likelihood']['accuracyboost'] != k_range:
            raise ValueError(f'kmax_boltzmann {kmax} does not reproduce the MCMC k range')
        setting['likelihood']['kmax_boltzmann'] = kmax
        return setting

    def set_integration(self, setting, row):
        """Write one integration setting (level, m_ss, m_gs, m_gg) into a setting.

        The level is an integer and the multipliers are floats, as the yamls
        write them.

        Arguments:
          setting = {'likelihood': dict, 'camb': dict}; changed in place.
          row     = (level, m_ss, m_gs, m_gg) in the order of NATIVE_KEYS: the
                    integration level and the node multipliers of the shear,
                    galaxy-galaxy lensing and clustering rules.

        Returns:
          nothing.
        """
        keys = self.native_helpers().NATIVE_KEYS
        setting['likelihood'][keys[0]] = int(row[0])
        for index in range(1, len(keys)):
            setting['likelihood'][keys[index]] = float(row[index])

    def nonlimber_controls(self, cap):
        """Return the non-Limber controls of one cap with both early exits off.

        Arguments:
          cap = lmax_nonlimber, the largest multipole of the non-Limber projection.

        Returns:
          {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
           'nonlimber_tolerance_gs': 0.0}: a zero tolerance never takes the
          early exit.
        """
        return {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
                'nonlimber_tolerance_gs': 0.0}

    def selected_post_line(self, path):
        """Return {key: text value} of the "# selected postprocessing setting" line.

        The non-Limber settings scan and the radial-density scan write their
        choice as one line, "# selected postprocessing setting: key value,
        key value".

        Arguments:
          path = the record.

        Returns:
          {key: value as written}.

        Raises:
          ValueError when the record has no such line, or two.
        """
        prefix = '# selected postprocessing setting:'
        found = []
        for line in path.read_text().splitlines():
            if line.startswith(prefix):
                found.append(line[len(prefix):])
        if 1 != len(found):
            raise ValueError(f'{path}: expected one line "{prefix}", found {len(found)}; '
                             'run its scan again')
        values = {}
        for pair in found[0].split(','):
            words = pair.split()
            if 2 != len(words):
                raise ValueError(f'{path}: cannot read "{pair.strip()}" as "key value"')
            values[words[0]] = words[1]
        return values

    def lcdm_post_record_values(self, probe, records):
        """Read the keys the LCDM postprocessing records select.

          - the four integration keys: the selected row of the native
            integration selection (one choice for every likelihood);
          - 3x2pt only: lmax_nonlimber, nonlimber_tolerance_gg and
            nonlimber_tolerance_gs from the non-Limber settings scan, and
            nonlimber_accuracyboost from the radial-density scan. Cosmic
            shear has no non-Limber term, so its floor has no non-Limber key.

        Arguments:
          probe   = 'shear' or '3x2pt'.
          records = the three record paths, in the order of LCDM_POST_RECORDS (shear reads only the
                    first).

        Returns:
          {key: value}: the integration level and lmax_nonlimber as ints,
          every other value as a float.

        Raises:
          ValueError naming the record that is missing or cannot be read.
        """
        suites = self.native_helpers()
        records = [Path(record) for record in records]
        # shear reads only the native integration selection
        needed = records
        if 'shear' == probe:
            needed = records[:1]
        for record in needed:
            if not record.is_file():
                raise ValueError(f'The LCDM postprocessing record {record} is missing; '
                                 'the w0wa floor is read from it')
        # Step 1: the integration keys, from the table row with selected = 1.
        # The column names are the '#' line that starts with the first key.
        columns = None
        selected = []
        for line in records[0].read_text().splitlines():
            if line.startswith('# ' + suites.NATIVE_KEYS[0] + ' '):
                columns = line[2:].split()
            elif line.strip() and not line.startswith('#'):
                selected.append(line.split())
        if columns is None or 'selected' not in columns:
            raise ValueError(f'{records[0]}: no column line with "selected"; run the '
                             'native integration selection again')
        rows = []
        for words in selected:
            if len(columns) != len(words):
                raise ValueError(f'{records[0]}: a row has {len(words)} columns, the '
                                 f'header {len(columns)}')
            if '1' == words[columns.index('selected')]:
                rows.append(words)
        if 1 != len(rows):
            raise ValueError(f'{records[0]}: expected one row with selected = 1, found '
                             f'{len(rows)}')
        floor = {}
        for key in suites.NATIVE_KEYS:
            if key not in columns:
                raise ValueError(f'{records[0]}: the table has no column {key}')
            floor[key] = float(rows[0][columns.index(key)])
        floor[suites.NATIVE_KEYS[0]] = abs(int(floor[suites.NATIVE_KEYS[0]]))
        # Step 2 (3x2pt): the non-Limber keys of the two scans
        if '3x2pt' == probe:
            nonlimber = self.selected_post_line(records[1])
            nonlimber.update(self.selected_post_line(records[2]))
            for key in ('lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                        'nonlimber_accuracyboost'):
                if key not in nonlimber:
                    raise ValueError(f'{records[1]} and {records[2]} select no {key}')
                floor[key] = float(nonlimber[key])
            floor['lmax_nonlimber'] = int(floor['lmax_nonlimber'])
        return floor

    def lcdm_post_floor(self, probe, path=None, records=None):
        """Read the LCDM postprocessing setting, the floor of the w0wa scan.

        The values come from the committed records of LCDM_POST_RECORDS (the
        copy of a run_end_to_end.sh run first, test_input), never from this
        file (lcdm_post_record_values). Every other CosmoLike key of
        NATIVE_NUMERICAL keeps its value of the LCDM example
        (verify_lcdm_start): the LCDM postprocessing setting changes only the
        keys of the records.

        Arguments:
          probe   = 'shear' or '3x2pt'.
          path    = the --lcdm-example yaml, or None (lcdm_example()).
          records = the three record paths, or None (LCDM_POST_RECORDS).

        Returns:
          {key: value}: the integration level, lmax_nonlimber, lmax and
          pk_z_refinement as ints, every other value as a float.

        Raises:
          ValueError naming the record that is missing or cannot be read.
        """
        if records is None:
            records = []
            for relative in self.LCDM_POST_RECORDS:
                records.append(self.test_input(relative))
        floor = self.lcdm_post_record_values(probe, records)
        # every other key at its LCDM example value (shear: no non-Limber key)
        example = self.verify_lcdm_start(probe, path)['native']
        for key in self.NATIVE_NUMERICAL:
            if key in floor or key not in example:
                continue
            if 'shear' == probe and 'nonlimber' in key:
                continue
            floor[key] = float(example[key])
            if key in ('lmax', 'pk_z_refinement'):
                floor[key] = int(example[key])
        return floor

    def lcdm_floor_problems(self, likelihood, floor):
        """List the keys in which a setting is looser than the LCDM floor.

        A larger value is stricter, except for the two early-exit tolerances,
        where a smaller value is stricter (0, the exit off, is the strictest).
        The integration level is compared as an absolute value, as cosmo2D.c
        reads it. kmax_boltzmann is compared as the k range asked of CAMB,
        kmax_boltzmann x accuracyboost: the scan lowers kmax_boltzmann where it
        raises accuracyboost and keeps that range (post_rung).

        Arguments:
          likelihood = the likelihood block of one setting.
          floor      = lcdm_post_floor().

        Returns:
          list of 'key value (floor value)', empty when the setting is at least
          as strict as the floor in every key.
        """
        problems = []
        for key in floor:
            value = float(likelihood[key])
            limit = float(floor[key])
            if 'integration_accuracy' == key:
                value = abs(value)
            if 'kmax_boltzmann' == key:
                value = value * float(likelihood['accuracyboost'])
                limit = limit * float(floor['accuracyboost'])
            loose = value < limit
            if key.startswith('nonlimber_tolerance'):
                loose = value > limit
            if loose:
                problems.append(f'{key} {likelihood[key]} (floor {floor[key]})')
        return problems

    def cosmolike_post_settings(self, info, like, probe, finer):
        """Build the settings of the CosmoLike postprocessing scan.

        Every setting starts from the MCMC setting of the w0wa example, with CAMB
        the same in every row: the 20 grid rows of the native scan, the rungs
        (accuracyboost 2, the boosts and lmax of finer, then "all three"),
        "all three" with each grid row, and for 3x2pt the non-Limber caps of
        POST_NONLIMBER_CAPS alone and combined.

        The reference raises every CosmoLike control to finer with
        NATIVE_REFERENCE; the finer reference uses NATIVE_FINER (stability
        report only).

        Arguments:
          info  = Cobaya input from configuration().
          like  = likelihood name from configuration().
          probe = 'shear' or '3x2pt'.
          finer = the finer setting of the w0wa ladder (candidates()).

        Returns:
          dict with 'keys', 'grid', 'candidates', 'rungs', 'three', 'combined',
          'caps', 'nonlimber', 'nonlimber_combined', 'mcmc', 'reference',
          'finer_reference' and 'floor' (the MCMC integration controls).
        """
        suites = self.native_helpers()
        keys = suites.NATIVE_KEYS
        mcmc = {'likelihood': deepcopy(info['likelihood'][like]),
                'camb': deepcopy(info['theory']['camb']['extra_args'])}
        raised = {}
        for key in self.NATIVE_NUMERICAL:
            raised[key] = finer['likelihood'][key]
        # 3x2pt: the non-Limber caps of the scan (none below the MCMC cap) and
        # the reference cap, the largest, both with the early exits off
        caps = []
        if '3x2pt' == probe:
            for cap in self.POST_NONLIMBER_CAPS:
                if cap >= mcmc['likelihood']['lmax_nonlimber']:
                    caps.append(cap)
            raised.update(self.nonlimber_controls(max(self.POST_NONLIMBER_CAPS)))
        settings = {}
        for label, row in [('reference', self.NATIVE_REFERENCE), ('finer_reference', self.NATIVE_FINER)]:
            setting = self.post_rung(mcmc, raised)
            # a reference never loosens a control of the candidates: a larger
            # value is stricter, except for the early-exit tolerances
            for key in ('lmax', 'accuracyboost', 'internal_accuracyboost',
                        'nonlimber_accuracyboost', 'pk_z_refinement', 'nonlimber_zmax',
                        'lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs'):
                value = setting['likelihood'][key]
                loose = value > mcmc['likelihood'][key]
                if not key.startswith('nonlimber_tolerance'):
                    loose = value < mcmc['likelihood'][key]
                if loose:
                    raise ValueError(f'{label}: {key} = {value} is looser than the MCMC value '
                                     f'{mcmc["likelihood"][key]}; raise it in finer')
            self.set_integration(setting, row)
            settings[label] = setting
        grid = []
        candidates = []
        for row in suites.NATIVE_EXTENDED_CANDIDATES:
            grid.append(tuple(row))
            setting = deepcopy(mcmc)
            self.set_integration(setting, row)
            candidates.append(setting)
        # the single-control rungs, then the three controls of finer together;
        # a label lists the changed controls as key=value joined by '+'
        three = {}
        for key in ('accuracyboost', 'internal_accuracyboost', 'lmax'):
            three[key] = finer['likelihood'][key]
        rungs = []
        for changes in [{'accuracyboost': 2},
                        {'accuracyboost': three['accuracyboost']},
                        {'internal_accuracyboost': three['internal_accuracyboost']},
                        {'lmax': three['lmax']},
                        three]:
            label = '+'.join(f'{key}={value}' for key, value in changes.items())
            rungs.append((label, self.post_rung(mcmc, changes)))
        # "all three" with every grid setting, in the grid row order
        combined = []
        for row in grid:
            setting = self.post_rung(mcmc, three)
            self.set_integration(setting, row)
            combined.append(('all three + ' + suites._native_setting_text(setting=row),
                             setting))
        # 3x2pt: each non-Limber cap alone, then with "all three" on every grid
        # setting, cap by cap
        nonlimber = []
        nonlimber_combined = []
        for cap in caps:
            nonlimber.append((f'non-Limber {cap}', self.post_rung(mcmc, self.nonlimber_controls(cap))))
        for cap in caps:
            changes = dict(three)
            changes.update(self.nonlimber_controls(cap))
            for row in grid:
                setting = self.post_rung(mcmc, changes)
                self.set_integration(setting, row)
                nonlimber_combined.append(
                    (f'all three + non-Limber {cap} + '
                     + suites._native_setting_text(setting=row), setting))
        # no row is stricter than the reference it is scored against: a larger
        # value is stricter, except for the early-exit tolerances
        for label, setting in rungs + combined + nonlimber + nonlimber_combined:
            for key in ('lmax', 'accuracyboost', 'internal_accuracyboost',
                        'nonlimber_accuracyboost', 'pk_z_refinement', 'nonlimber_zmax',
                        'lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs'):
                value = setting['likelihood'][key]
                limit = settings['reference']['likelihood'][key]
                strict = value < limit
                if not key.startswith('nonlimber_tolerance'):
                    strict = value > limit
                if strict:
                    raise ValueError(f'row {label}: {key} = {value} is stricter than the '
                                     f'reference value {limit}; raise it in finer')
        floor = [abs(int(mcmc['likelihood'][keys[0]]))]
        for key in keys[1:]:
            floor.append(float(mcmc['likelihood'][key]))
        return {'keys': list(keys), 'grid': grid, 'candidates': candidates,
                'rungs': rungs, 'three': three, 'combined': combined, 'caps': caps,
                'nonlimber': nonlimber, 'nonlimber_combined': nonlimber_combined,
                'mcmc': mcmc,
                'reference': settings['reference'],
                'finer_reference': settings['finer_reference'], 'floor': tuple(floor)}

    def cosmolike_post_choice(self, scores, grid, floor, groups=(), strict=None):
        """Choose the CosmoLike postprocessing setting from the broad distances.

        A row is eligible when no integration control is below the MCMC floor
        and, with strict, it is at least as strict as the LCDM postprocessing
        setting. The rows are walked in a fixed node order (grid first, then each
        group) and the first eligible row below LIMIT at every broad row is
        chosen; otherwise the eligible row with the smallest largest distance,
        with a warning. Timings never enter.

        Arguments:
          scores = array (rows, broad rows) of delta chi2, grid rows first.
          grid   = list of (level, m_ss, m_gs, m_gg), one per grid row.
          floor  = the MCMC integration controls in the same order.
          groups = list of (name, rows, node_order) of the other row groups.
          strict = one bool per row (lcdm_floor_problems), or None.

        Returns:
          (order, eligible, passes, chosen, warning).

        Raises:
          ValueError when no row reaches the floor or the shapes differ.
        """
        import numpy as np
        suites = self.native_helpers()
        scores = np.asarray(scores)
        count = len(grid)
        for _, rows, _ in groups:
            count += len(rows)
        if scores.ndim != 2 or scores.shape[0] != count:
            raise ValueError('Require one row of distances per grid row and per group row')
        if strict is None:
            strict = [True] * count
        if len(strict) != count:
            raise ValueError(f'Require one strict flag per row: {len(strict)} flags for '
                             f'{count} rows')
        order = suites._native_selection_order(candidates=grid)
        labels = []
        integrations = []
        for row in grid:
            labels.append(suites._native_setting_text(setting=row))
            integrations.append(row)
        for _, rows, node_order in groups:
            start = len(labels)
            for label, row in rows:
                labels.append(label)
                integrations.append(row)
            walk = range(len(rows))
            if node_order:
                walk = suites._native_selection_order(candidates=[row for _, row in rows])
            for index in walk:
                order.append(start + index)
        eligible = []
        passes = []
        for row in range(len(labels)):
            at_floor = bool(suites._native_at_least_floor(setting=integrations[row],
                                                          floor=floor))
            eligible.append(at_floor and bool(strict[row]))
            passes.append(eligible[row] and bool(np.all(scores[row] < self.LIMIT)))
        if not any(eligible):
            raise ValueError(f'No row reaches the MCMC floor {floor} and the LCDM '
                             'postprocessing floor')
        for row in order:
            if passes[row]:
                return order, eligible, passes, row, ''
        # (largest, median) of each row, compared as a pair: the median only
        # breaks a tie of the largest values; a strict < keeps the earlier row
        chosen = None
        for row in order:
            key = (float(np.max(scores[row])), float(np.median(scores[row])))
            if eligible[row] and (chosen is None or key < best):
                chosen = row
                best = key
        failing = []
        for column in np.flatnonzero(scores[chosen] >= self.LIMIT):
            failing.append(f'{int(column)}: {float(scores[chosen][column]):.3g}')
        tried = f'the {len(grid)} integration settings of the grid'
        for name, rows, _ in groups:
            tried += f', {name} ({len(rows)} rows)'
        warning = (f'WARNING: no row tried ({tried}) brings every broad row below '
                   f'{self.LIMIT:g}; postprocessing uses {labels[chosen]} (smallest largest '
                   f'delta chi2), '
                   f'which still fails at broad rows (counted from 0, with delta chi2) '
                   f'{", ".join(failing)}; a control outside the rows tried limits them')
        return order, eligible, passes, chosen, warning

    def cosmolike_post_rows(self, scan):
        """Return the rows of the CosmoLike postprocessing scan in the row order.

        The row order is the grid rows, then the rungs, the combined rows, the
        non-Limber caps alone and the non-Limber combined rows cap by cap; the
        record blocks 'candidates', 'rungs', 'combined', 'nonlimber' and
        'nonlimber_combined' hold the rows in this order.

        Arguments:
          scan = cosmolike_post_settings().

        Returns:
          {'names': evaluation file per row, 'settings': setting per row,
           'labels': label per row, 'integrations': (level, m_ss, m_gs, m_gg)
           per row, 'row_keys': record block per row, 'groups': the groups of
           cosmolike_post_choice}.
        """
        keys = scan['keys']
        # the grid rows, then the groups after the grid in the walk order:
        # (record key, name in the warning, rows, node order); the non-Limber
        # combined rows form one group per cap, in cap order
        walk = [('rungs', 'the single controls', scan['rungs'], False),
                ('combined', 'all three + a grid setting', scan['combined'], True),
                ('nonlimber', 'the non-Limber caps', scan['nonlimber'], False)]
        size = len(scan['grid'])
        for index, cap in enumerate(scan['caps']):
            walk.append(('nonlimber_combined',
                         f'all three + non-Limber {cap} + a grid setting',
                         scan['nonlimber_combined'][index * size:(index + 1) * size], True))
        # one evaluation file, setting, label, integration setting and record
        # key per row, in the row order
        names = []
        settings = []
        labels = []
        integrations = []
        row_keys = []
        for row in range(size):
            names.append(f'candidate_{row:02d}.npz')
            settings.append(scan['candidates'][row])
            labels.append(self.native_helpers()._native_setting_text(setting=scan['grid'][row]))
            integrations.append(scan['grid'][row])
            row_keys.append('candidates')
        groups = []
        for record_key, name, group_rows, node_order in walk:
            entries = []
            for label, setting in group_rows:
                names.append(f'{record_key}_{len(names):03d}.npz')
                settings.append(setting)
                labels.append(label)
                integrations.append(tuple(setting['likelihood'][key] for key in keys))
                row_keys.append(record_key)
                entries.append((label, integrations[-1]))
            if entries:
                groups.append((name, entries, node_order))
        return {'names': names, 'settings': settings, 'labels': labels,
                'integrations': integrations, 'row_keys': row_keys, 'groups': groups}

    def cosmolike_post_pick(self, scan, layout, scores):
        """Apply the eligibility rules and the walk to the distances of every row.

        A row is eligible when it reaches the MCMC floor (scan['floor']) and is
        at least as strict as the LCDM postprocessing setting in every key
        (scan['lcdm_floor'], lcdm_floor_problems), so the w0wa choice also
        serves LCDM chains.

        Arguments:
          scan   = cosmolike_post_settings() with 'lcdm_floor'.
          layout = cosmolike_post_rows(scan).
          scores = array (rows, broad rows) of delta chi2 in the row order.

        Returns:
          (order, eligible, passes, chosen, warning) of cosmolike_post_choice.
        """
        strict = []
        for setting in layout['settings']:
            problems = self.lcdm_floor_problems(setting['likelihood'], scan['lcdm_floor'])
            strict.append(not problems)
        return self.cosmolike_post_choice(scores, scan['grid'], scan['floor'], layout['groups'],
                                     strict=strict)

    def cosmolike_post_reselect(self, probe, scan, rows, path):
        """Pick the postprocessing row again from the distances of a stored scan.

        No model runs. The stored distances are reused only when the record holds
        the same scan (probe, settings, references, caps, floor, points and rows);
        the current rules then choose again (cosmolike_post_pick).

        Arguments:
          probe = 'shear' or '3x2pt'.
          scan  = cosmolike_post_settings() with 'lcdm_floor'.
          rows  = the broad points (bank()['broad']).
          path  = the stored cosmolike_postprocessing.json.

        Returns:
          the record with the new flags, choice, 'lcdm_floor' and 'reselected'
          (the sha256 of the stored record).

        Raises:
          ValueError when the record is missing or holds another scan.
        """
        import numpy as np
        if not path.is_file():
            raise ValueError(f'{path} is missing; run --cosmolike-postprocessing without '
                             '--reselect')
        source = self.digest(path)
        record = json.loads(path.read_text())
        layout = self.cosmolike_post_rows(scan)
        # Step 1: the record must hold the current scan
        problems = []
        if probe != record['probe']:
            problems.append(f'probe {record["probe"]}')
        for key, current in [('keys', scan['keys']),
                             ('mcmc_controls', scan['mcmc']),
                             ('reference_controls', scan['reference']),
                             ('finer_controls', scan['finer_reference']),
                             ('three', scan['three']),
                             ('caps', scan['caps']),
                             ('floor', list(scan['floor'])),
                             ('points', rows)]:
            if self.canonical(record[key]) != self.canonical(current):
                problems.append(key)
        stored = list(record['candidates'])
        for block in ('rungs', 'combined', 'nonlimber', 'nonlimber_combined'):
            stored += record[block]
        if len(stored) != len(layout['settings']):
            problems.append(f'{len(stored)} rows for {len(layout["settings"])}')
        else:
            for index in range(len(stored)):
                label = stored[index].get('control', layout['labels'][index])
                integration = [float(value) for value in stored[index]['integration']]
                current = [float(value) for value in layout['integrations'][index]]
                if label != layout['labels'][index] or integration != current:
                    problems.append(f'row {index} ({label})')
                elif len(rows) != len(stored[index]['delta_chi2']):
                    problems.append(f'row {index}: {len(stored[index]["delta_chi2"])} '
                                    f'distances for {len(rows)} broad points')
                elif ('cap' in stored[index] and stored[index]['cap']
                      != layout['settings'][index]['likelihood']['lmax_nonlimber']):
                    problems.append(f'row {index}: cap {stored[index]["cap"]}')
            # the full setting of the stored choice, the one row whose setting
            # the record holds
            chosen = layout['settings'][record['post']]
            if self.canonical(record['post_controls']) != self.canonical(chosen):
                problems.append(f'post_controls of row {record["post"]}')
        if self.LIMIT != record['threshold']:
            problems.append(f'threshold {record["threshold"]}')
        if problems:
            raise ValueError(f'{path} holds another scan ({", ".join(problems)}); run '
                             '--cosmolike-postprocessing without --reselect')
        # Step 2: the current rules on the stored distances
        scores = []
        for row in stored:
            scores.append(row['delta_chi2'])
        scores = np.asarray(scores)
        order, eligible, passes, chosen, warning = self.cosmolike_post_pick(scan, layout, scores)
        for index in range(len(stored)):
            stored[index]['eligible'] = eligible[index]
            stored[index]['passes'] = passes[index]
        record.update({'order': order, 'lcdm_floor': scan['lcdm_floor'],
                       'post': chosen, 'post_label': layout['labels'][chosen],
                       'post_integration': stored[chosen]['integration'],
                       'post_controls': layout['settings'][chosen],
                       'post_warning': warning,
                       'reselected': {'from_sha256': source}})
        return record

    def cosmolike_post_scan(self, probe, like, scan, rows, store, work, mpi_comm=None, root=True,
                            old_rows=None):
        """Evaluate the CosmoLike postprocessing scan at the broad rows.

        The two references come from the reference store when their key matches,
        otherwise rank 0 writes them; every row of scan runs in one batch.

        Arguments:
          probe    = 'shear' or '3x2pt'.
          like     = likelihood name, from configuration().
          scan     = cosmolike_post_settings() with 'lcdm_floor'.
          rows     = the broad points (bank()['broad']).
          store    = the store context (reference_store.open_store).
          old_rows = the broad points of an older bank (--reuse-rows-from), or None.

          mpi_comm = MPI communicator, or None for serial execution.
          root     = True on MPI rank 0 (the only rank that prints and writes).

          work     = folder of the evaluation files.

        Returns:
          the record (see main): per-row distances and times, the choice of
          cosmolike_post_choice and the reference stability.
        """
        import numpy as np
        from shared_test_units import reference_store
        physics = self.provenance_support(probe)
        keys = scan['keys']
        references = {}
        from shared_test_units import w0wa_jobs
        jobs = []
        for label, setting in [('post_reference', scan['reference']),
                               ('post_finer', scan['finer_reference'])]:
            key = reference_store.reference_key(
                context=store,
                name=f'test_w0wa_accuracy/{probe}/{like}/{label}',
                setting=setting,
                points=rows,
                physics_sha256=physics,
            )
            entry = reference_store.lookup(context=store, key=key)
            references[label] = {'key': key, 'entry': entry, 'measured': None,
                                 'setting': setting}
        # A reference missing from this run's store may come from an earlier
        # successful test run (marked 'previous' and checked later against the
        # precision and mask of this run); rank 0 looks, every rank gets the plan.
        references = w0wa_jobs.previous_references(
            references=references,
            store=store,
            step=f'w0wa_cosmolike_post_{probe}',
            comm=mpi_comm,
        )
        reuse = []
        for label, current in references.items():
            setting = current['setting']
            key = current['key']
            entry = current['entry']
            if root:
                print(f'reference {label} (broad rows): {key["reason"]}', flush=True)
            if entry is None and old_rows is not None:
                # A fully reusable bank needs a candidate's live precision.
                reuse.append(label)
            elif entry is None:
                jobs.append({'probe': probe, 'setting': setting, 'rows': rows,
                             'target': work / (label + '.npz')})
        # one evaluation file, setting, label, integration setting and record
        # key per row, in the row order
        layout = self.cosmolike_post_rows(scan)
        size = len(scan['grid'])
        names = layout['names']
        settings = layout['settings']
        labels = layout['labels']
        integrations = layout['integrations']
        row_keys = layout['row_keys']
        for index in range(len(names)):
            jobs.append({'probe': probe, 'setting': settings[index], 'rows': rows,
                         'target': work / names[index]})
        # evaluate_pool runs the most expensive jobs first; post=True puts the
        # rows that differ only in their integration multipliers on one rank,
        # where one CAMB output serves all of them (the 'trials' of worker()).
        measured = w0wa_jobs.evaluate_pool(
            jobs=jobs,
            comm=mpi_comm,
            cost=self._row_cost,
            evaluate=self.evaluate_all,
            root_only=True,
            post=True,
        )
        if reuse:
            # Only rank zero holds the full result list. All ranks need
            # the same data metric to validate the old rows and agree on
            # which missing references to compute.
            anchor = None
            if root:
                first = measured[len(jobs) - len(names)]
                anchor = {'precision': first['precision'], 'mask': first['mask']}
            if mpi_comm is not None:
                anchor = mpi_comm.bcast(anchor, root=0)
            for label in reuse:
                current = references[label]
                current['measured'] = self.reused_reference(
                    probe, like, label, current['setting'], rows, old_rows,
                    store, work, mpi_comm, root, anchor=anchor,
                )
        # Compare the saved mask and precision with the live likelihood.
        # All ranks participate in a replacement if the earlier data differ.
        retry = []
        if root:
            # the first grid row: the row jobs follow the reference jobs
            first = measured[len(jobs) - len(names)]
            for label, current in references.items():
                if not w0wa_jobs.previous_matches(reference=current, anchor=first):
                    retry.append({'probe': probe, 'setting': current['setting'],
                                  'rows': rows, 'target': work / (label + '.npz')})
        if mpi_comm is not None:
            retry = mpi_comm.bcast(retry, root=0)
        if retry:
            more = self.evaluate_all_rows(retry, mpi_comm, root_only=True)
            if root:
                jobs.extend(retry)
                measured.extend(more)
        if not root:
            return None
        # output file name -> result, so each reference finds its job
        results = {}
        for index in range(len(jobs)):
            results[jobs[index]['target'].name] = measured[index]
        # the first grid row lends a stored reference its precision and mask
        anchor = results[names[0]]
        for label in ('post_reference', 'post_finer'):
            if references[label]['measured'] is None:
                references[label]['measured'] = results.get(label + '.npz')
        reference = self.reference_result(references['post_reference'],
                                     references['post_reference']['measured'], anchor, store,
                                     root)
        refined = self.reference_result(references['post_finer'],
                                   references['post_finer']['measured'], anchor, store, root)
        stability = self.distances(reference, refined)
        scores = []
        seconds = []
        for name in names:
            scores.append(self.distances(results[name], reference))
            # column 0 of costs is the CosmoLike time of each row
            seconds.append(float(np.mean(results[name]['costs'][:, 0])))
        scores = np.asarray(scores)
        order, eligible, passes, chosen, warning = self.cosmolike_post_pick(scan, layout, scores)
        table = []
        for row in range(len(scores)):
            entry = {'integration': list(integrations[row]),
                     'max_delta_chi2': float(np.max(scores[row])),
                     'median_delta_chi2': float(np.median(scores[row])),
                     'failures': int(np.count_nonzero(scores[row] >= self.LIMIT)),
                     'cosmolike_seconds': seconds[row],
                     'eligible': eligible[row], 'passes': passes[row],
                     'delta_chi2': scores[row].tolist()}
            if row >= size:
                entry['control'] = labels[row]
            if row_keys[row].startswith('nonlimber'):
                entry['cap'] = settings[row]['likelihood']['lmax_nonlimber']
            table.append(entry)
        record = {'probe': probe, 'keys': keys, 'threshold': self.LIMIT,
                  'points': rows, 'floor': list(scan['floor']),
                  'lcdm_floor': scan['lcdm_floor'], 'order': order}
        # the rows of each record key, in the row order
        for record_key in ('candidates', 'rungs', 'combined', 'nonlimber',
                           'nonlimber_combined'):
            record[record_key] = []
            for row in range(len(table)):
                if record_key == row_keys[row]:
                    record[record_key].append(table[row])
        record.update({'three': scan['three'], 'caps': scan['caps'],
                       'post': chosen, 'post_label': labels[chosen],
                       'post_integration': table[chosen]['integration'],
                       'post_controls': settings[chosen], 'post_warning': warning,
                       'mcmc_controls': scan['mcmc'], 'reference_controls': scan['reference'],
                       'finer_controls': scan['finer_reference'],
                       'reference_integration': list(self.NATIVE_REFERENCE),
                       'finer_integration': list(self.NATIVE_FINER),
                       'reference_stability': stability.tolist(),
                       'omp_threads': int(os.environ['OMP_NUM_THREADS']),
                       'reference_store': store['used']})
        return record

    def cosmolike_post_lines(self, record):
        """Return the text record of the CosmoLike postprocessing scan.

        Arguments:
          record = the record of cosmolike_post_scan().

        Returns:
          list of lines: '#' header lines (what was compared, the reference
          and its stability, the store entries, the order, the floor and the
          rule), one table row per grid row in the native row order, then one
          block per group (rungs, combined rows and, for 3x2pt, the non-Limber
          rows alone and combined), and the choice with its warning.
        """
        import numpy as np
        from shared_test_units import reference_store
        suites = self.native_helpers()
        keys = record['keys']
        # text(setting=row) writes an integration setting as '(0,4,1,1)'
        text = suites._native_setting_text

        def changed(setting):
            """Return 'key value, ...' for every control that differs from the MCMC setting.

            Arguments:
              setting = {'likelihood': dict, 'camb': dict}.

            Returns:
              the differing controls as one comma-separated string.
            """
            words = []
            for block in ('likelihood', 'camb'):
                for key in sorted(setting[block]):
                    if setting[block][key] != record['mcmc_controls'][block].get(key):
                        words.append(f'{key} {setting[block][key]}')
            return ', '.join(words)

        def numbers(row):
            """Return the record columns after the controls, shared by every block.

            Arguments:
              row = one table entry of the record.

            Returns:
              six strings: maximum and median delta chi2, number of failing
              broad points, CosmoLike seconds, eligible (0/1), passes (0/1).
            """
            return [f'{row["max_delta_chi2"]:.6g}', f'{row["median_delta_chi2"]:.6g}',
                    str(row['failures']), f'{row["cosmolike_seconds"]:.6g}',
                    str(int(row['eligible'])), str(int(row['passes']))]

        stability = np.asarray(record['reference_stability'])
        # the k range asked of CAMB, the same in every row (post_rung keeps it)
        k_range = (record['mcmc_controls']['likelihood']['kmax_boltzmann']
                   * record['mcmc_controls']['likelihood']['accuracyboost'])
        limit = f'{record["threshold"]:g}'
        three = ', '.join(f'{key} {value}' for key, value in record['three'].items())
        # header: what was compared, the reference and its stability
        lines = [
            f'# {self.PROJECT.name} w0wa CosmoLike postprocessing scan, {record["probe"]}: the '
            'native integration grid, single-control rungs, the grid combined with '
            'the raised controls and, for 3x2pt, the non-Limber caps alone and combined, '
            f'at the {len(record["points"])} broad w0wa points, scored against the '
            'reference',
            f'# reference: {changed(record["reference_controls"])}; every other control '
            'and CAMB at the MCMC setting of the w0wa example (in every row too)',
            '# the k range asked of CAMB, kmax_boltzmann x accuracyboost, is '
            f'{k_range:g} in every row and in both references (kmax_boltzmann is '
            'lowered where accuracyboost is raised), so CAMB computes the same in all',
            '# reference stability (report only, no limit): the reference against '
            f'{text(setting=record["finer_integration"])}: maximum delta chi2 '
            f'{float(np.max(stability)):.6g}, median {float(np.median(stability)):.6g}',
            '# reference stability per broad row: '
            + ' '.join(f'{value:.6g}' for value in stability),
        ]
        # one '#' line per store entry used (reused or written)
        for line in reference_store.usage_lines(context={'used': record['reference_store']}):
            lines.append('# ' + line)
        if 'reselected' in record:
            source = record['reselected']['from_sha256']
            lines.append('# choice reselected (--reselect, no model evaluated) from the '
                         'stored distances of cosmolike_postprocessing.json (sha256 '
                         f'{source}) with the current eligibility rules; distances, '
                         'times and references are those of that run')
        # every row in the row order of cosmolike_post_rows; record['order']
        # and record['post'] are indices into this list
        blocks = ('rungs', 'combined', 'nonlimber', 'nonlimber_combined')
        rows = list(record['candidates'])
        for block in blocks:
            rows += record[block]
        labels = []
        for row in rows:
            labels.append(row.get('control', text(setting=row['integration'])))
        # the walk order, the floors and the rule, then the grid table
        lines += [
            '# selection order: the grid rows with the fewest galaxy-rule then shear-rule '
            'Gauss-Legendre nodes first, then the rungs, then the combined rows in the '
            'grid order, then (3x2pt) the non-Limber caps in ascending order, then '
            'the non-Limber combined rows cap by cap in the grid order: '
            + ' | '.join(labels[row] for row in record['order']),
            f'# MCMC floor, the integration controls of the w0wa example (level as absolute '
            f'value): {text(setting=record["floor"])}; a row below it in any control '
            'is not eligible',
            '# LCDM postprocessing floor: '
            + ', '.join(f'{key} {value}' for key, value in record['lcdm_floor'].items())
            + '; read from ' + ', '.join(Path(name).name for name in self.LCDM_POST_RECORDS)
            + ' (the other keys at the LCDM example); a row looser than it in any key is '
            'not eligible (the tolerances no larger, kmax_boltzmann compared as '
            'kmax_boltzmann x accuracyboost)',
            f'# rule: the first eligible row of the selection order with delta chi2 < '
            f'{limit} at every broad point; if none passes, the eligible row of all of '
            'them with the smallest largest delta chi2 (ties: the smaller median, then '
            'the earlier row), with a warning',
            '# time_s = mean CosmoLike time per evaluation over the broad points '
            f'({record["omp_threads"]} OpenMP threads; MPI ranks share the machine); '
            'for information only, the rule never reads it',
            '# for 3x2pt the grid, rung and combined rows keep the MCMC non-Limber cap '
            'and early exits; the non-Limber rows set the cap with both early exits off',
            '# grid rows: the integration setting on the MCMC setting',
            '# ' + ' '.join(keys) + ' max_delta_chi2 median_delta_chi2 '
            f'points_ge_{limit} time_s eligible passes selected',
        ]
        # one line per grid row; the last column is 1 for the selected row
        for index, row in enumerate(record['candidates']):
            values = [f'{float(value):g}' for value in row['integration']]
            values += numbers(row) + [str(int(index == record['post']))]
            lines.append(' '.join(values))
        # first = index of the current row in the full row list
        first = len(record['candidates'])
        for block, title in [
                ('rungs', '# rungs: single CosmoLike controls changed on the MCMC setting, '
                          'in this order (accuracyboost lowers kmax_boltzmann as above); '
                          f'the last is all three: {three}'),
                ('combined', f'# combined rows: all three ({three}) with each grid '
                             'setting, in the grid row order'),
                ('nonlimber', '# non-Limber rows: one cap with both early exits off on '
                              'the MCMC setting, caps ascending'),
                ('nonlimber_combined', f'# non-Limber combined rows: all three ({three}) '
                                       '+ one cap with both early exits off, with each '
                                       'grid setting; caps ascending, grid row order')]:
            # an empty group (shear has no non-Limber rows) gets no table
            if not record[block]:
                continue
            lines += [title,
                      '# control integration max_delta_chi2 median_delta_chi2 '
                      f'points_ge_{limit} time_s eligible passes selected']
            for row in record[block]:
                # 'all three + (0,1,1,1)' -> 'all_three+(0,1,1,1)': one column
                values = [row['control'].replace(' + ', '+').replace(' ', '_'),
                          text(setting=row['integration'])]
                values += numbers(row) + [str(int(first == record['post']))]
                lines.append(' '.join(values))
                first += 1
        lines.append(f'# selected: {record["post_label"]}')
        if record['post_warning']:
            lines.append('# ' + record['post_warning'])
        return lines

    def test_cosmolike_post_choice(self):
        """The postprocessing choice: walk order, MCMC floor, smallest-largest fallback."""
        import numpy as np
        import pytest
        # level 1; MCMC (0,1,1,1); shear multiplier 4; shear multiplier 0.5
        grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0),
                (0, 0.5, 1.0, 1.0)]
        floor = (0, 1.0, 1.0, 1.0)
        scores = np.array([[0.01, 0.01, 0.01],
                           [0.5, 0.01, 0.01],
                           [0.1, 0.1, 0.1],
                           [0.0, 0.0, 0.0]])
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(scores, grid, floor)
        # equal galaxy-rule nodes at level 0, so the shear nodes order them;
        # level 1 doubles the galaxy-rule nodes and comes last
        assert [3, 1, 2, 0] == order
        # the shear multiplier 0.5 is below the floor: never chosen
        assert [True, True, True, False] == eligible
        assert [True, False, True, False] == passes
        assert 2 == chosen and '' == warning
        # two rungs after the grid rows: a passing grid row wins over them
        rungs = [('the rungs', [('accuracyboost=2', floor), ('lmax=200000', floor)], False)]
        with_rungs = np.vstack([scores, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert [3, 1, 2, 0, 4, 5] == order and 2 == chosen and '' == warning
        # no grid row passes: the first passing rung in rung order
        with_rungs[0] = [0.3, 0.3, 0.01]
        with_rungs[2] = [0.3, 0.05, 0.05]
        with_rungs[4] = [0.25, 0.0, 0.0]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 5 == chosen and '' == warning
        # no row passes: the smallest largest value. Row 1 has the smallest
        # median but the larger largest value, so it is not picked; rows 2 and
        # 4 share the largest value 0.25 and row 2 has the smaller median
        with_rungs[1] = [0.5, 0.05, 0.05]
        with_rungs[2] = [0.25, 0.1, 0.1]
        with_rungs[4] = [0.25, 0.25, 0.25]
        with_rungs[5] = [0.3, 0.06, 0.06]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 2 == chosen and not any(passes)
        assert warning.startswith('WARNING') and '0: 0.25' in warning
        assert 'the rungs (2 rows)' in warning
        # an equal largest value and median: the earlier row in the walk
        with_rungs[4] = [0.25, 0.1, 0.1]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 2 == chosen
        with pytest.raises(ValueError):
            self.cosmolike_post_choice(with_rungs, grid, (8, 1.0, 1.0, 1.0), rungs)
        # a row looser than the LCDM floor is not eligible: the walk moves on
        with_rungs[2] = [0.1, 0.1, 0.1]
        strict = [True, True, False, True, True, True]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs, strict=strict)
        assert not eligible[2] and 4 == chosen and warning.startswith('WARNING')
        with pytest.raises(ValueError):
            self.cosmolike_post_choice(with_rungs, grid, floor, rungs, strict=[True])

    def test_cosmolike_post_reselect(self, tmp_path):
        """--reselect: the stored distances, the LCDM floor, a refused other scan.

        Arguments:
          tmp_path = pytest fixture: a fresh empty folder for this test.
        """
        import pytest
        likelihood = {'accuracyboost': 1.0, 'internal_accuracyboost': 1.0,
                      'integration_accuracy': 0, 'integration_accuracy_ss': 1.0,
                      'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0,
                      'nonlimber_accuracyboost': 1.0, 'nonlimber_tolerance_gg': 0.001,
                      'nonlimber_tolerance_gs': 0.0002, 'lmax_nonlimber': 225,
                      'lmax': 50000, 'kmax_boltzmann': 5.0, 'pk_z_refinement': 1,
                      'nonlimber_zmax': 4.5}
        info = {'likelihood': {'like': likelihood},
                'theory': {'camb': {'extra_args': {'kmax': 10}}}}
        finer = {'likelihood': dict(likelihood, accuracyboost=3, internal_accuracyboost=2,
                                    lmax=200000, kmax_boltzmann=60.0)}
        scan = self.cosmolike_post_settings(info, 'like', 'shear', finer)
        scan['lcdm_floor'] = {'integration_accuracy': 0, 'integration_accuracy_ss': 4.0,
                              'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0}
        layout = self.cosmolike_post_rows(scan)
        points = [{'w': -1.0}, {'w': -0.9}]
        # every row fails but (0,1,1,1), which sits below the LCDM floor and
        # is therefore ineligible, and the combined (0,4,1,1) row; the stored
        # record claims row 0, (0,1,1,1), so --reselect must move the choice
        # to the eligible passing row
        record = {'probe': 'shear', 'keys': scan['keys'], 'mcmc_controls': scan['mcmc'],
                  'reference_controls': scan['reference'],
                  'finer_controls': scan['finer_reference'], 'three': scan['three'],
                  'caps': scan['caps'], 'floor': list(scan['floor']), 'points': points,
                  'threshold': self.LIMIT, 'post': 0, 'post_controls': layout['settings'][0]}
        for block in ('candidates', 'rungs', 'combined', 'nonlimber', 'nonlimber_combined'):
            record[block] = []
        for index in range(len(layout['settings'])):
            distance = [0.5, 0.5]
            if layout['labels'][index] in ('(0,1,1,1)', 'all three + (0,4,1,1)'):
                distance = [0.1, 0.1]
            row = {'integration': list(layout['integrations'][index]),
                   'delta_chi2': distance, 'eligible': True, 'passes': False}
            if index >= len(scan['grid']):
                row['control'] = layout['labels'][index]
            record[layout['row_keys'][index]].append(row)
        path = tmp_path / 'cosmolike_postprocessing.json'
        path.write_text(json.dumps(record))
        result = self.cosmolike_post_reselect('shear', scan, points, path)
        assert 'all three + (0,4,1,1)' == result['post_label']
        assert '' == result['post_warning']
        assert self.digest(path) == result['reselected']['from_sha256']
        # other broad points, or a row of another scan: refused
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points[:1], path)
        # another threshold, or another setting of the stored choice: refused
        record['threshold'] = 0.1
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)
        record['threshold'] = self.LIMIT
        record['post_controls'] = layout['settings'][1]
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)
        record['post_controls'] = layout['settings'][0]
        record['combined'][0]['control'] = 'another row'
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)

    def test_lcdm_post_record_values(self, tmp_path):
        """The LCDM records: one selected row and one selected line, else refused.

        Arguments:
          tmp_path = pytest fixture: a fresh empty folder for this test.
        """
        import pytest
        native = tmp_path / 'native_integration_selection.txt'
        nonlimber = tmp_path / 'nonlimber_settings_scan.txt'
        boost = tmp_path / 'nonlimber_boost_scan.txt'
        header = ('# integration_accuracy integration_accuracy_ss integration_accuracy_gs '
                  'integration_accuracy_gg max_delta_chi2 passes selected\n')
        native.write_text(header + '0 1 1 1 3.1 0 0\n0 4 1 1 0.01 1 1\n')
        nonlimber.write_text('# selected postprocessing setting: lmax_nonlimber 225, '
                             'nonlimber_tolerance_gs 0.0002, nonlimber_tolerance_gg 0.0002\n')
        boost.write_text('# selected postprocessing setting: nonlimber_accuracyboost 1\n')
        records = [native, nonlimber, boost]
        values = self.lcdm_post_record_values('3x2pt', records)
        assert (0, 4.0, 1.0, 1.0) == (values['integration_accuracy'],
                                      values['integration_accuracy_ss'],
                                      values['integration_accuracy_gs'],
                                      values['integration_accuracy_gg'])
        assert 225 == values['lmax_nonlimber'] and 0.0002 == values['nonlimber_tolerance_gg']
        assert 1.0 == values['nonlimber_accuracyboost']
        # shear: no non-Limber key, and the non-Limber records are not read
        shear = self.lcdm_post_record_values('shear', [native, tmp_path / 'none', boost])
        for key in values:
            if 'nonlimber' in key:
                assert key not in shear
        # zero or two selected rows, or no selected line: refused
        for table in ('0 4 1 1 0.01 1 0\n', '0 1 1 1 3.1 0 1\n0 4 1 1 0.01 1 1\n'):
            native.write_text(header + table)
            with pytest.raises(ValueError):
                self.lcdm_post_record_values('3x2pt', records)
        native.write_text(header + '0 4 1 1 0.01 1 1\n')
        boost.write_text('# no selection\n')
        with pytest.raises(ValueError):
            self.lcdm_post_record_values('3x2pt', records)

    def test_lcdm_floor_problems(self):
        """The LCDM floor: larger is stricter, but the tolerances and the k range."""
        floor = {'integration_accuracy': 0, 'integration_accuracy_ss': 4.0,
                 'nonlimber_tolerance_gg': 0.0002, 'lmax_nonlimber': 225,
                 'accuracyboost': 1.0, 'kmax_boltzmann': 5.0}
        likelihood = {'integration_accuracy': -3, 'integration_accuracy_ss': 4.0,
                      'nonlimber_tolerance_gg': 0.0, 'lmax_nonlimber': 400,
                      'accuracyboost': 3, 'kmax_boltzmann': 5.0 / 3}
        # exits off, a larger cap, the same k range at a raised accuracyboost
        assert [] == self.lcdm_floor_problems(likelihood, floor)
        likelihood['nonlimber_tolerance_gg'] = 0.001
        likelihood['integration_accuracy_ss'] = 2.0
        likelihood['kmax_boltzmann'] = 1.0
        problems = self.lcdm_floor_problems(likelihood, floor)
        assert 3 == len(problems)
        assert problems[0].startswith('integration_accuracy_ss')

    def test_cosmolike_post_choice_combined(self):
        """Combined rows: walked in grid node order; the smallest largest of all rows."""
        import numpy as np
        grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0),
                (0, 0.5, 1.0, 1.0)]
        floor = (0, 1.0, 1.0, 1.0)
        combined = []
        for row in grid:
            combined.append(('all three + ' + str(row), row))
        groups = [('the single controls',
                   [('accuracyboost=3', floor), ('lmax=200000', floor)], False),
                  ('all three + a grid setting', combined, True)]
        # an intrinsic-alignment tail: every grid row and rung fails with a
        # large largest value; the grid alone would pick row 2 (largest 9e3),
        # the controls alone the rung 4 (largest 30)
        scores = np.array([[1e4, 1.0, 1.0], [1e4, 1.0, 1.0], [9e3, 1.0, 1.0],
                           [1e4, 1.0, 1.0], [30.0, 0.1, 0.1], [1e4, 1.0, 1.0],
                           [0.1, 0.01, 0.01],   # all three + level 1: passes
                           [35.0, 0.1, 0.1],    # all three + (0,1,1,1)
                           [0.3, 0.01, 0.01],   # all three + (0,4,1,1)
                           [0.0, 0.0, 0.0]])    # all three + (0,0.5,1,1): below the floor
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        # the combined rows follow the rungs in the node order of the grid
        assert [3, 1, 2, 0, 4, 5, 9, 7, 8, 6] == order
        assert not eligible[9]
        assert 6 == chosen and '' == warning
        # nothing passes: the combined row with the smallest largest value of
        # all rows wins over the grid-alone pick (row 2) and the rungs
        scores[6] = [0.5, 0.01, 0.01]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        assert 8 == chosen and not any(passes)
        assert 'all three + a grid setting (4 rows)' in warning and '0: 0.3' in warning

    def test_cosmolike_post_choice_nonlimber(self):
        """Non-Limber rows: caps alone in their order, then cap by cap in node order."""
        import numpy as np
        grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0)]
        floor = (0, 1.0, 1.0, 1.0)
        caps = [('non-Limber 400', floor), ('non-Limber 800', floor)]
        groups = [('the non-Limber caps', caps, False)]
        for cap in (400, 800):
            rows = [(f'all three + non-Limber {cap} + {row}', row) for row in grid]
            groups.append((f'all three + non-Limber {cap} + a grid setting', rows, True))
        # rows: grid 0-1, caps alone 2-3, cap 400 combined 4-5, cap 800
        # combined 6-7; only the cap-800 combined rows pass
        scores = np.array([[9.0] * 3, [9.0] * 3, [5.0] * 3, [4.0] * 3,
                           [0.5] * 3, [0.6] * 3, [0.1] * 3, [0.05] * 3])
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        # level 0 before level 1 inside each grid block; caps ascending
        assert [1, 0, 2, 3, 5, 4, 7, 6] == order
        assert 7 == chosen and '' == warning
        # nothing passes: the smallest largest value over every row
        scores[6] = [0.3] * 3
        scores[7] = [0.25, 0.3, 0.3]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        assert 7 == chosen and 'the non-Limber caps (2 rows)' in warning

    def test_cosmolike_post_settings_nonlimber_caps(self):
        """3x2pt: reference cap 800 with the exits off; caps below the MCMC cap left out."""
        import pytest
        likelihood = {'accuracyboost': 1.0, 'internal_accuracyboost': 1.0,
                      'integration_accuracy': 0, 'integration_accuracy_ss': 1.0,
                      'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0,
                      'nonlimber_accuracyboost': 1.0, 'nonlimber_tolerance_gg': 0.001,
                      'nonlimber_tolerance_gs': 0.0002, 'lmax_nonlimber': 500,
                      'lmax': 65000, 'kmax_boltzmann': 5.0, 'pk_z_refinement': 1,
                      'nonlimber_zmax': 4.5}
        info = {'likelihood': {'like': likelihood},
                'theory': {'camb': {'extra_args': {'kmax': 10}}}}
        finer = {'likelihood': dict(likelihood, accuracyboost=3, internal_accuracyboost=2,
                                    lmax=200000, kmax_boltzmann=60.0)}
        scan = self.cosmolike_post_settings(info, 'like', '3x2pt', finer)
        for label in ('reference', 'finer_reference'):
            controls = scan[label]['likelihood']
            assert (max(self.POST_NONLIMBER_CAPS), 0.0, 0.0) == (
                controls['lmax_nonlimber'], controls['nonlimber_tolerance_gg'],
                controls['nonlimber_tolerance_gs'])
        # the caps at least the MCMC cap 500, alone and with every grid row
        caps = [cap for cap in self.POST_NONLIMBER_CAPS if cap >= 500]
        assert caps == scan['caps']
        assert len(caps) == len(scan['nonlimber'])
        assert len(caps) * len(scan['grid']) == len(scan['nonlimber_combined'])
        assert 0.0 == scan['nonlimber'][0][1]['likelihood']['nonlimber_tolerance_gg']
        # shear: no non-Limber rows, the reference keeps the MCMC cap
        shear = self.cosmolike_post_settings(info, 'like', 'shear', finer)
        assert [] == shear['caps'] and [] == shear['nonlimber_combined']
        assert 500 == shear['reference']['likelihood']['lmax_nonlimber']
        # an MCMC cap above the reference cap: the reference would be looser
        likelihood['lmax_nonlimber'] = max(self.POST_NONLIMBER_CAPS) + 200
        with pytest.raises(ValueError):
            self.cosmolike_post_settings(info, 'like', '3x2pt', finer)

    def lcdm_record(self):
        """Build a plot record of the saved LCDM 3x2pt accuracy scores.

        The LCDM scores are read from the saved N-models score table
        (figures/accuracy_nmodels75_example2_seed137.txt, or the run's copy):
        75 rows, first the 50 broad/held points, then the 25 focused points;
        column 0 is Omega_m (checked against the point files) and column 2 the
        delta chi2.

        The record has the layout of results.json, so plot_records() draws the
        LCDM and w0wa rows the same way. The inputs are read as they are on
        disk; one that differs from the last commit gets a warning.

        Returns:
          dict with 'model_label', 'points', 'broad_label', 'selected',
          'focused_delta_chi2', 'broad' and 'omega_as_contours'.

        Raises:
          ValueError when the score table is not 75 x 4, or the scores and
          points are in a different order.
        """
        import numpy as np
        # the run's copies in a run of run_end_to_end.sh (stage 4 writes the
        # scores there), else the committed files
        source = self.test_input('data_vector/figures/accuracy_nmodels75_example2_seed137.txt')
        broad_path = self.test_input('nmodels_points_example2.npz')
        focused_path = self.test_input('nmodels_focused_example2.npz')
        contour_path = self.test_input('fisher_reference/3x2pt/lcdm_accuracy_contours.json')
        for path in (source, broad_path, focused_path, contour_path):
            self.warn_if_uncommitted(path)
        scores = np.loadtxt(source, ndmin=2)
        if (75, 4) != scores.shape:
            raise ValueError('LCDM saved scores require 75 rows and four columns')
        points = {}
        for label, path in [('broad', broad_path), ('focused', focused_path)]:
            with np.load(path, allow_pickle=False) as saved:
                names = saved['names'].tolist()
                points[label] = []
                for row in saved['values']:
                    # {name: value} of one point (i-th name with i-th value)
                    points[label].append(dict(zip(names, row.tolist())))
        for index, point in enumerate(points['broad'] + points['focused']):
            if point['omegam'] != scores[index, 0]:
                raise ValueError(f'LCDM score/point ordering differs at row {index}')
        contours = json.loads(contour_path.read_text())['panels']['omegam']
        return {'model_label': 'LCDM 3x2pt', 'points': points,
                'broad_label': 'broad / held mixture', 'selected': 'stored',
                'focused_delta_chi2': {'stored': scores[50:, 2].tolist()},
                'broad': {'selected': {'delta_chi2': scores[:50, 2].tolist()}},
                'omega_as_contours': {'95': contours[0][0], '68': contours[1][0]}}

    def control_label(self, record, label):
        """Return a text label that lists the numerical controls of one setting.

        Arguments:
          record = a results.json record.
          label  = 'selected' or 'post'; the controls are read from record[label + '_controls'].

        Returns:
          a three-line string: the label, the global CosmoLike and CAMB controls,
          then the per-probe integration levels, the non-Limber cap and the two
          early-exit tolerances. Records without controls (the saved LCDM
          record) give label + ' (saved ordinary LCDM)'.
        """
        if label + '_controls' not in record:
            return label + ' (saved ordinary LCDM)'
        setting = record[label + '_controls']
        native = setting['likelihood']
        camb = setting['camb']
        controls = (native['accuracyboost'], native['internal_accuracyboost'],
                    native['integration_accuracy'], native['lmax'],
                    native['kmax_boltzmann'], camb['AccuracyBoost'],
                    camb['k_per_logint'], camb['kmax'])
        local = (native['integration_accuracy_ss'], native['integration_accuracy_gs'],
                 native['integration_accuracy_gg'], native['lmax_nonlimber'],
                 native['nonlimber_tolerance_gg'], native['nonlimber_tolerance_gs'])
        return (label + '\nboost/internal/level/lmax/kmax; CAMB boost/grid/kmax='
                + str(controls) + '\nss/gs/gg/cap/tol_gg/tol_gs=' + str(local))

    def figure_helpers(self):
        """Import the shared plane helpers of shared_test_units.figures.

        --plot runs without cocoa_test_utils, which otherwise puts the
        cosmolike_core folder on sys.path; this function puts it there itself
        (once) before the import.

        Returns:
          (resolve_pairs, pair_coordinates).
        """
        core = str(self.COCOA / 'external_modules/code/cosmolike_core')
        if core not in sys.path:
            sys.path.insert(0, core)
        from shared_test_units.figures import pair_coordinates, resolve_pairs
        return resolve_pairs, pair_coordinates

    def record_labels(self):
        """Return the axis labels of the record figures, as Cobaya params blocks.

        The latex of every parameter of the project's params yamls
        (likelihood/params_*.yaml), updated with RECORD_LABELS, so no axis
        shows a raw parameter name.
        """
        from cobaya.yaml import yaml_load_file

        labels = {}
        for path in sorted((self.PROJECT / 'likelihood').glob('params_*.yaml')):
            for name, block in (yaml_load_file(str(path)) or {}).items():
                if isinstance(block, dict) and 'latex' in block:
                    labels[name] = {'latex': block['latex']}
        labels.update(self.RECORD_LABELS)
        return labels

    def record_planes(self, records, pairs=None):
        """Resolve the --pairs planes on the points of every record.

        Arguments:
          records = list of record dicts (results.json or lcdm_record()).
          pairs   = the --pairs text; None selects the default planes, keeping those every record's
                    points can build.

        Returns:
          list, one entry per plane: {'tokens': (x, y), 'labels': (x label,
          y label), 'per_record': [resolve_pairs entry of each record]}.

        Raises:
          ValueError when a given pairs text does not resolve on a record, or
          no plane is left.
        """
        resolve_pairs, _ = self.figure_helpers()
        resolved = []
        for record in records:
            names = list(record['points']['focused'][0])
            resolved.append(resolve_pairs(names=names, spec=pairs, params_info=self.record_labels()))
        planes = []
        for plane in resolved[0]:
            per_record = []
            for record_planes_list in resolved:
                for candidate in record_planes_list:
                    if candidate['tokens'] == plane['tokens']:
                        per_record.append(candidate)
            if len(per_record) == len(records):
                planes.append({'tokens': plane['tokens'], 'labels': plane['labels'],
                               'per_record': per_record})
        if not planes:
            raise ValueError(f'No --pairs plane resolves on the points of every '
                             f'record ({pairs})')
        return planes

    def record_point_values(self, points, names):
        """Return the 2D array (points, names) of a list of {name: value} points.

        Arguments:
          points = list of {name: value} dicts.
          names  = parameter names, in the column order wanted.

        Returns:
          float64 array of shape (len(points), len(names)).
        """
        import numpy as np
        rows = []
        for point in points:
            rows.append([point[name] for name in names])
        return np.asarray(rows, dtype=np.float64)

    def saved_record_contours(self, record):
        """Return {(x, y): {'68': ..., '95': ...}} of the contours a record holds.

        Arguments:
          record = a results.json record or lcdm_record().

        Returns:
          one entry for 'omega_as_contours' (the plane OMEGA_AS_CONTOURS) and
          one for 'pair_contours', when present; {} when the record has none.
        """
        saved = {}
        if 'omega_as_contours' in record:
            saved[self.OMEGA_AS_CONTOURS] = record['omega_as_contours']
        if 'pair_contours' in record:
            saved[tuple(record['pair_contours']['tokens'])] = record['pair_contours']
        return saved

    def plot_records(self, paths, output, pairs=None):
        """Draw the delta chi2 of each record against x and in each parameter plane.

        One figure row per record: delta chi2 against the first plane's x (log
        scale, LIMIT dashed), then one panel per --pairs plane colored by
        delta chi2, with Fisher contours when the record holds them.

        Arguments:
          paths  = list of results.json paths, or None for the saved LCDM record.
          output = figure file to write.
          pairs  = the --pairs text, or None for the default planes.

        Returns:
          nothing. Writes output.

        Raises:
          ValueError when a score is nonfinite or negative, the point counts
          differ, a plane does not resolve, or the legend covers the data.
        """
        import numpy as np
        from .plot_style import configure_plotting

        configure_plotting()
        from matplotlib import pyplot as plt
        from matplotlib.colors import LogNorm
        _, pair_coordinates = self.figure_helpers()

        records = []
        values = []
        for path in paths:
            if path is None:
                record = self.lcdm_record()
            else:
                self.warn_if_uncommitted(path)
                record = json.loads(path.read_text())
            records.append(record)
            for label in record['broad']:
                values.extend(record['broad'][label]['delta_chi2'])
            values.extend(record['focused_delta_chi2'][record['selected']])
        values = np.asarray(values)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Plot scores must be finite and nonnegative')
        planes = self.record_planes(records, pairs)
        floor = max(min(float(values.min()), self.LIMIT) / 3, 1.e-12)
        ceiling = max(float(values.max()), self.LIMIT) * 3
        # the shared delta chi2 color scale of the accuracy figures
        # (record_planes above put cosmolike_core on the path)
        from shared_test_units.figures import DELTA_CHI2_COLOR_RANGE
        norm = LogNorm(vmin=DELTA_CHI2_COLOR_RANGE[0], vmax=DELTA_CHI2_COLOR_RANGE[1])
        # one score column and one column per plane; the width per column is
        # that of the two-column figure
        ncols = 1 + len(planes)
        fig, axes = plt.subplots(len(records), ncols,
                                 figsize=(11.25 * ncols / 2, 4.17 * len(records)),
                                 squeeze=False, constrained_layout=True)
        for row, record in enumerate(records):
            points = record['points']
            focused = points['focused']
            broad = points['broad']
            names = list(focused[0])
            broad_values = self.record_point_values(broad, names)
            focused_values = self.record_point_values(focused, names)
            # the horizontal coordinate of the score panel: x of the first plane
            first = planes[0]['per_record'][row]
            broad_x, _ = pair_coordinates(pair=first, values=broad_values)
            focused_x, _ = pair_coordinates(pair=first, values=focused_values)
            focused_scores = record['focused_delta_chi2'][record['selected']]
            for label, marker in [('selected', 'o'), ('post', 's')]:
                if label not in record['broad']:
                    continue
                scores = np.asarray(record['broad'][label]['delta_chi2'])
                if (len(broad),) != scores.shape or 25 != len(focused):
                    raise ValueError('Score plot requires 25 focused rows and one score per broad row')
                axes[row, 0].scatter(broad_x, np.maximum(scores, floor), c=scores,
                                     norm=norm, cmap='viridis', marker=marker,
                                     label=(record.get('broad_label', 'Broad prior') +
                                            (' (MCMC)' if label == 'selected'
                                             else ' (postprocess)')))
            # one 1-D array in the order broad, then focused
            all_scores = np.concatenate([record['broad']['selected']['delta_chi2'],
                                         focused_scores])
            axes[row, 0].scatter(focused_x, np.maximum(focused_scores, floor),
                                 c=focused_scores, marker='^', norm=norm, cmap='viridis',
                                 label='Fisher-focused (MCMC)')
            saved = self.saved_record_contours(record)
            for column, plane in enumerate(planes, start=1):
                entry = plane['per_record'][row]
                end = len(broad) + len(focused)
                for start, stop, marker, shown in [(0, len(broad), 'o', broad_values),
                                                   (len(broad), end, '^', focused_values)]:
                    # (x, y) of every shown point in the plane
                    x, y = pair_coordinates(pair=entry, values=shown)
                    colored = axes[row, column].scatter(
                        x, y, c=all_scores[start:stop], norm=norm, cmap='viridis',
                        marker=marker)
                contour = saved.get(tuple(plane['tokens']))
                if contour is not None:
                    for probability, style in [('68', '-'), ('95', '--')]:
                        line = np.asarray(contour[probability])
                        axes[row, column].plot(line[:, 0], line[:, 1], color='black',
                                               linewidth=1.8, linestyle=style)
                axes[row, column].set_ylabel(plane['labels'][1], fontsize=24)
                axes[row, column].set_xlabel(plane['labels'][0], fontsize=24)
            axes[row, 0].axhline(self.LIMIT, color='black', linestyle='--')
            axes[row, 0].set_yscale('log')
            axes[row, 0].set_ylim(floor, ceiling)
            axes[row, 0].set_ylabel(r'$\Delta\chi^2$', fontsize=24)
            axes[row, 0].set_title(record['model_label'], fontsize=19)
            axes[row, 0].set_xlabel(planes[0]['labels'][0], fontsize=24)
            for axis in axes[row]:
                axis.tick_params(axis='both', labelsize=19)
            legend = axes[row, 0].legend(loc='lower center', bbox_to_anchor=(.5, 1.06),
                                         frameon=False, fontsize=12, ncol=3)
            fig.canvas.draw()
            if legend.get_window_extent().overlaps(axes[row, 0].get_window_extent()):
                raise ValueError('Legend overlaps the score panel')
        fig.colorbar(colored, ax=axes[:, 1:], label=r'$\Delta\chi^2$', extend='both')
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
        plt.close(fig)

    def record_contours(self, probe, metadata, pairs=None):
        """Return the record entry with the Fisher ellipses of the first plane.

        The plane is the first one of --pairs that the Fisher names build
        (resolve_pairs; default omegam:As_1e9). Its ellipses are saved under
        'omega_as_contours' for the plane OMEGA_AS_CONTOURS, else under
        'pair_contours' together with the two names.

        Arguments:
          probe    = 'shear' or '3x2pt'.
          metadata = reference.json contents (names and center).
          pairs    = the --pairs text, or None for the default planes.

        Returns:
          {'omega_as_contours': contours} or {'pair_contours': {'tokens':
          [x, y], '68': ..., '95': ...}}; {} when no plane resolves.
        """
        resolve_pairs, _ = self.figure_helpers()
        planes = resolve_pairs(names=metadata['names'], spec=pairs)
        if not planes:
            return {}
        plane = planes[0]
        ellipses = self.contours(probe, metadata, plane)
        if self.OMEGA_AS_CONTOURS == tuple(plane['tokens']):
            return {'omega_as_contours': ellipses}
        ellipses['tokens'] = list(plane['tokens'])
        return {'pair_contours': ellipses}

    def contours(self, probe, metadata, plane=None):
        """Return the 68% and 95% Fisher ellipses in one parameter plane.

        Takes the 2 x 2 block C of the bounded Fisher covariance for the two
        columns of the plane, mapped to the plotted coordinates as T C T^T
        (resolve_pairs; T is the identity for two plain columns, so the block
        is used as it is).

        Taking the block of the covariance marginalizes over every other
        parameter: for a Gaussian, the marginal covariance of two parameters
        is their block of the full covariance. The inverse of the 2 x 2 block
        of the Fisher matrix would instead fix the others.

        With that matrix = L L^T (Cholesky), the points center + r L u, u on
        the unit circle, form the ellipse of squared distance r^2; r^2 is the
        chi2 quantile with two degrees of freedom (2.28 at 68%, 5.99 at 95%).

        Arguments:
          probe    = 'shear' or '3x2pt'.
          metadata = reference.json contents (names and center).
          plane    = one entry of resolve_pairs on metadata['names']; None selects (omegam, As_1e9).

        Returns:
          {'68': 257 [x, y] pairs, '95': 257 pairs}; the first and last pair
          coincide, so the curve is closed.
        """
        import numpy as np
        from scipy.stats import chi2
        resolve_pairs, _ = self.figure_helpers()
        names = metadata['names']
        if plane is None:
            plane = resolve_pairs(names=names, spec=':'.join(self.OMEGA_AS_CONTOURS))[0]
        covariance = np.loadtxt(self.REFERENCE / probe / 'bounded_covariance.txt')
        indices = list(plane['columns'])
        # np.ix_ selects the rows and the columns in indices: the 2 x 2 block
        covariance = covariance[np.ix_(indices, indices)]
        center = np.asarray(metadata['center'])[indices]
        transform = plane['transform']
        if not np.array_equal(transform, np.eye(2)):
            # a plane with an alias: the plotted covariance and center
            covariance = transform @ covariance @ transform.T
            center = transform @ center
        angle = np.linspace(0, 2 * np.pi, 257)
        circle = np.array([np.cos(angle), np.sin(angle)])
        root = np.linalg.cholesky(covariance)
        result = {}
        for probability in ('68', '95'):
            radius2 = chi2.ppf(float(probability) / 100, df=2)
            ellipse = center[:, None] + np.sqrt(radius2) * root @ circle
            result[probability] = ellipse.T.tolist()
        return result

    def dry_run_floor(self, probe, lcdm_example):
        """Describe the LCDM postprocessing floor in the dry-run report.

        Arguments:
          probe        = 'shear' or '3x2pt'.
          lcdm_example = optional LCDM example yaml path.

        Returns:
          one report entry with the checked floor controls.
        """
        return {'lcdm_postprocessing_floor':
                self.lcdm_post_floor(probe, lcdm_example)}

    def records_for(self, probe, filename):
        """Find a standalone measurement or use the published input.

        Arguments:
          probe = the survey probe folder.
          filename = the record required for this operation.

        Explicit run directories never fall back to a published record.
        """
        if os.environ.get('COCOA_TEST_RUN') or (self.OUTPUT / probe / filename).is_file():
            return self.OUTPUT
        return self.PUBLISHED

    def main(self):
        """Parse the options and run one stage (see the module docstring).

        Order of the work:
          - --worker runs at once; then come the MPI checks, --plot and the
            thread checks;
          - --retime and --preflight run with their own preparation
            (run_retime, run_preflight); --points writes the point banks;
          - the other modes read the configuration and the ladder;
            --validate-production, --apply-selection, --check-receipts and
            --replay end there or after reading the banks, --dry-run after the
            LCDM start check;
          - the rest reads the banks and the provenance and runs
            --cosmolike-postprocessing (no receipt needed) or --run, which
            checks the preflight receipt and the run's own paired measurements;
            --check-receipts only reports whether these two match.

        Returns:
          nothing. With MPI, only rank 0 writes files and prints.

        Raises:
          SystemExit (argparse) for an invalid option combination; ValueError
          when a thread variable, the preflight receipt or the recorded timings
          fail their checks.
        """
        parser = argparse.ArgumentParser()
        parser.add_argument('--probe', choices=(*self.PROBES, 'both'), default='shear',
                            help='Use both with --preflight or --retime to share the MPI allocation')
        modes = parser.add_mutually_exclusive_group(required=True)
        for option in ('dry-run', 'preflight', 'points', 'retime', 'run', 'plot',
                       'validate-production', 'apply-selection', 'replay',
                       'check-receipts', 'cosmolike-postprocessing'):
            modes.add_argument('--' + option, action='store_true')
        modes.add_argument('--worker', type=Path)
        parser.add_argument('--output', type=Path,
                            help='Record folder, default chains/test_w0wa_accuracy')
        parser.add_argument('--install', action='store_true',
                            help='--points only: publish to the certified Fisher folder')
        parser.add_argument('--work', type=Path, default=self.WORK,
                            help='Temporary vectors under the active run, or '
                                 'chains/w0wa_accuracy for standalone commands')
        parser.add_argument('--fisher-input', type=Path)
        parser.add_argument('--lcdm-record', type=Path)
        parser.add_argument('--lcdm-example', type=Path, default=None,
                            help='LCDM example yaml (default the baseline yamls '
                                 'tests/baseline_yamls/mcmc/EXAMPLE_MCMC1.yaml shear, '
                                 'EXAMPLE_MCMC2.yaml 3x2pt)')
        parser.add_argument('--pairs', default=None,
                            help='Parameter planes x:y,... of the records and the --plot '
                                 'figure (default omegam:As_1e9,w:wa; planes the points '
                                 'lack are left out)')
        parser.add_argument('--mpi', action='store_true',
                            help='Distribute preflight, paired timing, scoring or postprocessing')
        parser.add_argument('--yaml', type=Path, default=None,
                            help='--apply-selection: yaml to report on or write (default '
                                 'the user\'s example mcmc/EXAMPLE_MCMC3.yaml shear, '
                                 'EXAMPLE_MCMC4.yaml 3x2pt; never a baseline yaml); '
                                 '--validate-production: yaml to check (default the '
                                 'baseline copy)')
        parser.add_argument('--change-log', type=Path, default=None,
                            help='--apply-selection: tab-separated log of every change '
                                 '(or recommendation)')
        parser.add_argument('--write-yamls', action='store_true',
                            help='--apply-selection: write the yaml (default: report '
                                 'the changes only)')
        parser.add_argument('--reuse-rows-from', type=Path, default=None,
                            help='--run and --cosmolike-postprocessing: the previous broad '
                                 'bank (prior_25.txt); a missing broad reference reuses the '
                                 'stored rows of that bank and evaluates only the new rows')
        parser.add_argument('--reselect', action='store_true',
                            help='--cosmolike-postprocessing: no model; pick the row again '
                                 'from the distances of the stored '
                                 'cosmolike_postprocessing.json with the current eligibility '
                                 'rules and rewrite the records')
        parser.add_argument('--recompute-references', action='store_true',
                            help='--run and --cosmolike-postprocessing: compute their '
                                 'references again and rewrite their entries of the '
                                 'reference store')
        args = parser.parse_args()
        if args.install and (not args.points or args.output is not None):
            parser.error('--install requires --points without --output')
        if args.worker and args.output is None:
            parser.error('--worker requires an explicit --output file')
        records = args.output
        if args.output is None:
            args.output = self.OUTPUT
            if args.validate_production:
                records = self.PUBLISHED
            elif args.reselect:
                records = self.records_for(args.probe, 'cosmolike_postprocessing.json')
            elif args.plot or args.apply_selection:
                records = self.records_for(args.probe, 'results.json')
            else:
                records = args.output
        if args.recompute_references and not (args.run or args.cosmolike_postprocessing):
            parser.error('--recompute-references belongs to --run and '
                         '--cosmolike-postprocessing')
        if args.reselect and not args.cosmolike_postprocessing:
            parser.error('--reselect belongs to --cosmolike-postprocessing')
        if args.reselect and (args.mpi or args.recompute_references or args.reuse_rows_from):
            parser.error('--reselect evaluates nothing: no --mpi, --recompute-references '
                         'or --reuse-rows-from')
        if args.write_yamls and not args.apply_selection:
            parser.error('--write-yamls belongs to --apply-selection')
        # A worker process evaluates one request and never touches MPI; it can
        # inherit the launcher's variables, so it runs before the MPI checks.
        if args.worker:
            self.worker(json.loads(args.worker.read_text()), args.output)
            return
        mpi_comm = None
        if args.mpi:
            # importing mpi4py.MPI starts MPI; COMM_WORLD holds every rank
            # that mpirun started
            from mpi4py import MPI
            mpi_comm = MPI.COMM_WORLD
        # rank 0 (or the single process) prints and writes the files
        root = mpi_comm is None or 0 == mpi_comm.Get_rank()
        # MPI launchers put the number of ranks in each rank's environment:
        # Open MPI (OMPI_COMM_WORLD_SIZE), MPICH and Intel MPI (PMI_SIZE), PMIx
        # (PMIX_SIZE), MVAPICH2 (MV2_COMM_WORLD_SIZE). Several ranks without
        # --mpi would each run the whole stage.
        launched = 1
        for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
            launched = max(launched, int(os.environ.get(key, '1')))
        if mpi_comm is None and 1 < launched:
            parser.error('Use --mpi when the script runs under mpirun')
        if args.mpi and not (args.preflight or args.retime or args.run
                             or args.cosmolike_postprocessing):
            parser.error('--mpi requires --preflight, --retime, --run '
                         'or --cosmolike-postprocessing')
        if args.plot:
            if '3x2pt' != args.probe:
                parser.error('--plot currently compares tracked 3x2pt LCDM and w0wa records')
            self.plot_records([args.lcdm_record, records / args.probe / 'results.json'],
                         args.output / args.probe / 'lcdm_w0wa_accuracy.png',
                         pairs=args.pairs)
            return
        # One BLAS thread per rank: OpenBLAS, MKL, Accelerate (veclib) and
        # numexpr would otherwise start thread pools beside the OpenMP team.
        for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                    'NUMEXPR_NUM_THREADS'):
            if '1' != os.environ.get(key):
                raise ValueError(f'Set {key}=1 before starting Python')
        if 1 > int(os.environ['OMP_NUM_THREADS']):
            raise ValueError('OMP_NUM_THREADS must be positive')
        if args.probe == 'both' and (not (args.preflight or args.retime)
                                     or args.lcdm_example is not None):
            parser.error('--probe both requires --preflight or --retime with baseline examples')
        if args.retime:
            self.run_retime(args=args, mpi_comm=mpi_comm)
            return
        if args.preflight:
            self.run_preflight(args, mpi_comm)
            return
        if args.points:
            if args.fisher_input is None:
                parser.error('--points requires --fisher-input with a certified reference')
            self.dependencies()
            from mcmc_w0wa_fisher import bank as build_bank
            destination = self.REFERENCE if args.install else args.output
            build_bank(probe=args.probe, reference=args.fisher_input,
                       output=destination / args.probe)
            return
        info, like = self.configuration(args.probe)
        ladder, finer = self.candidates(info, like, args.probe, args.lcdm_example)
        if args.validate_production:
            record_path = records / args.probe / 'results.json'
            self.committed(record_path)
            # the baseline copy (info) by default, the yaml the records were
            # made with; --yaml checks another file, such as the user's
            # example mcmc/EXAMPLE_MCMC<n>.yaml
            production_info = info
            if args.yaml is not None:
                production_info, _ = self.configuration(args.probe, args.yaml)
            self.validate_production(args.probe, production_info, like,
                                json.loads(record_path.read_text()), args.yaml)
            print('Production numerical controls equal the committed selection')
            return
        if args.apply_selection:
            # the record of --output, committed or not (a new --run): its
            # selected controls are the new defaults of the w0wa example
            from apply_selected_settings import apply_settings
            record_path = records / args.probe / 'results.json'
            record = json.loads(record_path.read_text())
            target = args.yaml
            if target is None:
                target = self.PROJECT / 'mcmc' / f'EXAMPLE_MCMC{self.PROBES[args.probe]}.yaml'
            # the target's own values (resolved with its class yaml) decide
            # which controls change; the baseline copy the selection computed
            # with is not the file written
            target_info, _ = self.configuration(args.probe, target)
            # only the controls whose selected value differs from the value the
            # target runs with (its own or the class yaml default) are written;
            # a control left to the class yaml stays there when it is unchanged
            native = {}
            camb = {}
            for block, key, _, selected in self.selection_differences(target_info, like, record):
                if block.startswith('likelihood'):
                    native[key] = selected
                else:
                    camb[key] = selected
            selection = f'test_w0wa_accuracy.py --run ({args.probe})'
            if not native and not camb:
                print(f'{target} runs the selection of {record_path}')
            # without --write-yamls the changes are only reported (RECOMMENDED)
            if native:
                apply_settings(target, ('likelihood', like), native, selection, args.change_log,
                               args.write_yamls)
            if camb:
                apply_settings(target, ('theory', 'camb', 'extra_args'), camb, selection,
                               args.change_log, args.write_yamls)
            return
        if args.check_receipts:
            # Check the current local measurements without starting a model.
            source = self.provenance(args.probe, info, ladder, finer)
            out = args.output.resolve() / args.probe
            points = self.bank(args.probe, info)
            _, timing_error = self.read_paired_timings(
                path=self.paired_timing_path(probe=args.probe, work=args.work),
                source=source,
                ladder=ladder,
                focused=points['focused'],
            )
            checks = [('preflight', self.receipt_problem(
                           out / 'preflight' / 'runtime_preflight.json', source, ladder,
                           finer)),
                      ('timing', timing_error)]
            for label, problem in checks:
                if problem is None:
                    print(f'w0wa receipts {args.probe}: {label} match')
                else:
                    print(f'w0wa receipts {args.probe}: {label} repeat: {problem}')
            return
        if args.replay:
            # bank() redraws both banks from the certified reference with the
            # shared draw and requires the committed rows (no model runs)
            points = self.bank(args.probe, info)
            print(f'{args.probe}: reproduced {len(points["focused"])} Fisher-region and '
                  f'{len(points["broad"])} broad-prior points')
            return
        lcdm_start = self.verify_lcdm_start(args.probe, args.lcdm_example)
        if args.dry_run:
            print(json.dumps({'configuration': info, 'candidates': ladder, 'finer': finer,
                              'frozen_lcdm_start': lcdm_start,
                              'cosmolike_postprocessing': self.cosmolike_post_settings(
                                  info, like, args.probe, finer),
                              **self.dry_run_floor(args.probe, args.lcdm_example)},
                             indent=2, default=str))
            return
        points = self.bank(args.probe, info)
        source = self.provenance(args.probe, info, ladder, finer)
        if args.cosmolike_postprocessing:
            # The scan reports a postprocessing setting and never writes a yaml.
            scan = self.cosmolike_post_settings(info, like, args.probe, finer)
            # the LCDM postprocessing setting, read from its committed records,
            # is a floor of every row of the scan
            scan['lcdm_floor'] = self.lcdm_post_floor(args.probe, args.lcdm_example)
            out = args.output.resolve() / args.probe
            if args.reselect:
                # no model: the stored distances with the current rules
                record = self.cosmolike_post_reselect(
                    args.probe, scan, points['broad'],
                    records / args.probe / 'cosmolike_postprocessing.json',
                )
            else:
                # the references are reused from the store when their key matches
                from shared_test_units import reference_store
                store = reference_store.open_store(tests_dir=self.TESTS, producer=self.SCRIPT,
                                                   recompute=args.recompute_references)
                work = args.work.resolve() / args.probe / 'cosmolike_postprocessing'
                work.mkdir(parents=True, exist_ok=True)
                old_rows = None
                if args.reuse_rows_from is not None:
                    old_rows = reference_store.read_point_table(args.reuse_rows_from)
                record = self.cosmolike_post_scan(args.probe, like, scan, points['broad'], store,
                                             work, mpi_comm, root, old_rows)
                if root:
                    record['provenance'] = source
            if root:
                out.mkdir(parents=True, exist_ok=True)
                (out / 'cosmolike_postprocessing.json').write_text(
                    json.dumps(record, indent=2) + '\n')
                text = '\n'.join(self.cosmolike_post_lines(record)) + '\n'
                (out / 'cosmolike_postprocessing.txt').write_text(text)
                if 'COCOA_TEST_RUN' in os.environ:
                    # every row of the record in row order: the two for clauses
                    # nest as loops do, blocks outside and rows inside
                    rows = [row for block in ('candidates', 'rungs', 'combined', 'nonlimber',
                                              'nonlimber_combined') for row in record[block]]
                    selected = rows[record['post']]
                    print(f'      Selected postprocessing setting: {record["post_label"]}')
                    print(f'      {len(selected["delta_chi2"])} broad points · maximum Δχ² '
                          f'{selected["max_delta_chi2"]:.3g} · '
                          f'{selected["failures"]} at or above {self.LIMIT:g}', flush=True)
                    if record['post_warning']:
                        print(record['post_warning'], flush=True)
                else:
                    print(text, flush=True)
            return
        out = args.output.resolve() / args.probe
        timing_path = self.paired_timing_path(probe=args.probe, work=args.work)
        receipt_path = args.output / args.probe / 'preflight' / 'runtime_preflight.json'
        problem = self.receipt_problem(receipt_path, source, ladder, finer)
        if problem is not None:
            raise ValueError(problem)
        if args.run:
            costs_by_setting, problem = self.read_paired_timings(
                path=timing_path,
                source=source,
                ladder=ladder,
                focused=points['focused'],
                mpi_comm=mpi_comm,
            )
            if problem is not None:
                raise ValueError(problem)
        out.mkdir(parents=True, exist_ok=True)
        # the evaluation files of --retime and --run (not records)
        work = args.work.resolve() / args.probe
        work.mkdir(parents=True, exist_ok=True)
        # The references: reused from the project's store when their key
        # matches, otherwise evaluated below and written into the store.
        from shared_test_units import reference_store
        store = reference_store.open_store(tests_dir=self.TESTS, producer=self.SCRIPT,
                                           recompute=args.recompute_references)
        from shared_test_units import w0wa_jobs
        references = self.stored_references(args.probe, like, ladder, finer, points, store)
        references = w0wa_jobs.previous_references(
            references=references,
            store=store,
            step=f'w0wa_run_{args.probe}',
            comm=mpi_comm,
        )
        if root:
            for label, rows in self.REFERENCE_JOBS:
                print(f'reference {label} ({rows} rows): {references[label]["key"]["reason"]}',
                      flush=True)
        # Focused rows: the high and finer references (when not stored) and
        # every ladder candidate. The last ladder entry is the high reference.
        jobs = []
        for label, rows in self.REFERENCE_JOBS:
            if 'focused' == rows and references[label]['entry'] is None:
                jobs.append({'probe': args.probe, 'setting': references[label]['setting'],
                             'rows': points['focused'], 'target': work / (label + '.npz')})
        for name, setting in ladder[:-1]:
            jobs.append({'probe': args.probe, 'setting': setting, 'rows': points['focused'],
                         'target': work / (name + '.npz')})
        # A broad comparison can start while the focused candidates run.
        # On one rank keep the early stop. A partial row replacement also
        # keeps its own ordered check of the old and new rows.
        pooled = (mpi_comm is not None and mpi_comm.Get_size() > 1
                  and args.reuse_rows_from is None)
        if pooled:
            if references['broad_finer']['entry'] is None:
                jobs.append({'probe': args.probe, 'setting': finer,
                             'rows': points['broad'], 'target': work / 'broad_finer.npz'})
            for name, setting in ladder:
                jobs.append({'probe': args.probe, 'setting': setting,
                             'rows': points['broad'], 'target': work / (name + '_broad.npz'),
                             'speculative': True})
            measured = w0wa_jobs.evaluate_pool(
                jobs=jobs,
                comm=mpi_comm,
                cost=self._row_cost,
                evaluate=self.evaluate_all,
            )
        else:
            measured = self.evaluate_all_rows(jobs, mpi_comm)

        # Output file name -> result, so each reference finds its job.
        focused_results = {}
        for index in range(len(jobs)):
            focused_results[jobs[index]['target'].name] = measured[index]
        # the base candidate is always measured: it lends a stored reference
        # its precision and mask after the stored digests are checked
        anchor = focused_results[ladder[0][0] + '.npz']
        for label in ('high', 'finer', 'broad_finer'):
            current = references[label]
            if not w0wa_jobs.previous_matches(reference=current, anchor=anchor):
                job = {'probe': args.probe, 'setting': current['setting'],
                       'rows': points[current['rows']], 'target': work / (label + '.npz')}
                if pooled or label != 'broad_finer':
                    retry = self.evaluate_all_rows(jobs=[job], mpi_comm=mpi_comm)
                    focused_results[job['target'].name] = retry[0]
        reference = self.reference_result(references['high'], focused_results.get('high.npz'),
                                     anchor, store, root)
        refined = self.reference_result(references['finer'], focused_results.get('finer.npz'),
                                   anchor, store, root)
        stability = self.distances(reference, refined)
        import numpy as np
        if root:
            np.savetxt(out / 'reference_stability.txt', stability, fmt='%.17g')
            # a report only: the selection does not read it
            print(f'reference stability (high against finer): maximum delta chi2 '
                  f'{float(np.max(stability)):.4g}, median {float(np.median(stability)):.4g} '
                  f'over the {len(stability)} focused rows (every row: '
                  f'{out / "reference_stability.txt"})', flush=True)
        scores = {}
        for name, setting in ladder[:-1]:
            scores[name] = self.distances(focused_results[name + '.npz'], refined).tolist()
        scores[ladder[-1][0]] = stability.tolist()
        # Broad rows for the base and every affordable candidate decide the
        # median gain; postprocessing() then walks the ladder for the post setting.
        base, cheap = self.affordable(scores, costs_by_setting, ladder)
        # dict() of (name, setting) pairs gives the lookup table {name: setting}
        settings = dict(ladder)
        broad_names = [base] + cheap
        broad_measured = None
        if references['broad_finer']['entry'] is None and args.reuse_rows_from is not None:
            broad_measured = self.reused_reference(
                args.probe, like, 'broad_finer', finer, points['broad'],
                reference_store.read_point_table(args.reuse_rows_from), store, work,
                mpi_comm, root, anchor=anchor)
        if pooled:
            broad_results = focused_results
            for name in broad_names:
                w0wa_jobs.prediction(broad_results[name + '_broad.npz'])
        else:
            jobs = []
            if references['broad_finer']['entry'] is None and broad_measured is None:
                jobs.append({'probe': args.probe, 'setting': finer, 'rows': points['broad'],
                             'target': work / 'broad_finer.npz'})
            for name in broad_names:
                jobs.append({'probe': args.probe, 'setting': settings[name],
                             'rows': points['broad'], 'target': work / (name + '_broad.npz')})
            measured = self.evaluate_all_rows(jobs, mpi_comm)
            broad_results = {}
            for index in range(len(jobs)):
                broad_results[jobs[index]['target'].name] = measured[index]
        if broad_measured is None:
            broad_measured = broad_results.get('broad_finer.npz')
        broad_reference = self.reference_result(
            references['broad_finer'], broad_measured,
            broad_results[base + '_broad.npz'], store, root)
        broad_scores = {}
        broad_costs = {}
        for name in broad_names:
            broad_scores[name] = self.distances(broad_results[name + '_broad.npz'], broad_reference)
            broad_costs[name] = broad_results[name + '_broad.npz']['costs']
        selected = self.select(scores, broad_scores, base, cheap)
        post, post_warning = self.postprocessing(
            args.probe, ladder, selected, points, broad_reference, broad_scores,
            broad_costs, work, mpi_comm, prepared=broad_results if pooled else None)
        if root and post_warning:
            print(post_warning)
        gains = {}
        for name in cheap:
            gains[name] = self.median_gain(scores, broad_scores, base, name)
        broad = {}
        for label, name in [('base', base), ('selected', selected), ('post', post)]:
            distance = broad_scores[name]
            broad[label] = {'delta_chi2': distance.tolist(),
                            'failures': int(np.count_nonzero(distance >= self.LIMIT)),
                            'paired_seconds': broad_costs[name].tolist()}
        lcdm_base = np.mean(costs_by_setting['base']['lcdm_paired_seconds'], axis=0)
        lcdm_selected = np.mean(
            costs_by_setting[selected]['lcdm_paired_seconds'], axis=0)
        report = {'model_label': 'w0wa ' + args.probe,
                  'points': {'focused': points['focused'], 'broad': points['broad']},
                  # the contours of the first --pairs plane, under the key
                  # record_contours chooses ('omega_as_contours' by default);
                  # ** copies the one entry of the returned dict into this one
                  **self.record_contours(args.probe, points['metadata'], args.pairs),
                  'lcdm_selected_over_base_component_cost':
                  (lcdm_selected / lcdm_base).tolist(),
                  'provenance': source, 'base': base, 'selected': selected,
                  # every CosmoLike and CAMB setting of every candidate and of
                  # the finer reference, class defaults included (the
                  # likelihood block is resolved by update_info), and the CAMB
                  # theory options outside extra_args
                  'candidate_settings': settings, 'finer_setting': finer,
                  'camb_theory_options': self.camb_theory_options(info),
                  'selected_controls': settings[selected], 'post': post,
                  'post_controls': settings[post], 'post_warning': post_warning,
                  'focused_delta_chi2': scores, 'broad': broad,
                  'affordable': cheap, 'median_gain': gains, 'gain_limit': self.GAIN_LIMIT,
                  'reference_stability': stability.tolist(), 'threshold': self.LIMIT,
                  # every store entry of the references, reused or written
                  'reference_store': store['used']}
        if root:
            (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
            if 'COCOA_TEST_RUN' in os.environ:
                maximum = max(scores[selected])
                count = len(scores[selected])
                failed = sum(value >= self.LIMIT for value in scores[selected])
                print(f'      Selected w0wa setting: {selected}')
                print(f'      Focused points: {count} checked, {count - failed} passed, '
                      f'{failed} failed · maximum Δχ² {maximum:.3g} (limit {self.LIMIT:g})')
                print(f'      {len(broad_scores[selected])} broad points · maximum Δχ² '
                      f'{max(broad_scores[selected]):.3g} · '
                      f'{broad["selected"]["failures"]} at or above {self.LIMIT:g}', flush=True)
