"""Shared LCDM and w0wa accuracy figure calculations."""

import json

from .plot_style import use_agg

use_agg()
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np


def fisher_contours(
    accuracy,
    row,  # 0 for the LCDM record, 1 for the w0wa record
    tokens,  # (x name, y name) of the plane
):
    """Return the 68% and 95% Fisher ellipses of one plane from the committed summaries.

    The LCDM row reads the N-models summary fisher_reference/lcdm_forecast/
    3x2pt.json (covariance = inverse of its conditional precision; the
    same ellipses fisher_region.write_focused_contours draws in the
    Omega_m-10^9 A_s plane); the w0wa row reads the committed 3x2pt bank
    (test_w0wa_accuracy.contours: its bounded covariance and center).

    Arguments:
      accuracy = project w0wa accuracy driver module.
      row    = 0 for the LCDM record, 1 for the w0wa record.
      tokens = (x name, y name) of the plane, as in --pairs.

    Returns:
      {'68': [x, y] pairs, '95': [x, y] pairs}.
    """
    from scipy.stats import chi2

    resolve_pairs, _ = accuracy.figure_helpers()
    spec = ':'.join(tokens)
    if 1 == row:
        metadata = json.loads((accuracy.REFERENCE / '3x2pt' / 'reference.json').read_text())
        plane = resolve_pairs(names=metadata['names'], spec=spec)[0]
        return accuracy.contours('3x2pt', metadata, plane)
    summary = json.loads((accuracy.TESTS / 'fisher_reference/lcdm_forecast/3x2pt.json').read_text())
    plane = resolve_pairs(names=summary['names'], spec=spec)[0]
    indices = list(plane['columns'])
    # Marginalizing over the other parameters of the summary: invert the
    # whole precision matrix first, then keep the 2x2 sub-block of the
    # plane. The sub-block of the precision, inverted, would instead give
    # the conditional covariance (the other parameters held fixed), which
    # is smaller. np.ix_(indices, indices) selects those rows and those
    # columns together.
    covariance = np.linalg.inv(np.array(summary['precision']))[np.ix_(indices, indices)]
    center = np.array(summary['center'])[indices]
    # The ellipse of probability p of a 2D Gaussian: the points x with
    # (x - c)^T C^-1 (x - c) = r^2, where r^2 = chi2.ppf(p, df=2) is the
    # chi-squared quantile with 2 degrees of freedom (2.28 at 68%, 5.99 at
    # 95%). With the Cholesky factor L (C = L L^T), x = c + r L u maps the
    # unit circle u onto that ellipse.
    root = np.linalg.cholesky(covariance)
    # 257 angles from 0 to 2 pi, both ends included, close the curve
    angle = np.linspace(0, 2 * np.pi, 257)
    circle = np.array([np.cos(angle), np.sin(angle)])
    result = {}
    for probability in ('68', '95'):
        radius = np.sqrt(chi2.ppf(float(probability) / 100, df=2))
        # center[:, None] is a (2, 1) column, added to each of the 257
        # columns of r L u (2, 257); .T gives one [x, y] row per angle
        result[probability] = (center[:, None] + radius * root @ circle).T.tolist()
    return result


def draw(
    accuracy,
    fisher_contours,
    w0wa_path,  # results.json of the w0wa 3x2pt accuracy run
    output,  # PNG path to write
    pairs=None,  # --pairs text; None = the default planes both records carry
):
    """Draw the LCDM and w0wa records, one row each, in the --pairs planes.

    Arguments:
      accuracy  = project w0wa accuracy driver module.
      fisher_contours = project contour function for a named plane.
      w0wa_path = results.json of the w0wa 3x2pt accuracy run.
      output    = PNG path to write.
      pairs     = the --pairs text, or None for the default planes.

    Returns:
      nothing; writes output.

    Raises:
      ValueError when a record has the wrong model, a score or a plotted
      coordinate is not finite, or a plane does not resolve.
    """
    _, pair_coordinates = accuracy.figure_helpers()
    # figure_helpers put cosmolike_core on the path
    from shared_test_units.figures import DELTA_CHI2_COLOR_RANGE
    records = [accuracy.lcdm_record(), json.loads(w0wa_path.read_text())]
    if records[1]['model_label'] != 'w0wa 3x2pt':
        raise ValueError('The second record must be the w0wa 3×2pt result')
    planes = accuracy.record_planes(records, pairs)
    if pairs is None:
        # the default planes, then the intrinsic-alignment plane
        planes += accuracy.record_planes(records, ':'.join(accuracy.IA_PAIR))
    # the scores of each row: its score panel fits its own range
    score_arrays = [[], []]
    for row, record in enumerate(records):
        focused = record['points']['focused']
        broad = record['points']['broad']
        selected = record['selected']
        focused_scores = np.asarray(record['focused_delta_chi2'][selected])
        broad_scores = np.asarray(record['broad']['selected']['delta_chi2'])
        # the LCDM record has 50 broad and held points, the w0wa record 25
        if len(focused) != 25 or len(broad) not in (25, 50):
            raise ValueError('Each model needs 25 focused and 25 or 50 broad points')
        if (25,) != focused_scores.shape or (len(broad),) != broad_scores.shape:
            raise ValueError('Each model needs one score per plotted point')
        names = list(focused[0])
        for group in (focused, broad):
            group_values = accuracy.record_point_values(group, names)
            for plane in planes:
                plane_of_record = plane['per_record'][row]
                x, y = pair_coordinates(pair=plane_of_record, values=group_values)
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError('The plotted parameters must be finite')
        for score in (focused_scores, broad_scores):
            if not np.isfinite(score).all() or (score < 0).any():
                raise ValueError('Prediction distances must be finite and nonnegative')
        score_arrays[row].extend((focused_scores, broad_scores))
        if 'post' in record['broad']:
            # the postprocessing squares share the score axis
            score_arrays[row].append(np.asarray(record['broad']['post']['delta_chi2']))

    floors, ceilings = [], []
    for arrays in score_arrays:
        row_scores = np.concatenate(arrays)
        # the range holds the scores and the 0.2 line, with a factor 3 of
        # margin; the floor 1e-12 keeps it positive on the log axis, and a
        # score below the floor is drawn at the floor (np.maximum below)
        floors.append(max(min(float(row_scores.min()), 0.2) / 3, 1.e-12))
        ceilings.append(max(float(row_scores.max()), 0.2) * 3)
    # the shared delta chi2 color scale of the accuracy figures
    norm = LogNorm(vmin=DELTA_CHI2_COLOR_RANGE[0], vmax=DELTA_CHI2_COLOR_RANGE[1])
    # one score column and one column per plane, each as wide as in the
    # two-column figure
    ncols = 1 + len(planes)
    fig, axes = plt.subplots(2, ncols, figsize=(11.25 * ncols / 2, 8.34),
                             squeeze=False, constrained_layout=True)
    for row, record in enumerate(records):
        floor = floors[row]
        focused = record['points']['focused']
        broad = record['points']['broad']
        selected = record['selected']
        names = list(focused[0])
        broad_values = accuracy.record_point_values(broad, names)
        focused_values = accuracy.record_point_values(focused, names)
        # x of the first plane: the horizontal coordinate of the score panel
        first = planes[0]['per_record'][row]
        broad_x, _ = pair_coordinates(pair=first, values=broad_values)
        focused_x, _ = pair_coordinates(pair=first, values=focused_values)
        focused_scores = np.asarray(record['focused_delta_chi2'][selected])
        broad_scores = np.asarray(record['broad']['selected']['delta_chi2'])
        axes[row, 0].scatter(
            broad_x, np.maximum(broad_scores, floor),
            c=broad_scores, norm=norm, cmap='viridis', marker='o')
        if 'post' in record['broad']:
            post_scores = np.asarray(record['broad']['post']['delta_chi2'])
            if (post_scores.shape != (len(broad),) or not np.isfinite(post_scores).all()
                    or (post_scores < 0).any()):
                raise ValueError('Postprocessing scores need one finite nonnegative value per broad point')
            axes[row, 0].scatter(
                broad_x, np.maximum(post_scores, floor),
                c=post_scores, norm=norm, cmap='viridis', marker='s')
        axes[row, 0].scatter(
            focused_x, np.maximum(focused_scores, floor),
            c=focused_scores, norm=norm, cmap='viridis', marker='^')
        saved = accuracy.saved_record_contours(record)
        for column, plane in enumerate(planes, start=1):
            entry = plane['per_record'][row]
            for values, scores, marker in ((broad_values, broad_scores, 'o'),
                                           (focused_values, focused_scores, '^')):
                # (x, y) of every point in the plane
                x, y = pair_coordinates(pair=entry, values=values)
                colored = axes[row, column].scatter(
                    x, y, c=scores, norm=norm, cmap='viridis', marker=marker)
            # the Fisher contours: the record's own for its stored plane,
            # else computed from the committed summaries
            contour_levels = saved.get(tuple(plane['tokens']))
            if contour_levels is None:
                contour_levels = fisher_contours(row, plane['tokens'])
            for probability, style in (('68', '-'), ('95', '--')):
                contour = np.asarray(contour_levels[probability])
                if contour.ndim != 2 or contour.shape[1] != 2:
                    raise ValueError('A Fisher contour must have two coordinates')
                axes[row, column].plot(contour[:, 0], contour[:, 1], color='black',
                                       linewidth=1.8, linestyle=style)
        axes[row, 0].axhline(0.2, color='black', linestyle='--')
        axes[row, 0].set_yscale('log')
        axes[row, 0].set_ylim(floor, ceilings[row])
        axes[row, 0].set_ylabel(r'$\Delta\chi^2$', fontsize=24)
        axes[row, 0].set_title(
            r'$\Lambda$CDM 3×2pt' if row == 0 else r'$w_0w_a$CDM 3×2pt',
            fontsize=19)
        axes[row, 0].set_xlabel(planes[0]['labels'][0], fontsize=24)
        for column, plane in enumerate(planes, start=1):
            axes[row, column].set_ylabel(plane['labels'][1], fontsize=24)
            axes[row, column].set_xlabel(plane['labels'][0], fontsize=24)
        for axis in axes[row]:
            axis.tick_params(axis='both', labelsize=19)
    # every scatter shares norm and cmap, so the last one stands for all;
    # ax=axes[:, 1:] takes the room of the bar from the plane panels
    fig.colorbar(colored, ax=axes[:, 1:], label=r'$\Delta\chi^2$', extend='both')
    # One shared legend above the panels, in gray: the marker shape names the
    # point set, the color of a drawn point is its delta chi2. The
    # postprocessing squares are listed only when a record holds them.
    entries = [('o', 'broad draws (MCMC)')]
    if any('post' in record['broad'] for record in records):
        entries.append(('s', 'broad draws (postprocessing)'))
    entries.append(('^', 'focused draws (MCMC)'))
    handles = [Line2D([], [], color='gray', marker=marker, linestyle='none',
                      markersize=10, label=label)
               for marker, label in entries]
    # 'outside upper center' asks constrained_layout to keep a strip above
    # the panels for the legend
    fig.legend(handles=handles, loc='outside upper center', ncol=len(handles),
               frameon=False, fontsize=17)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
