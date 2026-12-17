"""Independent file and quadratic-form checks for native likelihoods."""

import numpy as np

def _read_covariance(
    path,  # the covariance file the dataset names
    ndata,  # the full data-vector length (masked entries included)
):
    """Rebuild the full covariance matrix from a CosmoLike covariance file.

    One entry per line, in the three formats the C reader accepts: 3 columns
    (i, j, value), 4 (i, j, Gaussian, non-Gaussian) or 10 (i, j, theta_i,
    theta_j, four bin indices, Gaussian, non-Gaussian). The value is the sum
    of the parts; both (i, j) and (j, i) are filled.

    Arguments:
      path  = the covariance file the dataset names.
      ndata = the full data-vector length (masked entries included).

    Returns:
      the (ndata, ndata) covariance matrix.

    Raises:
      AssertionError when the file has another number of columns.
    """
    entries = np.loadtxt(path)
    ncolumns = entries.shape[1]
    if 3 == ncolumns:
        values = entries[:, 2]
    elif 4 == ncolumns:
        values = entries[:, 2] + entries[:, 3]
    elif 10 == ncolumns:
        values = entries[:, 8] + entries[:, 9]
    else:
        raise AssertionError(
            f"{path} has {ncolumns} columns; the CosmoLike covariance "
            "format has 3, 4 or 10")
    covariance = np.zeros((ndata, ndata))
    i = entries[:, 0].astype(int)
    j = entries[:, 1].astype(int)
    covariance[i, j] = values
    covariance[j, i] = values
    return covariance


def check_mask_data_and_quadratic_form(
    likelihood, ci, covariance_adjuster=None, check_sampler_inputs=False
):
    """Check that the C++ likelihood inverts the kept covariance, then applies it.

    The mask and data files list (index, value) per line; the last
    column is the value. The test compares the compiled mask and masked
    data with the files, then scores a known theory vector: the data
    plus a residual on the retained rows. With numpy,
    chi2 = residual^T C_kept^-1 residual, where C_kept is the retained
    block of the covariance rebuilt from the file; the compiled
    compute_logp must give -chi2/2.

    Raises:
      AssertionError when the compiled mask, data or chi2 differ from
      the numpy rebuild.
    """
    (
        instance,
        _,
        _,
        _,
        _,
    ) = likelihood
    mask = np.loadtxt(instance.mask_file)[:, -1].astype(bool)
    data = np.loadtxt(instance.data_vector_file)[:, -1]
    assert len(mask) == len(data), (
        f"the mask holds {len(mask)} rows, the data vector {len(data)}")
    covariance = _read_covariance(
        path=instance.cov_file,
        ndata=len(mask),
    )
    if covariance_adjuster is not None:
        covariance_adjuster(instance, covariance)
    # rows = the indices of the retained entries; np.ix_ picks the
    # block of those rows and columns
    rows = np.flatnonzero(mask)
    selected = covariance[np.ix_(rows, rows)]

    compiled_mask = np.asarray(ci.get_mask(), dtype=bool)
    compiled_data = np.asarray(ci.get_dv_masked())
    np.testing.assert_array_equal(compiled_mask, mask)
    np.testing.assert_array_equal(compiled_data[rows], data[rows])
    masked_nonzero = np.count_nonzero(compiled_data[~mask])
    assert 0 == masked_nonzero, (
        f"{masked_nonzero} masked rows of the compiled data are nonzero; "
        "the masked data vector must hold zeros outside the mask")

    if check_sampler_inputs:
        assert mask[-1] and compiled_data[-1] != 0.0
        matched = compiled_data.tolist()
        assert instance.compute_logp(datavector=matched) == 0.0
        matched[-1] = 0.0
        assert instance.compute_logp(datavector=matched) < 0.0

    # A smooth deterministic residual exercises the off-diagonal
    # entries. Each row's residual is scaled by its own standard
    # deviation, so cosmic shear and galaxy clustering enter with
    # comparable weight. np.linalg.solve finds x with C x = residual
    # in Python, independently of the inverse the compiled likelihood
    # keeps.
    sigma = np.sqrt(np.diag(selected))
    residual = sigma*np.sin(np.arange(len(rows)) + 0.4)
    theory = np.zeros(len(mask))
    theory[rows] = data[rows] + residual
    expected = residual @ np.linalg.solve(selected, residual)
    if check_sampler_inputs:
        storage = np.full(2 * len(theory), np.nan)
        view = storage[::2]
        view[:] = theory
        view.setflags(write=False)
        for vector in (theory, theory.tolist(), view):
            np.testing.assert_allclose(
                -2.0 * instance.compute_logp(datavector=vector), expected,
                rtol=2e-10, atol=1e-9,
            )
        np.testing.assert_array_equal(view, theory)
    else:
        np.testing.assert_allclose(
            -2.0*instance.compute_logp(theory),
            expected,
            rtol=2e-10,
            atol=1e-9,
        )


def check_fiducial_likelihood_matches_its_vector(likelihood, u):
    """Check that the frozen point's data vector reproduces its log-likelihood.

    The data vector that get_datavector returns at the frozen point,
    scored again with compute_logp, must reproduce the log-likelihood
    Cobaya computed for the same point. A failure means the likelihood
    scores a different vector from the one it returns (an out-of-date native
    state, or a mask or calibration step applied on one path only).

    Raises:
      AssertionError when a value is not finite or the two
      log-likelihoods differ.
    """
    (
        instance,
        model,
        _,
        result,
        inputs,
    ) = likelihood
    # loglikes holds one value per likelihood, in the order of
    # model.likelihood; this picks the selected survey likelihood
    index = list(model.likelihood).index(u.EXAMPLES["example2"]["likelihood"])
    loglike = float(result.loglikes[index])
    assert np.isfinite(loglike), (
        f"the frozen point scored log-likelihood {loglike}")
    vector = np.asarray(instance.get_datavector(**inputs))
    assert np.all(np.isfinite(vector)), (
        "the frozen point's data vector has a non-finite entry")
    np.testing.assert_allclose(
        instance.compute_logp(vector),
        loglike,
        rtol=1e-12,
        atol=1e-9,
    )
