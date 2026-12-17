"""Gaussian blocks from shared angular spectra and spherical bin operators.

A covariance between AB and CD needs AC, BD, AD and BC even when those
cross-bin spectra are absent from the measured data vector. The routines
here always receive the complete field matrix. They never apply a survey's
pair-selection mask to those internal spectra.

Only the Gaussian fsky approximation is assembled here: each multipole
has about (2*ell+1)*fsky independent modes, with fsky=area/(4*pi). A
supplied mask corrects the pure pair-noise term; it does not turn the
signal part into an exact cut-sky estimator covariance. The C components
perform the sums.
"""

import numpy as np

from .geometry import cap_mask


def limber_spectra(
    interface,  # initialized project exposing covariance_limber_spectra
    ell,  # finite 1D multipoles >= 1, in their requested output order
    a_edges,  # scale-factor boundaries of the radial integration panels
    nquad,  # quadrature nodes per integration panel
    nwindow,  # samples for the common lensing-efficiency integrals
    include_ia=False,  # include the configured NLA or TATT intrinsic alignment
    include_rsd=False,  # include the galaxy RSD window
    linear=False,  # use linear rather than the configured nonlinear power
    batch_size=512,  # positive multipole count per C call; storage only
    include_oneloop=False,  # add the one-loop galaxy-bias terms of the core's b2 and bs2
):
    """Compute every field cross spectrum with bounded multipole scratch.

    Arguments:
        interface       = initialized project exposing
                          covariance_limber_spectra.
        ell             = finite 1D multipoles >= 1, in their requested output
                          order.

        a_edges         = common radial panels.
        nquad           = Gaussian nodes per panel.
        nwindow         = samples for the common lensing-efficiency integrals.
        include_ia      = include the configured NLA or TATT intrinsic
                          alignment.
        include_rsd     = include the galaxy RSD window.
        linear          = use linear rather than the configured nonlinear
                          power.
        include_oneloop = add the one-loop galaxy-bias terms of the core's b2
                          and bs2 (Limber, C-FAST-PT templates) to every
                          spectrum with a lens field; requires linear=False.
                          False keeps linear bias.

        batch_size      = positive multipole count per C call; storage only.
    Returns:
        The C snapshot layout: spectra [nell,nfield,nfield], geometry
        [4,nradial], windows [3,nfield,nradial], nlens and nsource. Arrays
        are owned. Geometry and base windows come from the first batch.
        Spectra are dimensionless; geometry rows are a, chi, f_K and dchi,
        with distances in c/H0. Base windows have inverse-distance units;
        their rows are density, lensing (magnification for lenses) and
        signed NLA. b_spectra [nell,nfield,nfield] holds the TATT B-mode
        spectra, or is None for NLA or disabled IA.

    Each multipole has its own radial integral. Dividing the multipoles
    into batches therefore leaves every node and every sum in that integral
    unchanged. The C workspace scales with batch_size*nradial*nfield rather
    than the full signal cutoff, allowing high boosts without huge scratch.
    This is not sparse sampling or interpolation of angular spectra.
    """
    modes = np.ascontiguousarray(ell, dtype=float)
    if (1 != modes.ndim or 0 == len(modes) or np.any(1.0 > modes)
            or not np.all(np.isfinite(modes))):
        raise ValueError("ell must be a nonempty finite 1D array with values >= 1")
    if not isinstance(batch_size, (int, np.integer)) or 1 > batch_size:
        raise ValueError("batch_size must be a positive integer")
    edges = np.ascontiguousarray(a_edges, dtype=float)
    snapshot = None

    # The keyword is passed only when the one-loop terms are requested, so
    # a project library whose covariance binding lacks the keyword still
    # serves linear-bias calls. **options adds no argument when it is empty.
    options = {}
    if include_oneloop:
        options["include_oneloop"] = True

    # Each call keeps the full radial rule and every internal field pair.
    # Only the independent multipole axis is divided. Keep one copy of the
    # common geometry; concatenate the spectra in their original order.
    for first in range(
        0,
        len(modes),
        batch_size,
    ):
        last = min(first+batch_size, len(modes))
        block = interface.covariance_limber_spectra(
            ell=modes[first:last],
            a_edges=edges,
            nquad=nquad,
            nwindow=nwindow,
            include_ia=include_ia,
            include_rsd=include_rsd,
            linear=linear,
            **options,
        )

        # The first batch reveals the field count; the full-length tables
        # [nell,nfield,nfield] are allocated once, from its shapes.
        if snapshot is None:
            nfield = block["spectra"].shape[1]
            # Copy the dictionary so replacing its spectra array does not
            # replace the first block before that block has been copied.
            snapshot = dict(block)
            snapshot["spectra"] = np.empty((
                len(modes),
                nfield,
                nfield,
            ))
            if block.get("b_spectra") is not None:
                snapshot["b_spectra"] = np.empty((
                    len(modes),
                    nfield,
                    nfield,
                ))

        # Each batch fills rows first..last-1 (a slice end is exclusive).
        # block.get gives None both when b_spectra is absent and when its
        # value is None, as for NLA or disabled IA.
        snapshot["spectra"][first:last] = block["spectra"]
        if block.get("b_spectra") is not None:
            snapshot["b_spectra"][first:last] = block["b_spectra"]
    return snapshot


def observed_spectra(
    spectra,  # float [nell,nfield,nfield] core spectra; lenses first
    ell,  # float [nell] multipoles >= 2
    nlens,  # count of leading scalar galaxy fields
):
    """Convert core source legs into the shear convention of spin operators.

    Arguments:
        spectra = float [nell,nfield,nfield] core spectra; lenses first.
        ell     = float [nell] multipoles >= 2.
        nlens   = count of leading scalar galaxy fields.
    Returns:
        owned float64 array of the same shape, with one spin-conversion
        factor per source leg. Input spectra are not modified.

    A spin-2 shear leg differs from the core convention by
    sqrt((ell-1)(ell+2)/(ell(ell+1))). White shape-noise powers already
    describe the measured shear and must not receive this factor.
    """
    values = np.asarray(a=spectra, dtype=float)
    modes = np.asarray(a=ell, dtype=float)

    # One square field matrix per multipole, and ell >= 2: the spin factor
    # below vanishes at ell=1 and divides by zero at ell=0.
    if 3 != values.ndim or values.shape[1] != values.shape[2]:
        raise ValueError("spectra must have shape [nell,nfield,nfield]")
    if modes.shape != (values.shape[0],) or np.any(2 > modes):
        raise ValueError("ell must match the spectrum rows and be >= 2")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(modes)):
        raise ValueError("spectra and ell must be finite")

    # nlens may be zero (sources only) or the field count (no sources).
    if not isinstance(nlens, (int, np.integer)) or not 0 <= nlens <= values.shape[1]:
        raise ValueError("nlens must be an integer within the field count")

    # factors is [nell,nfield]: 1 in the scalar columns and the spin factor
    # in the source columns. The None axes broadcast it along each field
    # index, so C[l,i,j] is multiplied by f[l,i]*f[l,j]: one factor per
    # source leg, and its square for a source-source pair.
    factors = np.ones(shape=(len(modes), values.shape[1]), dtype=float)
    spin = np.sqrt((modes-1.0)*(modes+2.0)/(modes*(modes+1.0)))
    factors[:, nlens:] = spin[:, None]
    return np.ascontiguousarray(values*factors[:, :, None]*factors[:, None, :])


def gaussian_block(
    interface,  # initialized project's compiled interface
    spectra,  # signal-only float [nell,nfield,nfield], observed convention
    noise,  # shot- and shape-noise spectra
    fields,  # four integer IDs (A,B,C,D), zero based
    left,  # fields of the first spectrum
    right,  # fields of the second spectrum
    ell_min,  # first integer multipole, >= 0
    area_sr,  # common survey area in steradians
    include_noise_noise=True,  # keep pure noise products for bandpowers
):
    """Project one AB-by-CD Gaussian block with caller-supplied operators.

    Arguments:
        interface           = initialized project's compiled interface.
        spectra             = signal-only float [nell,nfield,nfield], observed
                              convention.
        noise               = float [nfield] independent white-noise powers
                              1/n or sigma_component^2/n, with n per steradian
                              (see noise_powers).
        fields              = four integer IDs (A,B,C,D), zero based.
        left, right         = float [nbin,nell] operators on consecutive
                              integer ell.
        ell_min             = first integer multipole, >= 0.
        area_sr             = common survey area in steradians, in (0,4*pi].
        include_noise_noise = keep pure noise products for bandpowers;
                              real-space callers instead add the analytic pair
                              term below.
    Returns:
        owned [nleft,nright] covariance block. The C projection can compute
        arbitrary rectangular blocks without MPI calls or global work queues.
    """
    values = np.asarray(a=spectra, dtype=float)
    white = np.asarray(a=noise, dtype=float)
    identifiers = np.asarray(a=fields)

    # The noise vector fixes the field count; spectra need one
    # [nfield,nfield] matrix per multipole (shape[1:] drops the ell axis).
    if 1 != white.ndim or not np.all(np.isfinite(white)) or np.any(0 > white):
        raise ValueError("noise must be a finite nonnegative 1D array")
    if 3 != values.ndim or values.shape[1:] != (len(white), len(white)):
        raise ValueError("spectra must have shape [nell,len(noise),len(noise)]")

    # Field IDs index both arrays, so they must be integers inside them.
    if identifiers.shape != (4,) or identifiers.dtype.kind not in "iu":
        raise ValueError("fields must contain four integer IDs: A,B,C,D")
    if np.any(0 > identifiers) or np.any(identifiers >= len(white)):
        raise ValueError("fields contains an index outside the spectrum matrix")

    # The sky fraction fsky=area/(4*pi) used below must lie in (0,1].
    if not np.isfinite(area_sr) or not 0.0 < area_sr <= 4.0*np.pi:
        raise ValueError("area_sr must lie in (0,4*pi]")

    # The four cross spectra of the two Wick pairings of an AB-by-CD
    # block, (AC)(BD) and (AD)(BC). Unpacking assigns the four IDs to four
    # names in order.
    (
        field_a,
        field_b,
        field_c,
        field_d,
    ) = identifiers
    crossings = [
        (field_a, field_c),
        (field_b, field_d),
        (field_a, field_d),
        (field_b, field_c),
    ]
    cross_signal = np.empty(shape=(4, values.shape[0]), dtype=float)
    cross_noise = np.zeros(shape=4, dtype=float)

    # The two Wick contractions pair each left field with a right field.
    # Independent catalogs share noise only when their field IDs coincide.
    for row, (first, second) in enumerate(crossings):
        cross_signal[row] = values[:, first, second]
        if first == second:
            cross_noise[row] = white[first]

    # harmonic[l] = [(C_AC+N_AC)(C_BD+N_BD)+(C_AD+N_AD)(C_BC+N_BC)]
    # /((2l+1)*fsky) for l = ell_min, ell_min+1, ..., with the pure N*N
    # products kept only when include_noise_noise is true. The projection
    # then forms sum_l left[i,l]*harmonic[l]*right[j,l] for every bin pair.
    harmonic = interface.covariance_gaussian_wick(
        cross_spectra=cross_signal,
        cross_noise=cross_noise,
        ell_min=ell_min,
        fsky=area_sr/(4.0*np.pi),
        include_noise_noise=include_noise_noise,
    )
    return interface.covariance_project(
        left=np.ascontiguousarray(left, dtype=float),
        right=np.ascontiguousarray(right, dtype=float),
        weight=harmonic,
    )


def realspace_block(
    interface,  # compiled covariance interface
    spectra,  # angular spectra of the projected fields
    noise,  # shot- and shape-noise spectra
    fields,  # projected fields entering the covariance block
    operators,  # [4,nbin,ell_max+1], from covariance_realspace_operator
    probe_left,  # observable for the first leg of the covariance
    probe_right,  # observable for the second leg of the covariance
    pair_area_sr2,  # positive [nbin] ordered-pair areas from the mask
    area_sr,  # unmasked survey solid angle in steradians
    return_signal_mixed=False,  # also return harmonic signal and mixed term
):
    """Add exact pair noise to a Gaussian block on the same angular bins.

    Arguments:
        interface, spectra, noise, fields, area_sr = as in gaussian_block;
            spectra starts at ell=2 and ends at the operators' maximum ell.
        operators     = [4,nbin,ell_max+1], from
                        covariance_realspace_operator.
        probe_left, probe_right = 0 xi+, 1 xi-, 2 gamma_t, or 3 w(theta).
        pair_area_sr2 = positive [nbin] ordered-pair areas from the mask.
        return_signal_mixed = also return the block before adding pure pair noise.
    Returns:
        [nbin,nbin] block for one common set of disjoint angular bins.
        With return_signal_mixed=True, a pair of blocks in the order
        (total, signal plus mixed terms).

    A white-noise spectrum has an infinite multipole tail. Truncating it
    can underestimate small-angle variance, so the harmonic sum contains
    signal-signal and signal-noise only. The C pair-count formula supplies
    the full noise-noise contribution on matching bins. The two pieces
    therefore do not double count shape or shot noise.
    """
    kernels = np.asarray(a=operators, dtype=float)
    areas = np.asarray(a=pair_area_sr2, dtype=float)

    # One operator per probe: 0 xi+, 1 xi-, 2 gamma_t, 3 w(theta). The
    # pure-noise variance falls as one over the pair area, so every bin
    # needs a positive area.
    if 3 != kernels.ndim or 4 != kernels.shape[0]:
        raise ValueError("operators must have shape [4,nbin,ell_max+1]")
    if (areas.shape != (kernels.shape[1],)
            or not np.all(np.isfinite(areas))
            or np.any(0 >= areas)):
        raise ValueError("pair_area_sr2 must contain one positive area per bin")
    for probe in (probe_left, probe_right):
        if not isinstance(probe, (int, np.integer)) or not 0 <= probe <= 3:
            raise ValueError("probe IDs must be integers from 0 to 3")

    result = gaussian_block(
        interface=interface,
        spectra=spectra,
        noise=noise,
        fields=fields,
        left=kernels[probe_left, :, 2:],
        right=kernels[probe_right, :, 2:],
        ell_min=2,
        area_sr=area_sr,
        include_noise_noise=False,
    )
    if return_signal_mixed:
        mixed = result.copy()

    # The C pair formula reads int32 field IDs and the noise powers of A and
    # B only: a noise pairing survives only when C and D repeat A and B.
    identifiers = np.ascontiguousarray(fields, dtype=np.int32)
    noise_ab = np.ascontiguousarray(
        [noise[identifiers[0]], noise[identifiers[1]]],
        dtype=float,
    )

    # Disjoint angular bins share no object pairs, so pure noise enters
    # only the diagonal of the block, once per bin.
    for bin_index, pair_area in enumerate(areas):
        result[bin_index, bin_index] += interface.covariance_noise_pair(
            probe_left=probe_left,
            probe_right=probe_right,
            fields=identifiers,
            noise_ab=noise_ab,
            pair_area_sr2=float(pair_area),
        )
    if return_signal_mixed:
        return result, mixed
    return result


def shear_gaussian(
    interface,  # initialized project interface (all survey bins installed)
    source,  # zero-based source bin index
    ell_max,  # maximum multipole for the covariance
    area,  # common footprint area in sr, modeled as a spherical cap
    edges_rad,  # common disjoint angular bins, in radians
    a_edges,  # scale-factor boundaries of the radial integration panels
    radial_nquad,  # quadrature nodes per radial panel
    nwindow,  # number of radial window samples
    angle_nquad,  # Gaussian nodes per angular bin
    mask_ell_max,  # separate cap-mask multipole cutoff
    noise,  # [nlens+nsource] catalog noise powers, lenses first
):
    """Assemble xi+/xi- Gaussian covariance for one source bin.

    Arguments:
        interface    = initialized project interface (all survey bins
                       installed).
        source       = zero-based source bin index.
        noise        = [nlens+nsource] catalog noise powers, lenses first.

        ell_max      = multipole cutoff.
        area         = common footprint area in sr, modeled as a spherical
                       cap.
        edges_rad    = common disjoint angular bins, in radians.
        a_edges, radial_nquad, nwindow = covariance-owned radial controls.
        angle_nquad  = Gaussian nodes per angular bin.
        mask_ell_max = separate cap-mask multipole cutoff.
    Returns:
        dict with gaussian, signal_mixed, pure_noise [2*ntheta,2*ntheta],
        theta_rad centers, pair_area_sr2 and spectrum snapshot. Rows are
        xi+ bins followed by xi- bins; the cross block is retained.

    This example uses Limber spectra, zero IA and no RSD; it includes
    neither SSC nor cNG. It never changes data-vector accuracy controls.
    Refine radial, angular, signal-ell and mask-ell choices independently.
    """
    # --- 1. SPECTRA OF EVERY FIELD PAIR AT EACH ell FROM 2 TO ell_max ---

    # The source index is checked twice: its sign here, before any C call,
    # and its upper bound once the snapshot reports the source count.
    if not isinstance(source, (int, np.integer)) or 0 > source:
        raise ValueError("source must be a nonnegative integer")

    # np.arange excludes its stop value, so stop=ell_max+1 includes ell_max.
    ell = np.arange(
        start=2,
        stop=ell_max+1,
        dtype=float,
    )
    edges = np.ascontiguousarray(edges_rad, dtype=float)
    snapshot = limber_spectra(
        interface=interface,
        ell=ell,
        a_edges=np.ascontiguousarray(a_edges),
        nquad=radial_nquad,
        nwindow=nwindow,
        include_ia=False,
        include_rsd=False,
        linear=False,
    )
    if source >= snapshot["nsource"]:
        raise ValueError("source index exceeds the initialized source count")
    spectra = observed_spectra(
        spectra=snapshot["spectra"],
        ell=ell,
        nlens=snapshot["nlens"],
    )

    # --- 2. ANGULAR OPERATORS AND MASK PAIR AREAS ON THE SAME BINS ---

    # operators is [4,nbin,ell_max+1], starting at ell=0; the [:, :, 2:]
    # slices below drop ell=0 and 1 to match the spectra. The footprint is
    # a spherical cap whose own operator runs to the separate cutoff
    # mask_ell_max; its spin-0 kernel (w, probe 3) gives each bin's
    # ordered-pair area.
    operators = interface.covariance_realspace_operator(
        edges_rad=edges,
        ell_max=ell_max,
        nquad=angle_nquad,
    )
    mask = cap_mask(area_sr=area, ell_max=mask_ell_max)
    mask_operator = interface.covariance_realspace_operator(
        edges_rad=edges,
        ell_max=mask_ell_max,
        nquad=angle_nquad,
    )
    pair_area = interface.covariance_mask_pair_area(
        edges_rad=edges,
        mask_cl=mask,
        area_sr=area,
        scalar_kernel=np.ascontiguousarray(mask_operator[3]),
    )

    # --- 3. THE xi+ AND xi- BLOCKS AND THEIR CROSS BLOCK ---

    # Rows and columns: ntheta xi+ bins, then ntheta xi- bins. gaussian is
    # the full covariance and mixed its signal-signal plus signal-noise
    # part, so gaussian-mixed is the pure noise. np.empty leaves entries
    # unset; the loop below writes every one. Source field IDs follow the
    # lenses, and [field]*4 repeats that ID for all four legs A, B, C, D.
    ntheta = len(edges)-1
    gaussian = np.empty(shape=(2*ntheta, 2*ntheta), dtype=float)
    mixed = np.empty_like(prototype=gaussian)
    field = snapshot["nlens"]+source
    fields = [field]*4

    # Both estimators observe the same shear field. Their operators differ,
    # so the xi+--xi- block must be computed as well as the two auto blocks.
    # Compute each unordered block once and copy its transpose exactly.
    for first in range(2):
        # slice(a, b) is the index range a..b-1, so gaussian[rows, columns]
        # is one ntheta-by-ntheta block (first = 0 for xi+, 1 for xi-).
        rows = slice(first*ntheta, (first+1)*ntheta)
        for second in range(first, 2):
            columns = slice(second*ntheta, (second+1)*ntheta)
            block, signal_mixed = realspace_block(
                interface=interface,
                spectra=spectra,
                noise=noise,
                fields=fields,
                operators=operators,
                probe_left=first,
                probe_right=second,
                pair_area_sr2=pair_area,
                area_sr=area,
                return_signal_mixed=True,
            )
            gaussian[rows, columns] = block
            gaussian[columns, rows] = block.T
            mixed[rows, columns] = signal_mixed
            mixed[columns, rows] = signal_mixed.T
    return {
        "gaussian": gaussian,
        "signal_mixed": mixed,
        "pure_noise": gaussian-mixed,
        "theta_rad": np.sqrt(
            edges[:-1]*edges[1:]
        ),
        "pair_area_sr2": pair_area,
        "snapshot": snapshot,
    }
