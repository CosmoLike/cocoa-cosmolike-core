"""One CAMB run packaged into the tuple set_cosmology consumes.

How to read this module
-----------------------
The module computes, from one CAMB run, every cosmology table a notebook
hands to the compiled cosmolike interface through ci.set_cosmology: the
matter power spectra, the growth factor and the comoving distances. Read
it in this order:
  - get_camb_cosmology: the one public function. Its body runs in steps:
    check the inputs, split the accuracy boost between CAMB and
    cosmolike, build the redshift and k grids, run CAMB, fill the power
    tables (with the optional EuclidEmulator2 boost), then fill the
    growth table and the distances.
  - _camb_accuracy_values and _validate_explicit_camb_accuracy: read the
    applied settings back from CAMB, refuse a mismatch when
    explicit_accuracy=True, and fill accuracy_record.

Every EXAMPLE_EVALUATE notebook needs the same thing before it can
call the compiled cosmolike interface: linear and nonlinear matter
power spectra on a (z, k) grid, the growth factor, and comoving
distances, all in the h units cosmolike expects.

This module holds the one function that produces them, together with
the two massive-neutrino inputs of the halo model: omega_nu h^2 and the
linear power spectrum of cold dark matter + baryons (P_cb, CAMB's
delta_nonu), which cosmolike reads when the halo field is cb.

It talks only to CAMB (and, optionally, to the EuclidEmulator2 boost);
it never imports a project's compiled cosmolike interface, so every
project shares it.

The interpolation grids follow the likelihoods
(likelihood/_cosmolike_prototype_base.py of each project).

The 2D z grid is the nested dyadic grid: raising the accuracy boost
multiplies its interval count by a power of 2, the factor m, with the
same block endpoints. A boost increase then keeps every old node and
adds new ones between them, a true refinement of the previous grid; a
grid with shifted nodes would only move the linear-interpolation error
around (re-phase it).

The 1D distance grid uses the likelihoods' redshift intervals. In the
scalar mode (the default, explicit_accuracy=False, where the one number
AccuracyBoost scales every setting) the CAMB boost sets its node count.
With explicit_accuracy=True the CosmoLike boost sets that count, as in
the likelihood.

The tables live on three redshift grids:
  - The power spectra use the 2D grid z_interp_2D (210 nodes at unit
    boost and refinement, with dz = 1/35 below z = 5). CAMB supplies the
    same 210 redshifts at every refinement of the internal power grid.
  - The distances use the dense 1D grid z_interp_1D (dz about 0.003
    below z = 5 at boost 1, rounded up to 1667 intervals).
  - The growth table uses the same 1D grid up to the last 2D node
    (z_growth).

CosmoLike reads the growth table linearly in z, and on the 2D grid that
linear read would miss the growth factor D(z) by up to 9e-5. As in the
likelihoods, the growth table is divided by its value at the last 2D
node, z_interp_2D[-1], and goes to set_cosmology as G together with its
z grid as z_G.

Units handed back (cosmolike conventions):
  k          in h/Mpc (log10 grid)
  P(k)       in (Mpc/h)^3 (natural log of it)
  distances  in Mpc/h
"""

from numbers import Integral, Real

import numpy as np


def _camb_accuracy_values(pars):
    """Read the applied transfer and matter settings from a CAMBparams object."""
    return {
        'AccuracyBoost': float(pars.Accuracy.AccuracyBoost),
        'lAccuracyBoost': float(pars.Accuracy.lAccuracyBoost),
        'k_per_logint': int(pars.Transfer.k_per_logint),
        'kmax': float(pars.Transfer.kmax),
        'nnu': float(pars.N_eff),
        'halofit_version': pars.NonLinearModel.halofit_version,
        'max_eta_k': float(pars.max_eta_k),
    }


def _validate_explicit_camb_accuracy(
    actual,  # values read from CAMB
    expected,  # requested transfer and matter controls
    source,  # parameter object checked before or after evaluation
):
    """Refuse a change of settings while building the transfer functions."""
    for setting, required in expected.items():
        observed = actual[setting]
        if isinstance(required, str):
            matches = observed == required
        else:
            matches = np.isclose(observed, required, rtol=1e-12, atol=0.0)
        if not matches:
            raise ValueError(
                f"CAMB {source} {setting} = {observed!r}; explicit_accuracy "
                f"requires {required!r}. Check the supplied CAMB settings."
            )


def get_camb_cosmology(
    omegam,  # total matter density parameter Omega_m
    omegab,  # baryon density parameter Omega_b
    H0,  # Hubble constant in km/s/Mpc
    ns,  # scalar spectral index
    As_1e9,  # 10^9 x A_s (primordial amplitude, so ~2.1)
    w,  # dark-energy equation of state today
    w0pwa,  # w0 + wa; wa is reconstructed as w0pwa - w
    mnu=0.06,  # sum of neutrino masses in eV (one massive state)
    AccuracyBoost=1.0,  # overall accuracy control (see the docstring)
    kmax=10.0,  # CAMB maximum k in 1/Mpc before the boost scaling
    k_per_logint=10,  # CAMB k samples per log interval before boost
    CAMBAccuracyBoost=1.0,  # CAMB-only boost multiplier
    CLAccuracyBoost=1.0,  # cosmolike-only boost multiplier
    non_linear_emul=2,  # nonlinear matter-power prescription for the emulator
    lens_potential_accuracy=1.0,  # CAMB lensing accuracy
    halofit_version='mead2020',  # CAMB halofit flavor for the nonlinear P(k)
    camb_grid_reference_boost=1.0,  # CAMB boost at the supplied k sampling
    explicit_accuracy=False,  # use the supplied CAMB integration and grid settings
    pk_z_refinement=1,  # positive integer multiplying only the power-table z grid
    accuracy_record=None,  # optional dictionary for the applied CAMB controls
    lAccuracyBoost=1.0,  # angular hierarchy multiplier, separate from the grid
    tau=0.06,  # reionization optical depth
):
    """Run CAMB once and package the cosmology for ci.set_cosmology.

    The notebooks call this through thin wrappers that add their
    project's nuisance parameters; the cosmology itself is generic.

    AccuracyBoost is the overall accuracy control, so one number raises
    the whole pipeline:
      - a third of its excess over 1 goes to the CAMB side,
        CAMB boost = CAMBAccuracyBoost*(1 + (AccuracyBoost - 1)/3);
      - it multiplies CLAccuracyBoost for the cosmolike grids.
    In scalar mode the resulting CAMBAccuracyBoost also sets the
    CosmoLike table boost. With explicit_accuracy=True, AccuracyBoost
    stays 1 and CLAccuracyBoost sets the tables independently.

    Arguments:
      omegam            = total matter density parameter Omega_m (cold dark
                          matter + baryons + massive neutrinos).
      omegab            = baryon density parameter Omega_b.
      H0                = Hubble constant in km/s/Mpc.
      ns                = scalar spectral index.
      As_1e9            = 10^9 x A_s (primordial amplitude, so ~2.1).
      w                 = dark-energy equation of state today.
      w0pwa             = w0 + wa; wa is reconstructed as w0pwa - w.
      mnu               = sum of neutrino masses in eV (one massive state).
      tau               = optical depth to reionization.

      non_linear_emul   = 1 replaces the z < 10 nonlinear spectrum with the
                          EuclidEmulator2 boost on top of the linear one; 2
                          keeps CAMB's halofit everywhere.
      halofit_version   = CAMB halofit flavor for the nonlinear P(k).

      AccuracyBoost     = overall accuracy control (see above).
      kmax              = CAMB maximum k in 1/Mpc before the boost scaling.
      k_per_logint      = CAMB k samples per log interval before boost.
      CAMBAccuracyBoost = CAMB-only boost multiplier.
      lAccuracyBoost    = CAMB angular hierarchy accuracy, independent of k.
      CLAccuracyBoost   = cosmolike-only boost multiplier; with AccuracyBoost
                          it sets the dyadic z-grid factor m and the number
                          of k nodes.
      lens_potential_accuracy = CAMB lensing accuracy. Scalar mode multiplies
          this value by the CAMB boost. With explicit_accuracy=True CAMB uses
          the supplied value.
      camb_grid_reference_boost = CAMB boost at which kmax and k_per_logint
          have their supplied values. Increasing the effective CAMB boost
          above it refines the transfer k grid.
      explicit_accuracy = supply CAMB's final boost, lensing accuracy and
                          transfer k sampling directly, with AccuracyBoost=1.
                          The CosmoLike boost then sets its distance and
                          power grids as it does in the project likelihood.
      pk_z_refinement   = positive integer multiplying the power-table
                          redshift resolution after the global boost; other
                          grids stay unchanged.
      accuracy_record   = optional empty dictionary. Fill it from results.Params
                          and verify the requested controls in explicit mode.

    Returns:
      (log10k_interp_2D, z_interp_2D, lnPL, lnPNL, G_growth, z_growth,
       z_interp_1D, chi, omegan2, lnPL_cb): what ci.set_cosmology
      consumes, as the keywords log10k_2D, z_2D, lnP_linear,
      lnP_nonlinear, G, z_G, z_1D, chi, omegan2 and lnP_linear_cb.
      omegan2 is a float, every other entry a 1D float64 array:
        log10k_interp_2D = log10 of k in h/Mpc, n_k nodes.
        z_interp_2D      = z nodes of the power spectra, n_z2D nodes.
        lnPL, lnPNL      = ln of the linear and nonlinear P(k) in
                           (Mpc/h)^3: the (n_z2D, n_k) tables flattened
                           in Fortran (column) order, the layout the
                           compiled interface expects.
        G_growth         = G(z) = D_*(z) (1 + z) on z_growth, divided
                           by its value at z_interp_2D[-1]; n_zG
                           entries. D_*(z) = sqrt(P(k_*, z)/P(k_*, 0))
                           is the growth factor read off the
                           total-matter linear power at the one fixed
                           sub-horizon scale k_* = 0.05/Mpc; cosmolike
                           renormalizes to D(z = 0) = 1 on its side,
                           so D_*(z) = G(z)/[(1 + z) G(0)]. Applying
                           this one scalar table at every scale is an
                           approximation wherever growth depends on k,
                           as with massive neutrinos; the full k
                           dependence stays in the P(k) tables.
        z_growth         = z nodes of G_growth: the z_interp_1D nodes
                           up to z_interp_2D[-1]; n_zG nodes.
        z_interp_1D      = z nodes of chi, n_z1D nodes.
        chi              = comoving distance in Mpc/h, n_z1D entries.
        omegan2          = omega_nu h^2 of the massive neutrinos, as
                           CAMB computed it (pars.omnuh2).
        lnPL_cb          = ln of the linear P_cb (cold dark matter +
                           baryons) in (Mpc/h)^3, laid out as lnPL.
      Halo statistics require both of the last two quantities.
      G_growth is not on the z_2D nodes: it must go to set_cosmology
      together with z_G = z_growth (set_cosmology without z_G pairs G
      with z_2D, and the size mismatch aborts the process).

    Raises:
      ValueError for an unknown nonlinear prescription, invalid sampling
      controls or disagreement with the requested explicit CAMB settings.
    """
    for label, value in (
        ("omegam", omegam),
        ("omegab", omegab),
        ("H0", H0),
        ("ns", ns),
        ("As_1e9", As_1e9),
        ("w", w),
        ("w0pwa", w0pwa),
        ("mnu", mnu),
        ("tau", tau),
    ):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value)):
            raise ValueError(
                f"Invalid {label}={value!r}; require a finite real value. "
                "Correct the cosmology input."
            )
    if not 0 < omegab < omegam:
        raise ValueError(
            f"Matter densities omegab={omegab!r}, omegam={omegam!r}; require "
            "0 < omegab < omegam. Correct the cosmology input."
        )
    for label, value in (("H0", H0), ("ns", ns), ("As_1e9", As_1e9)):
        if value <= 0:
            raise ValueError(
                f"Invalid {label}={value!r}; require a positive value. "
                "Correct the cosmology input."
            )
    if tau < 0:
        raise ValueError("The optical depth tau must be nonnegative.")
    if mnu < 0:
        raise ValueError(
            f"Invalid mnu={mnu!r}; require nonnegative neutrino mass. "
            "Correct the cosmology input."
        )
    if (isinstance(lens_potential_accuracy, bool)
            or not isinstance(lens_potential_accuracy, Real)
            or not np.isfinite(lens_potential_accuracy)
            or lens_potential_accuracy < 0):
        raise ValueError(
            f"Invalid lens_potential_accuracy={lens_potential_accuracy!r}; "
            "require a finite nonnegative value. Correct the CAMB setting."
        )
    if (isinstance(non_linear_emul, bool) or not isinstance(non_linear_emul, Integral)
            or non_linear_emul not in (1, 2)):
        raise ValueError(
            f"Unknown non_linear_emul={non_linear_emul!r}. "
            "Use integer 1 for EuclidEmulator2 or 2 for CAMB."
        )
    for label, value in (
        ("AccuracyBoost", AccuracyBoost),
        ("CAMBAccuracyBoost", CAMBAccuracyBoost),
        ("lAccuracyBoost", lAccuracyBoost),
        ("CLAccuracyBoost", CLAccuracyBoost),
        ("kmax", kmax),
        ("k_per_logint", k_per_logint),
        ("camb_grid_reference_boost", camb_grid_reference_boost),
    ):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value) or 0 >= value):
            raise ValueError(f"Invalid {label}={value!r}. Use a positive finite value.")
    if int(k_per_logint) != k_per_logint:
        raise ValueError(f"k_per_logint={k_per_logint}. Use a whole number of samples.")
    k_per_logint = int(k_per_logint)
    if (isinstance(pk_z_refinement, bool) or not isinstance(pk_z_refinement, Real)
            or not np.isfinite(pk_z_refinement) or 1 > pk_z_refinement
            or int(pk_z_refinement) != pk_z_refinement):
        raise ValueError(
            f"pk_z_refinement = {pk_z_refinement}; choose a positive integer.",
        )
    if accuracy_record is not None:
        if type(accuracy_record) is not dict or accuracy_record:
            raise ValueError(
                "accuracy_record must be a fresh empty dict; pass {} to "
                "record the CAMB settings from results.Params."
            )
    # Checking the controls is independent of whether the notebook saves them.
    if explicit_accuracy:
        expected_settings = {
            "AccuracyBoost": CAMBAccuracyBoost,
            "lAccuracyBoost": lAccuracyBoost,
            "k_per_logint": k_per_logint,
            "kmax": kmax,
            "nnu": 3.046,
            "halofit_version": halofit_version,
            "max_eta_k": max(400.0, 18000.0 * lens_potential_accuracy),
        }

    h = H0/100.0
    As = 1e-9*As_1e9
    wa = w0pwa - w
    omegabh2 = omegab*h**2
    # Massive-neutrino share at N_eff=3.046, in omega_nu h^2.
    neutrino_h2 = (mnu*(3.046/3)**0.75)/94.0708
    omegach2 = (omegam - omegab)*h**2 - neutrino_h2
    if not np.isfinite(omegach2) or omegach2 <= 0:
        raise ValueError(
            f"Cold-matter density omega_c h^2={omegach2!r}; require a positive "
            "finite value. Reduce mnu or increase omegam."
        )

    # the overall boost hands one third of its excess over 1 to the
    # CAMB side (AccuracyBoost = 4 doubles it); the CAMB-side settings
    # then scale together
    if explicit_accuracy:
        if 1.0 != AccuracyBoost:
            raise ValueError("Explicit CAMB settings require AccuracyBoost=1.")
        table_boost = CLAccuracyBoost
    else:
        CAMBAccuracyBoost = CAMBAccuracyBoost*(1.0 + (AccuracyBoost-1.0)/3.0)
        lens_potential_accuracy = lens_potential_accuracy*CAMBAccuracyBoost
        grid_boost_delta = CAMBAccuracyBoost - camb_grid_reference_boost
        kmax = kmax*(1.0 + 3*grid_boost_delta)
        k_per_logint = int(k_per_logint) + int(30*grid_boost_delta)
        table_boost = CAMBAccuracyBoost
        if 0 >= kmax or not np.isfinite(kmax) or 1 > k_per_logint:
            raise ValueError(
                f"Scaled CAMB grid has kmax={kmax} and k_per_logint={k_per_logint}. "
                "Increase CAMBAccuracyBoost or supply positive explicit settings."
            )

    if table_boost < 0.4:
        raise ValueError(
            f"CosmoLike table boost={table_boost!r}; require at least 0.4 "
            "for the redshift and k grids. Increase the accuracy boost."
        )

    # Import only after validation so the notebook can first select its CAMB build.
    import camb
    from camb import model

    # the interpolators extrapolate P(k) beyond kmax up to extrap_kmax
    # (1/Mpc), past the end of the k table at 10^2 = 100/Mpc
    extrap_kmax=2.5e2*table_boost

    # Distance and growth need a uniform grid through the galaxy kernels.
    # Scale the interval count with redshift to preserve the low-z spacing.
    # The other two blocks cover the high-z tail and recombination.
    tmp=int(1000 + 250*table_boost)
    intervals_per_three = max(100, int(0.80 * tmp))
    dense_intervals = int(np.ceil(5.0 * intervals_per_three / 3.0))
    z_interp_1D = np.concatenate(
        (
            np.linspace(
                0.0,
                5.0,
                dense_intervals,
                endpoint=False,
            ),
            np.linspace(
                5.0,
                50.1,
                max(100,int(0.40*tmp)),
                endpoint=False,
            ),
            np.linspace(
                1070,
                1100,
                max(50,int(0.10*tmp)),
            ),
        ),
        axis=0,
    )
    len_z_interp_1D = len(z_interp_1D)

    # CosmoLike interpolates ln P linearly in z. Keep dz = 1/(35 m)
    # through the galaxy kernels up to z = 5. The second block covers
    # the high-redshift tail up to 49.99, inside the emulator range.
    #
    # Each doubling of m retains every old node. The dyadic boost
    # (capped at 16) and pk_z_refinement multiply the interval counts
    # in both blocks, giving 175 m + 34 m + 1 nodes in total.
    m = int(min(2**np.ceil(np.log2(max(1.0, CLAccuracyBoost*AccuracyBoost))), 16))
    m = m*int(pk_z_refinement)
    z_interp_2D = np.concatenate(
        (
            np.linspace(
                0,
                5.0,
                175*m,
                endpoint=False,
            ),
            np.linspace(
                5.0,
                49.99,
                34*m + 1,
            ),
        ),
        axis=0,
    )
    len_z_interp_2D = len(z_interp_2D)

    # Request 210 CAMB redshifts with dz = 1/35 up to z = 5. This
    # matches the internal grid at m = 1. Increasing m refines the
    # internal grid without requesting extra redshifts from CAMB.
    z_interp_2D_camb = np.concatenate(
        (
            np.linspace(
                0,
                5.0,
                175,
                endpoint=False,
            ),
            np.linspace(
                5.0,
                49.99,
                35,
            ),
        ),
        axis=0,
    )

    # log10 of k in 1/Mpc (CAMB's units while the tables are filled);
    # shifted to h/Mpc once the tables are evaluated
    log10k_interp_2D = np.linspace(
        -4.99,
        2.0,
        int(1250+250*CLAccuracyBoost*AccuracyBoost),
    )
    len_log10k_interp_2D = len(log10k_interp_2D)

    # only P(k), distances and the growth factor are read from this
    # run: lmax = 10 keeps the CMB part minimal and tau (reionization)
    # enters none of them. nnu = standard_neutrino_neff = 3.046 (all
    # standard neutrinos, no extra radiation) with one massive state is the
    # neutrino content omegach2 assumes; CAMB converts mnu with its
    # own constants, so pars.omnuh2 differs slightly from that share
    pars = camb.set_params(
        H0=H0,
        ombh2=omegabh2,
        omch2=omegach2,
        mnu=mnu,
        omk=0,
        tau=tau,
        As=As,
        ns=ns,
        halofit_version=halofit_version,
        lmax=10,
        AccuracyBoost=CAMBAccuracyBoost,
        lens_potential_accuracy=lens_potential_accuracy,
        num_massive_neutrinos=1,
        nnu=3.046,
        standard_neutrino_neff=3.046,
        accurate_massive_neutrino_transfers=False,
        neutrino_hierarchy="degenerate",
        MassiveNuMethod="Nu_best",
        meffsterile=0.0,
        TCMB=2.7255,
        bbn_predictor="PRIMAT_Yp_DH_ErrorMC_2021.dat",
        Alens=1.0,
        recombination_model="Recfast",
        reionization_model="TanhReionization",
        non_linear_model="Halofit",
        initial_power_model="InitialPowerLaw",
        lSampleBoost=1.0,
        lAccuracyBoost=lAccuracyBoost,
        DoLateRadTruncation=True,
        lens_margin=150,
        k_eta_fac=2.5,
        lens_k_eta_reference=18000.0,
        k_per_logint=k_per_logint,
        kmax = kmax,
    )
    # PPF dark-energy perturbations stay stable when w(a) crosses -1
    pars.set_dark_energy(
        w=w,
        wa=wa,
        dark_energy_model='ppf',
    )
    pars.NonLinear = model.NonLinear_both
    # set_matter_power resets k_per_logint to its own default unless it
    # is passed again here
    pars.set_matter_power(
        redshifts=z_interp_2D_camb,
        kmax=kmax,
        k_per_logint=k_per_logint,
        silent=True,
    )

    if explicit_accuracy:
        _validate_explicit_camb_accuracy(
            actual=_camb_accuracy_values(pars),
            expected=expected_settings,
            source="parameters",
        )

    results = camb.get_results(pars)

    if explicit_accuracy or accuracy_record is not None:
        resolved_settings = _camb_accuracy_values(results.Params)
        if explicit_accuracy:
            _validate_explicit_camb_accuracy(
                actual=resolved_settings,
                expected=expected_settings,
                source="results.Params",
            )
        if accuracy_record is not None:
            accuracy_record.update(resolved_settings)

    # hubble_units=False and k_hunit=False: the interpolators take k
    # in 1/Mpc and return P in Mpc^3; the h conversions happen when
    # the tables are filled
    PKL  = results.get_matter_power_interpolator(
        var1="delta_tot",
        var2="delta_tot",
        nonlinear=False,
        extrap_kmax=extrap_kmax,
        hubble_units = False,
        k_hunit = False,
    )
    # the matter without the massive neutrinos, which free-stream out
    # of halos: sigma(M) of the cb halo field integrates this spectrum
    PKL_cb = results.get_matter_power_interpolator(
        var1="delta_nonu",
        var2="delta_nonu",
        nonlinear=False,
        extrap_kmax=extrap_kmax,
        hubble_units=False,
        k_hunit=False,
    )
    PKNL = results.get_matter_power_interpolator(
        var1="delta_tot",
        var2="delta_tot",
        nonlinear=True,
        extrap_kmax=extrap_kmax,
        hubble_units=False,
        k_hunit=False,
    )

    # PKL.P(z, k) evaluates the interpolator on the full z x k grid at
    # once and returns a 2D table; flatten(order='F') serializes it
    # column by column (Fortran order), the memory layout the compiled
    # interface expects. The added log((H0/100)^3) converts P(k) from
    # Mpc^3 to (Mpc/h)^3.
    lnPL = np.log(PKL.P(z_interp_2D,np.power(10.0, log10k_interp_2D)).flatten(order='F')) + np.log(
        (H0/100.0)**3,
    )
    # the same grid, layout and units for P_cb
    k_grid = np.power(10.0, log10k_interp_2D)
    lnPL_cb = np.log(PKL_cb.P(z_interp_2D, k_grid).flatten(order='F'))
    lnPL_cb = lnPL_cb + np.log((H0/100.0)**3)

    if 1 == non_linear_emul:
        # imported only on this branch: EuclidEmulator2 prints a
        # warning banner at import time, and the halofit-only branch
        # should not pay it
        import euclidemu2
        from scipy.interpolate import interp1d
        params = {
            'Omm'  : omegam,
            'As'   : As,
            'Omb'  : omegab,
            'ns'   : ns,
            'h'    : H0/100.,
            'mnu'  : mnu,
            'w'    : w,
            'wa'   : wa,
        }
        # Use z_interp_2D < 10 as a boolean mask to select just the
        # grid points in the redshift range where EE2 was trained.
        # Retain those grid nodes and request the boost on as many k nodes
        # as the table, from 10^-2.0589 = 8.73e-3 to
        # 10^0.973 = 9.40 h/Mpc
        kbt, tmp_bt = euclidemu2.get_boost(
            params,
            z_interp_2D[10.0 > z_interp_2D],
            10**np.linspace(
                -2.0589,
                0.973,
                len_log10k_interp_2D,
            ),
        )
        bt = np.array(tmp_bt, dtype='float64')
        # interp1d builds a function that linearly interpolates
        # ln(boost) in log10(k), extrapolating linearly beyond the EE2
        # nodes; calling it on the shifted grid resamples ln(boost)
        # onto the table's k nodes in h/Mpc
        tmp = interp1d(
            np.log10(kbt),
            np.log(bt),
            axis=1,
            kind='linear',
            fill_value='extrapolate',
            assume_sorted=True,
        )(log10k_interp_2D-np.log10(H0/100.)) #h/Mpc
        # boolean-mask assignment: every column whose k (in h/Mpc)
        # sits below EE2's trained range gets ln(boost) = 0, a boost
        # of 1, so the nonlinear spectrum equals the linear one there
        # Keep the exact low-k switch; 10**-2.0589 is only its rounded grid end.
        ee2_low_k_hmpc = 8.73e-3
        k_table_hmpc = 10**(log10k_interp_2D-np.log10(H0/100))
        tmp[:,ee2_low_k_hmpc > k_table_hmpc] = 0.0
        lnbt = np.zeros((len_z_interp_2D, len_log10k_interp_2D))
        lnbt[10.0 > z_interp_2D, :] = tmp
        # halofit on every redshift first
        lnPNL = np.log(
            PKNL.P(z_interp_2D, np.power(10.0, log10k_interp_2D)).flatten(order='F'),
        ) + np.log((H0/100.0)**3)
        # on z < 10.0, replace it with the linear spectrum times the
        # EE2 boost. np.where(cond, a, b) picks a where cond is True
        # and b where it is False, row by row: the (z < 10)[:, None]
        # adds a length-1 axis so the z condition broadcasts across
        # every k column of the reshaped tables
        lnPNL = np.where(
            (10 > z_interp_2D)[:,None],
            lnPL.reshape(
                len_z_interp_2D,
                len_log10k_interp_2D,
                order='F',
            ) + lnbt,
            lnPNL.reshape(
                len_z_interp_2D,
                len_log10k_interp_2D,
                order='F',
            ),
        ).ravel(
            order='F',
        )
    elif 2 == non_linear_emul:
        lnPNL = np.log(
            PKNL.P(z_interp_2D, np.power(10.0, log10k_interp_2D)).flatten(order='F'),
        ) + np.log((H0/100.0)**3)
    # only after the tables were evaluated (k in 1/Mpc): shift the k
    # grid to h/Mpc
    log10k_interp_2D = log10k_interp_2D - np.log10(H0/100.)

    # growth factor G(z) = D_*(z) (1 + z), with
    # D_*(z) = sqrt(P(k_*, z)/P(k_*, 0)) read off the total-matter
    # linear P at the one fixed sub-horizon scale k_* = 0.05/Mpc, where
    # P grows as D^2. Same expression as the likelihoods
    # (likelihood/_cosmolike_prototype_base.py).
    #
    # k_* lies well inside the horizon on purpose: at 5e-4/Mpc, about
    # 2 H0/c, CAMB's dark-energy perturbations change the growth at
    # w != -1 (see the likelihoods' comment).
    #
    # One scalar growth table applied at every scale is an approximation
    # wherever growth depends on k (massive neutrinos suppress it below
    # their free-streaming scale). The halo statistics of the cb field
    # read the separate P_cb table instead of rescaling this one.
    #
    # The table is sampled on the dense 1D grid, cut where the 2D grid
    # (the z range of PKL) ends. Cosmolike reads G linearly in z; on the
    # 2D grid (dz ~ 0.03) that read would miss D by up to 9e-5 and the
    # growth rate (the slope of the table) by 1%. PKL is a spline in z
    # through CAMB's transfer redshifts, so the extra nodes ask CAMB for
    # no extra redshifts.
    z_growth = z_interp_1D[z_interp_1D <= z_interp_2D[-1]]
    power_ratio = PKL.P(z_growth, 0.05)/PKL.P(0, 0.05)
    G_growth = np.sqrt(power_ratio)*(1 + z_growth)
    # the table is divided by G at the last 2D node (z = 49.99), just
    # above the last z_growth node; cosmolike divides by G(z = 0) on
    # its side, so D(z = 0) = 1 whatever this constant is
    z_norm = z_interp_2D[-1]
    power_ratio_norm = PKL.P(z_norm, 0.05)/PKL.P(0, 0.05)
    G_growth = G_growth/(np.sqrt(power_ratio_norm)*(1 + z_norm))

    # CAMB returns Mpc; multiplying by h gives Mpc/h
    chi = results.comoving_radial_distance(z_interp_1D) * (H0/100.)

    # omega_nu h^2 as CAMB set it from mnu (one massive state)
    omegan2 = float(pars.omnuh2)

    return (
        log10k_interp_2D,
        z_interp_2D,
        lnPL,
        lnPNL,
        G_growth,
        z_growth,
        z_interp_1D,
        chi,
        omegan2,
        lnPL_cb,
    )
