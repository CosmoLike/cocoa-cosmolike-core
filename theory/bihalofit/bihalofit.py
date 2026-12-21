"""Optional Cobaya Theory adapter for the supplied BiHalofit baseline.

Loading this module does not enable the route. A Cobaya configuration must
explicitly add bihalofit and another component must request
matter_bispectrum. The existing project's direct-CAMB pipeline can use the
same BiHalofitProducer without going through this adapter.

The provider supplies the linear total-matter power, sigma8(z) (its z = 0
value is the fit's amplitude), H0 and the matter composition. The growth
factor D(z) sent to the fit is sqrt(P_lin(z, k)/P_lin(0, k)) at the single
sub-horizon wavenumber of the growth_k option, with D(0) = 1: the same
definition the likelihoods give cosmolike, so the bispectrum grows with
the two-point predictions.

Two provider routes fill Omega_m(z), the matter density fraction of the
fit. With use_emulator = 0 (CAMB) the baryon, CDM and massive-neutrino
fractions come from the provider and are summed; the sum keeps the
provider's expansion and neutrino treatment, and no radiation-free w0-wa
Friedmann equation is reconstructed. With use_emulator = 2 (emulators, no
CAMB) the provider supplies the emulated H(z) and the densities omegam,
omegab and mnu, and Omega_m(z) = omegam (1+z)^3 (H(0)/H(z))^2, every
matter component diluting as (1+z)^3. h-units are converted exactly once
at this boundary: k_physical=h*k, P_h=h^3*P_physical.
"""

import numpy as np
from cobaya.theory import Theory

from .model import BiHalofitProducer, _axis, _integer, fit_redshifts


class bihalofit(Theory):
    """Compute an explicitly requested uniform ln B table from provider arrays.

    The four baseline axes are optional, with the same meanings as
    BiHalofitProducer and default counts of (49, 193, 97, 33). background_z
    defaults to 125 uniform samples from zero through the baseline maximum
    redshift. Supply it explicitly when the C model uses a different grid.
    power_k is an optional h/Mpc sampling axis; the default covers 1e-5..1e3
    with 256 logarithmic samples. kmax_boltzmann=5 is the provider's actual
    transfer-computation limit in 1/Mpc, independent of that output grid.
    Higher k is the power interpolator's explicit power-law extension.

    Refinement controls retain the Python/C comparison defaults. None is a
    declaration that a survey data vector or Fisher derivative has converged.
    """

    baseline_z = None
    baseline_logk = None
    baseline_logu = None
    baseline_v = None
    baseline_nz = 49
    baseline_nk = 193
    baseline_nu = 97
    baseline_nv = 33
    baseline_zmax = 3.1
    baseline_logk_min = -18.0
    baseline_logk_max = 12.0
    baseline_logu_min = -24.0
    background_nz = 125
    power_nk = 256
    background_z = None
    power_k = None
    baseline_boost = 1
    baseline_domain = "error"
    block_size = 65536
    fit_nz = 33
    table_boost = 8
    source_readers = False
    variance_nodes = 1000
    slope_nodes = 2000
    radius_rtol = 1.0e-5
    # A float64 value at every (z,k,u,v) costs 49*193*97*33*8 bytes.
    # MCMC can skip a second pass over those 231 MiB for the output hash.
    # Set true for an exported, fully hashed native-input record.
    native_input_hash = False
    # False requests the Python equations for independent comparison.
    use_native_table = True
    # Only the native table fill uses these workers. None selects the
    # first OMP_NUM_THREADS level, or one worker when it is unset.
    omp_threads = None
    kmax_boltzmann = 5.0
    variance_source = "local"
    variance_module = None
    variance_growth = "factorized"
    variance_accuracy = None
    # 0: CAMB provider fractions Omega_X(z); 2: no CAMB (EMUL2), Omega_m(z)
    # from the emulated H(z), omegam and mnu.
    use_emulator = 0
    # wavenumber [1/Mpc] of the growth D(z) = sqrt(P(z, k)/P(0, k)), as in
    # the likelihoods (lsst_y1 growth_k).
    growth_k = 0.05

    def initialize(self):
        """Own explicit geometry before asking the provider for any products."""
        if self.use_emulator not in (0, 2):
            raise ValueError("bihalofit use_emulator must be 0 (CAMB) or 2 (EMUL2).")
        if self.variance_source not in ("local", "shared"):
            raise ValueError("variance_source must be local or shared.")
        if "shared" == self.variance_source:
            if not isinstance(self.variance_module, str) or not self.variance_module:
                raise ValueError(
                    "Shared variance requires a variance_module import name.",
                )
        if self.variance_growth not in ("factorized", "evolving"):
            raise ValueError("variance_growth must be factorized or evolving.")
        if not isinstance(self.native_input_hash, bool):
            raise ValueError("native_input_hash must be a boolean.")
        if "local" == self.variance_source and "factorized" != self.variance_growth:
            raise ValueError("Evolving variance requires the shared engine.")
        if "local" == self.variance_source and self.variance_accuracy is not None:
            raise ValueError("variance_accuracy requires the shared engine.")
        if (not np.isscalar(self.growth_k) or not np.isfinite(self.growth_k)
                or 0.0 >= self.growth_k):
            raise ValueError("growth_k must be finite and positive.")
        self.power_nk = _integer(
            value=self.power_nk,
            name="power_nk",
            minimum=4,
        )
        self.background_nz = _integer(
            value=self.background_nz,
            name="background_nz",
            minimum=4,
        )
        if "shared" == self.variance_source:
            import importlib
            from .variance import SharedVariance

            compiled = importlib.import_module(name=self.variance_module)
            self._variance_engine = SharedVariance(
                compiled=compiled,
                reset_core=False,
            )
        else:
            from .variance import ReferenceVariance

            self._variance_engine = ReferenceVariance()
        if self.baseline_z is None:
            self.baseline_z = np.linspace(
                start=0.0,
                stop=self.baseline_zmax,
                num=self.baseline_nz,
            )
        if self.baseline_logk is None:
            self.baseline_logk = np.linspace(
                start=self.baseline_logk_min,
                stop=self.baseline_logk_max,
                num=self.baseline_nk,
            )
        if self.baseline_logu is None:
            self.baseline_logu = np.linspace(
                start=self.baseline_logu_min,
                stop=0.0,
                num=self.baseline_nu,
            )
        if self.baseline_v is None:
            self.baseline_v = np.linspace(
                start=0.0,
                stop=1.0,
                num=self.baseline_nv,
            )
        self._producer = BiHalofitProducer(
            z=self.baseline_z,
            logk=self.baseline_logk,
            logu=self.baseline_logu,
            v=self.baseline_v,
            boost=self.baseline_boost,
            domain=self.baseline_domain,
            block_size=self.block_size,
            use_native_table=self.use_native_table,
            omp_threads=self.omp_threads,
        )
        redshift = self.background_z
        if redshift is None:
            redshift = np.linspace(
                start=0.0,
                stop=self._producer.z[-1],
                num=self.background_nz,
            )
        self._background_z = _axis(values=redshift, name="background_z")
        if 0.0 != self._background_z[0]:
            raise ValueError("bihalofit background_z must begin at zero.")
        if self._background_z[-1] < self._producer.z[-1]:
            raise ValueError("Background must cover all baseline redshifts.")
        if self.power_k is None:
            log10k = np.linspace(
                start=-5.0,
                stop=3.0,
                num=self.power_nk,
            )
            self._power_k = 10.0**log10k
        else:
            self._power_k = _axis(values=self.power_k, name="power_k")
        if 0.0 >= self._power_k[0]:
            raise ValueError("bihalofit power_k must be positive.")
        self.fit_nz = _integer(
            value=self.fit_nz,
            name="fit_nz",
            minimum=4,
        )
        if not np.isfinite(self.kmax_boltzmann) or 0.0 >= self.kmax_boltzmann:
            raise ValueError("kmax_boltzmann must be finite and positive.")
        fit_z = fit_redshifts(
            zmax=self._background_z[-1],
            fit_nz=self.fit_nz,
            source_readers=self.source_readers,
        )
        # Use the same uniform background axis as the projection. The
        # coefficient fit interpolates it with its usual uniform reader.
        self._omega_z = self._background_z
        self._fit_z = fit_z

    def get_requirements(self):
        """Declare the cosmology dependencies for Cobaya cache validation."""
        if 2 == self.use_emulator:
            return {
                "ns": None,
                "H0": None,
                "omegam": None,
                "omegab": None,
                "mnu": None,
                "Hubble": {"z": self._omega_z.tolist()},
                "sigma8_z": {"z": [0.0]},
                "Pk_interpolator": {
                    "z": self._background_z.tolist(),
                    "k_max": float(self.kmax_boltzmann),
                    "nonlinear": False,
                    "vars_pairs": [["delta_tot", "delta_tot"]],
                },
            }
        return {
            "ns": None,
            "Hubble": {"z": [0.0]},
            "sigma8_z": {"z": [0.0]},
            "Omega_b": {"z": self._omega_z.tolist()},
            "Omega_cdm": {"z": self._omega_z.tolist()},
            "Omega_nu_massive": {"z": self._omega_z.tolist()},
            "Pk_interpolator": {
                "z": self._background_z.tolist(),
                "k_max": float(self.kmax_boltzmann),
                "nonlinear": False,
                "vars_pairs": [["delta_tot", "delta_tot"]],
            },
        }

    def get_can_provide(self):
        """Name the baseline and matching background products for consumers."""
        return ["matter_bispectrum", "matter_bispectrum_background"]

    def calculate(
        self,
        state,  # Cobaya state receiving the calculated theory result
        want_derived=True,  # request for derived theory parameters
        **params_values_dict,  # cosmological parameter values supplied by Cobaya
    ):
        """Build from one provider state and save independently owned arrays."""
        if 2 == self.use_emulator:
            hubble = np.asarray(
                self.provider.get_Hubble(
                    z=self._omega_z,
                    units="km/s/Mpc",
                ),
                dtype=np.float64,
            )
            if (hubble.shape != self._omega_z.shape
                    or np.any(~np.isfinite(hubble)) or np.any(0.0 >= hubble)):
                raise ValueError("The provider must supply positive H(z).")
            hubble0 = float(self.provider.get_param("H0"))
            if not np.isfinite(hubble0) or 0.0 >= hubble0:
                raise ValueError("The provider must supply one positive H0.")
            little_h = hubble0 / 100.0
        else:
            hubble = np.asarray(
                self.provider.get_Hubble(
                    z=np.asarray([0.0]),
                    units="km/s/Mpc",
                ),
                dtype=np.float64,
            )
            if 1 != hubble.size or not np.isfinite(hubble[0]) or 0.0 >= hubble[0]:
                raise ValueError("The provider must supply one positive H0.")
            little_h = float(hubble[0]) / 100.0
        physical_k = little_h * self._power_k
        interpolator = self.provider.get_Pk_interpolator(
            var_pair=("delta_tot", "delta_tot"),
            nonlinear=False,
            extrap_kmin=float(physical_k[0]),
            extrap_kmax=max(float(self.kmax_boltzmann),
                            1.01 * float(physical_k[-1])),
        )
        linear0 = np.asarray(interpolator.P(z=0.0, k=physical_k),
                             dtype=np.float64) * little_h**3
        # Only sigma8 at z = 0 enters the fit; growth comes from P(z, k).
        sigma = np.asarray(self.provider.get_sigma8_z(z=np.array([0.0])),
                           dtype=np.float64)
        if (sigma.shape != (1,)
                or np.any(~np.isfinite(sigma)) or np.any(0.0 >= sigma)):
            raise ValueError("The provider must supply positive sigma8(z).")
        if 2 == self.use_emulator:
            # Omega_m(z) = omegam (1+z)^3 (H(0)/H(z))^2, as the des_3pcf
            # likelihood computes it.
            omega_m = float(self.provider.get_param("omegam"))
            omega_b0 = float(self.provider.get_param("omegab"))
            # Convert the neutrino mass sum in eV to Omega_nu h^2 using
            # the CAMB thermal factor for N_eff=3.046 and the 94.0708 eV
            # mass-to-density coefficient, as in the likelihood YAML.
            omega_nu_h2 = (self.provider.get_param("mnu")
                           * (3.046 / 3.0)**0.75 / 94.0708)
            matter = omega_m * (1.0 + self._omega_z)**3 * (hubble[0] / hubble)**2
        else:
            omega_b = np.asarray(
                self.provider.get_Omega_b(z=self._omega_z),
                dtype=np.float64,
            )
            omega_cdm = np.asarray(
                self.provider.get_Omega_cdm(z=self._omega_z),
                dtype=np.float64,
            )
            omega_nu = np.asarray(
                self.provider.get_Omega_nu_massive(z=self._omega_z),
                dtype=np.float64,
            )
            for name, fraction in (
                ("baryons", omega_b),
                ("CDM", omega_cdm),
                ("massive neutrinos", omega_nu),
            ):
                if (fraction.shape != self._omega_z.shape
                        or np.any(~np.isfinite(fraction))
                        or np.any(0.0 > fraction)):
                    raise ValueError(f"Invalid provider {name} fractions.")
            matter = omega_b + omega_cdm + omega_nu
            omega_b0 = float(omega_b[0])
            omega_nu_h2 = float(omega_nu[0]) * little_h**2
        # D(z) = sqrt(P(z, k)/P(0, k)) at k = growth_k, D(0) = 1, the growth
        # the des_3pcf likelihood gives the Map3 model.
        power = np.asarray(
            interpolator.P(
                z=self._background_z,
                k=np.array([self.growth_k]),
            ),
        )
        if (power.shape != (self._background_z.size, 1)
                or not np.all(np.isfinite(power)) or np.any(0.0 >= power)):
            raise ValueError(
                "The provider must supply positive finite growth power.",
            )
        power = power[:, 0]
        tables = {
            "k": self._power_k,
            "p_linear0": linear0,
            "z": self._background_z,
            "growth": np.sqrt(power / power[0]),
            "omega_m_redshift": self._omega_z,
            "omega_m_z": matter,
            "ns": float(self.provider.get_param("ns")),
            "sigma8": float(sigma[0]),
        }
        variance = None
        variance_record = None
        if "shared" == self.variance_source:
            tables["omega_m"] = float(tables["omega_m_z"][0])
            if "evolving" == self.variance_growth:
                tables["p_linear"] = np.asarray(
                    interpolator.P(z=self._background_z, k=physical_k),
                    dtype=np.float64,
                ) * little_h**3
            parameters = {
                "omega_b": omega_b0,
                "h": little_h,
            }
            metadata = {"omega_nu_h2": omega_nu_h2}
            snapshot, variance_record = self._variance_engine.prepare(
                tables=tables,
                parameters=parameters,
                metadata=metadata,
                z=self._fit_z,
                accuracy=self.variance_accuracy,
                growth_mode=self.variance_growth,
            )
            variance = {}
            for name in (
                "z",
                "rnl",
                "neff",
                "sigma8",
            ):
                variance[name] = snapshot[name]
        normalization = 1.0
        if "local" == self.variance_source:
            (
                variance,
                normalization,
                variance_record,
            ) = self._variance_engine.prepare(
                tables=tables,
                fit_nz=self.fit_nz,
                table_boost=self.table_boost,
                source_readers=self.source_readers,
                variance_nodes=self.variance_nodes,
                slope_nodes=self.slope_nodes,
                radius_rtol=self.radius_rtol,
            )
            tables["p_linear0"] = tables["p_linear0"] * normalization
        baseline = self._producer.prepare(
            tables=tables,
            fit_nz=self.fit_nz,
            table_boost=self.table_boost,
            source_readers=self.source_readers,
            variance_nodes=self.variance_nodes,
            slope_nodes=self.slope_nodes,
            radius_rtol=self.radius_rtol,
            variance=variance,
            native_input_hash=self.native_input_hash,
        )
        # The reference fit's finite k integral has a documented scalar
        # normalization. Record it explicitly for the matching linear-IA
        # spectrum; ordinary CAMB power for two-point TATT is unchanged.
        # Copy the mapping and record before adding adapter-specific metadata.
        baseline = dict(baseline)
        baseline["metadata"] = dict(baseline["metadata"])
        baseline["metadata"]["linear_power_normalization"] = normalization
        state["matter_bispectrum"] = baseline
        state["bihalofit_variance_record"] = variance_record
        state["matter_bispectrum_background"] = {
            "z": baseline["background_z"],
            "omega_m_z": baseline["background_omega_m_z"],
        }
        return True

    def get_matter_bispectrum(self):
        """Return the immutable full-B table for the active cached state."""
        return self.current_state["matter_bispectrum"]

    def get_matter_bispectrum_background(self):
        """Return a new mapping of the independently owned background arrays."""
        return dict(self.current_state["matter_bispectrum_background"])
