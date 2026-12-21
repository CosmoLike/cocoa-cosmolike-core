REFERENCE — the one place in this skill that says which file holds what.
Every other skill file names code by its functions, types and symbols and
points here when a location is needed.

# Code map of cosmolike_core

Paths are relative to the repository root. Each row is one file or one
`.c`/`.h` (`.cpp`/`.hpp`) pair, with what it computes and the main names
a grep finds (public and file-static). The physics is in the README of
each folder; this map only locates code.

- Find the current file of a name:
  `git grep -n -w <name> -- cosmolike shared_test_units cosmolike_notebook_utils`.
- A change that moves, splits, merges or renames a file updates this map
  in the same change and then runs `python3 .claude/skills/cosmolike-dev/references/check_skill_paths.py` from
  the cosmolike_core root (SKILL.md, "Code names, not file paths"). Its
  list 4 checks that every name of a row occurs in that row's files.

## 1. Core C files (`cosmolike/`)

Physics: `cosmolike/README.md` (sections "C files", "Galaxy and halo
physics", "Physical scale cuts", "Galaxy clustering with thin lens bins").

| File | Computes | Main names |
|---|---|---|
| `cosmolike/cosmo3D.c`, `.h` | Background, growth, linear/cb/nonlinear power read from the supplied tables, FFTLog mass variances | `growfac`, `growfac_all`, `f_growth`, `chi`, `a_chi`, `hoverh0`, `p_lin`, `p_lin_cb`, `p_nonlin`, `Pdelta`, `sigma2`, `sigma2_field`, `dlnsigma_dlnm_field`, `sigma8_matter`, `sigma2_fields_build`, `reset_variance_tables` |
| `cosmolike/redshift_spline.c`, `.h` | Lens/source n(z), photo-z shifts, lensing efficiencies, a-ranges, bin-pair maps | `nz_source_photoz`, `nz_lens_photoz`, `zmean`, `g_tomo`, `g2_tomo`, `g_lens`, `amin_lens`, `amax_lens`, `amin_source`, `amax_source`, `ZL`, `ZS`, `Z1`, `Z2`, `N_ggl`, `N_shear` |
| `cosmolike/radial_weights.c`, `.h` | Radial kernels of the projections | `W_gal`, `W_source`, `W_kappa`, `W_mag`, `W_RSD`, `f_rsd`, `W_y` |
| `cosmolike/cosmo2D.c`, `.h` | Limber spectra, real-space bin averages, Legendre sums, Limber cosmology nodes, the gg cross pairs (`[SECTION] CROSS-BIN`), the gg k window, the Limber match of the nonlinear Kaiser rows | `C_ss_tomo_limber`, `C_gs_tomo_limber`, `C_gg_tomo_limber`, `xi_pm_tomo`, `w_gammat_tomo`, `w_gg_tomo`, `legendre_sums`, `cosmo_nodes`, `CN_GROWFAC`, `create_cosmo_nodes`, `create_cosmo_nodes_lens`, `nl_kaiser_limber`, `dC_ss_dlnk_tomo_limber_work`, `C_gg_cross_tomo_limber_work`, `gg_pair_glrule`, `set_gg_cross_pairs`, `set_gg_kwindow`, `unset_gg_kwindow`, `gg_kwin_pass` |
| `cosmolike/cosmo2D_scuts.c`, `.h` | Scale-cut diagnostics: shear response functions and the IR/UV split | `RF_xi_tomo_limber_work`, `RF_C_ss_tomo_limber_work`, `dlnxi_dlnk_pm_tomo`, `C_gg_kwindow_tomo_ells`, `gg_scale_cuts_tomo_ells_work`, `C_ss_kwindow_tomo_ells`, `C_gs_kwindow_tomo_ells`, `w_gg_kwindow_tomo`, `w_gg_scale_cuts_tomo_work` |
| `cosmolike/bias.c`, `.h` | Galaxy-bias coefficients and their redshift dependence | `gb1`, `gb2`, `gbs2`, `gb3`, `gbmag`, `gbK`, `galpha2`, `gsel` |
| `cosmolike/IA.c`, `.h` | Intrinsic-alignment amplitudes (NLA/TATT) | `IA_A1_Z1`, `IA_A1_Z1Z2`, `IA_A2_Z1Z2`, `IA_BTA_Z1Z2` |
| `cosmolike/pt_cfastpt.c`, `.h` | C-FAST-PT tables of one-loop bias, IA and Kaiser templates | `get_FPT_bias`, `get_FPT_IA`, `get_FPT_kaiser`, `set_FPT_bias_from_python`, `set_FPT_IA_from_python`, `FPT_bias_tables`, `FPT_IA_tables` |
| `cosmolike/baryons.c`, `.h` | Baryonic power-ratio tables | `init_baryons`, `init_baryons_from_hdf5_file`, `reset_bary_struct` |
| `cosmolike/basics.c`, `.h` | Allocators, interpolation, house splines, FFT sizes | `malloc1d` ... `malloc4d`, `malloc3d_ptr`, `calloc1d`, `zero2d`, `spline_coeffs_uniform`, `spline2d_upsample_uniform`, `akima_upsample_uniform`, `interpol1d`, `interpol2d`, `piecewise_index`, `next_fft_size`, `hankel_kernel_FT` |
| `cosmolike/simd4.h` | Shared four-lane multiply-add, multiply-subtract and horizontal sum helpers | `cosmo_fmadd4`, `cosmo_fnmadd4`, `cosmo_fmsub4`, `cosmo_hsum4` |

## 2. Shared state (`cosmolike/structs.c`, `.h`)

| Kind | Names |
|---|---|
| Global structs (type) | `like` (`likepara`), `cosmology` (`cosmopara`), `tomo` (`tomopara`), `redshift` (`redshiftparams`), `survey` (`sur`), `nuisance` (`nuisanceparams`), `limits` (`const lim`), `Ntable` (`Ntab`), `FPTbias`, `FPTIA`, `FPTkaiser` (`FPT`) |
| Engine switches and lists | `gg_kwin` (`gg_kwinpara`), `gg_cross_npairs`, `include_HOD_GX`, `include_halo_IA`, `use_lowrank_DD_GG`, `lowrank_DD_GG_nrank`, `lowrank_DD_GG_lmax`, `use_nonlinear_kaiser_GG` |
| Getters | `get_include_HOD_GX`, `get_include_halo_IA`, `get_use_lowrank_DD_GG`, `get_use_nonlinear_kaiser_GG`, `get_gg_cross_npairs`, `get_gg_cross_bins_i`, `get_gg_cross_bins_j` |
| Resets | `reset_core_structs`, `reset_like_struct`, `reset_cosmology_struct`, `reset_tomo_struct`, `reset_redshift_struct`, `reset_survey_struct`, `reset_nuisance_struct`, `reset_Ntable_struct`, `reset_gg_cross_pairs`, `reset_gg_kwin_struct`, `reset_cosmo2D_switches` |

`initial_setup` (Section 3) calls `reset_core_structs` for the shared C
state. This resets the survey along with the other model inputs, checks
the fixed physical bounds with `check_limits_struct` and restores the
numerical defaults. `reset_cosmology_struct` releases the variance
workspaces and restores `cosmology.pdelta_runmode` to `"Halofit"` and
`cosmology.pdelta_dispatch_type` to `-1`. Changing the mode through
`init_cosmo_runmode` clears the saved selection with `reset_pdelta_dispatch`
and refreshes `cosmology.random`.

`initial_setup` also calls `reset_bary_struct` and `reset_FPT_from_python`,
resets the `IP` and `BaryonScenario` singletons and sets the `PointMass`
vector to empty.

`reset_Ntable_struct` advances `ntable_reset_epoch`. Each grid captures
its unboosted size on first use in the new setup. The lens and source
setters also use this counter to invalidate their photo-z choices.
Each project's `init_accuracy_boost` checks the controls, applies the domain
updates and refreshes `Ntable.random` once. The standalone CMB and
cluster setters refresh the key themselves.

The CMB and cluster modules keep their own structs (`cmb`, `cluster`) in
`structs_cmb` and `structs_cluster` (Sections 6.3 and 6.4).

## 3. C++ production interfaces (`cosmolike/*_interface.cpp`, `.hpp`)

Namespace `cosmolike_interface`. Each project's `interface/interface.cpp`
registers these functions with pybind11. Physics and setter lists:
`cosmolike/README.md` (section "C++ production interfaces").

| File | Sets up | Main names |
|---|---|---|
| `cosmolike/generic_interface.cpp`, `.hpp` | Model setup, data-vector layout, mask, data, covariance, chi2, baryon PCs, shear calibration | `initial_setup`, `validate_accuracy_boost`, `cosmology_column`, `init_probes`, `init_survey`, `init_binning_fourier`, `init_binning_real_space`, `compute_3x2pt`, `DataVectorLayout`, `IP`, `PointMass`, `get_chi2`, `compute_baryon_pcas`, `set_nuisance_shear_calib` |
| `cosmolike/basics_interface.cpp`, `.hpp` | Helpers shared by every interface | `read_table`, `RandomNumber`, `ScopedSerialAlgebra`, `set_blas_single_threaded`, `almost_equal`, `checked_grid_nodes` |
| `cosmolike/cosmo3D_interface.cpp`, `.hpp` | Cosmology, distances, growth, power tables and Gaussian variance grids | `set_cosmological_parameters`, `set_distances`, `set_growth`, `set_linear_power_spectrum`, `set_linear_power_spectrum_cb`, `set_non_linear_power_spectrum`, `init_cosmo_runmode`, `apply_cosmo3D_accuracy_boost` |
| `cosmolike/cosmo2D_interface.cpp`, `.hpp` | Limber choices, multipole grids and probe quadrature | `init_adopt_limber_gg`, `init_adopt_limber_gs`, `init_ntable_lmax`, `apply_cosmo2D_accuracy_boost` |
| `cosmolike/pt_cfastpt_interface.cpp`, `.hpp` | FAST-PT grids and Python tables | `set_IA_PS`, `set_bias_PS`, `init_fastpt_refinement`, `get_fastpt_nodes`, `apply_pt_cfastpt_accuracy_boost`, `init_fpt_internal_boost`, `init_cfastpt_diagnostic_grid` |
| `cosmolike/bias_interface.cpp`, `.hpp` | Bias model and nuisances | `init_bias`, `init_include_HOD_GX`, `set_nuisance_nonlinear_bias`, `set_nuisance_magnification_bias`, `set_nuisance_bias_alpha2`, `set_nuisance_bias_selection` |
| `cosmolike/IA_interface.cpp`, `.hpp` | IA model and amplitudes | `init_IA_fastpt`, `set_nuisance_IA`, `init_include_halo_IA` |
| `cosmolike/baryons_interface.cpp`, `.hpp` | Baryon scenarios and PCs | `BaryonScenario`, `init_baryons_contamination`, `set_pcs` |
| `cosmolike/redshift_spline_interface.cpp`, `.hpp` | n(z) samples, photo-z conventions, pair lists and lensing efficiency | `set_lens_sample`, `set_source_sample`, `init_redshift_distributions_from_files`, `init_photoz_conventions`, `init_photoz_histogram_akima`, `init_ntomo_powerspectra`, `init_ggl_exclude`, `init_gg_cross_pairs`, `set_nuisance_shear_photoz`, `set_nuisance_clustering_photoz`, `set_nuisance_clustering_photoz_stretch`, `apply_redshift_spline_accuracy_boost`, `init_lensing_efficiency_refinement` |

The non-Limber, CMB, cluster, pk_1loop, 3PCF and covariance interfaces
are in their module folders (Section 6).

## 4. C++ notebook wrappers (`cosmolike/*_wrapper.cpp`, `.hpp`)

Armadillo inputs and outputs for Jupyter; rules in SKILL.md ("Notebook
C++ wrappers"). Physics: `cosmolike/README.md` (section "C++ wrappers
for Python notebooks").

| File | Exposes | Main names |
|---|---|---|
| `cosmolike/cosmo2D_wrapper.cpp`, `.hpp` | Angular spectra, correlations, bin maps | `C_ss_tomo_limber_cpp`, `C_gs_tomo_limber_cpp`, `C_gg_tomo_cpp`, `C_gg_tomo_limber_cpp`, `w_gammat_tomo_cpp`, `w_gg_tomo_cpp`, `get_binning_real_space` |
| `cosmolike/cosmo3D_wrapper.cpp`, `.hpp` | Growth and power | `growfac_cpp`, `p_lin_cpp`, `Pdelta_cpp` |
| `cosmolike/pt_cfastpt_wrapper.cpp`, `.hpp` | Raw P13 radial kernels, native IA, bias and Kaiser tables at z = 0, and IA templates at one scale factor | `bind_pt_cfastpt`, `get_cfastpt_IA_table_cpp`, `get_cfastpt_bias_table_cpp`, `get_cfastpt_kaiser_table_cpp`, `get_cfastpt_IA_kernels_cpp`, `FPT_IA_templates_cpp` |
| `cosmolike/bias_wrapper.cpp`, `.hpp` | One-loop bias templates at one a | `FPT_bias_templates_cpp` |
| `cosmolike/cosmo2D_scuts_wrapper.cpp`, `.hpp` | Response functions, IR/UV split | `RF_C_ss_tomo_limber_cpp`, `RF_xi_tomo_limber_cpp`, `C_gg_kwindow_tomo_cpp`, `C_gg_kwindow_white_noise_cpp`, `gg_scale_cuts_tomo_cpp`, `ss_scale_cuts_tomo_cpp`, `gs_scale_cuts_tomo_cpp`, `w_gg_scale_cuts_tomo_cpp` |

The diagnostic in `shared_test_units/fastpt_kernels.py` compares C and
Python FAST-PT at fixed linear power. Use an isolated session. Reading a
native table can replace a Python-installed table, so reinstall the
corresponding Python rows before requesting them again with `IA_code = 1`.

The halo-model wrappers are in Section 5; module wrappers are in their
module tables (Section 6).

## 5. Halo model (`cosmolike/halo_model/`)

No README in the folder; physics: `cosmolike/README.md` (section "Galaxy
and halo physics").

| File | Computes | Main names |
|---|---|---|
| `cosmolike/halo_model/halo_interface.cpp`, `.hpp` | Halo grids and satellite alignment multipoles | `init_ntable_nm_internal`, `init_ntable_halo_ia_lmax`, `apply_halo_accuracy_boost` |
| `cosmolike/halo_model/halo.c`, `.h` | Mass function, halo bias, concentration, HOD tables, galaxy spectra, warm-up; the option macros of the mass function, bias, concentration and halo field (header) | `fnu`, `hb1nu`, `hb1nu_core`, `bias_norm`, `tinker_alpha`, `conc`, `u_nfw_c`, `dlognudlogm`, `set_HOD`, `ngal`, `bgal`, `hod_tables`, `hod_bgal_direct`, `p_gm`, `p_gg`, `halo_warmup`, `ln_k_spline_upsample`, `nfw_table`, `HMF_TINKER_2010`, `HMF_TINKER_2008`, `HALO_BIAS_TINKER_2010`, `HALO_BIAS_SHETH_MO_TORMEN_2001`, `CONCENTRATION_BHATTACHARYA_2013`, `CONCENTRATION_DUFFY_2008`, `HALO_FIELD_MATTER`, `HALO_FIELD_CB` |
| `cosmolike/halo_model/halo_ia.c`, `.h` | Halo-model IA (Fortuna et al.) | `ia_f_red_central`, `ia_window_2h`, `ia_p1h_II`, `ia_p1h_dI`, `ia_tables` |
| `cosmolike/halo_model/halo_profile.c`, `.h` | Truncated-NFW f/G table and its SIMDe readers (the header holds them) | `nfw_profile_prepare`, `nfw_profile_reset`, `nfw_u`, `nfw_um`, `nfw_pos`, `nfw_fg_read`, `nfw_sincos4`, `NFW_TMIN`, `NFW_TASY` |
| `cosmolike/halo_model/halo_shared.h` | Declarations shared only by `halo.c` and `halo_ia.c` | `fnu_core`, `fnu_params_at`, `fnu_shape`, `tinker_alpha`, `halo_warmup`, `nfw_table`, `ln_k_spline_upsample` |
| `cosmolike/halo_model/halo_wrapper.cpp`, `.hpp` | Notebook halo quantities | `p_gm_cpp`, `p_gg_cpp`, `set_HOD_cpp` |
| `cosmolike/halo_model/halo_ia_wrapper.cpp`, `.hpp` | Notebook halo-model IA | `ia_f_red_central_cpp`, `ia_window_2h_cpp`, `ia_p1h_II_cpp`, `ia_p1h_dI_cpp`, `set_nuisance_ia_halo_cpp` |

## 6. Module folders

### 6.1 Non-Limber projections (`cosmolike/nonlimber/`)

Physics: `cosmolike/nonlimber/README.md`.

| File | Computes | Main names |
|---|---|---|
| `cosmolike/nonlimber/cosmo2D_nonlimber.c`, `.h` | FFTLog phases shared by both routes, nonlinear Kaiser rows, early-exit tolerances, Fourier cross-pair block and its stash | `cfftlog_ells_p1`, `cfftlog_ells_p2`, `cfftlog_ells_p2_lowrank`, `nl_kaiser_rows`, `nl_kaiser_loop`, `nl_kaiser_templates_block`, `set_nonlinear_kaiser_GG`, `nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`, `C_gg_cross_tomo_ells`, `ggx_stash_store`, `ggx_stash_key` |
| `cosmolike/nonlimber/cosmo2D_nonlimber_fkem.c`, `.h` | FKEM route for gg and gs, FKEM cross pairs | `C_cl_tomo`, `C_gg_tomo_ells`, `C_gs_tomo`, `C_gs_tomo_ells`, `C_cl_tomo_core`, `C_gs_tomo_core`, `C_cl_tomo_fkem_pairs_core` |
| `cosmolike/nonlimber/cosmo2D_nonlimber_svd.c`, `.h` | Low-rank gg route (`[SECTION] LOW-RANK`), white-noise correction of the k window | `set_lowrank_DD_GG`, `C_cl_tomo_lowrank`, `C_gg_tomo_lowrank_ells`, `C_gg_kwindow_white_noise_ells` |
| `cosmolike/nonlimber/cosmo2D_nonlimber_interface.cpp`, `.hpp` | Non-Limber controls | `init_nonlimber_accuracy_boost`, `init_nonlimber_tolerance`, `init_nonlimber_zmax`, `init_lmax_nonlimber`, `init_lowrank_nonlimber_gg`, `set_nl_nchi`, `apply_nonlimber_accuracy_boost` |

### 6.2 Covariances (`cosmolike/covariances/`)

Physics and layering: `cosmolike/covariances/README.md`; skill records:
`covariance_overview.md`.

| File | Computes | Main names |
|---|---|---|
| `cosmolike/covariances/spectra_cov.c`, `.h` | Radial geometry, windows, all-pairs Limber, non-Limber, one-loop bias and TATT spectra | `limber_spectra_cov`, `nonlimber_spectra_cov`, `nonlimber_pairs_cov`, `apply_nonlimber_cov`, `apply_svd_gg_cov`, `oneloop_bias_spectra_cov`, `tatt_spectra_cov`, `fftlog_execute_cov`, `power_rows_cov`, `tree_averages_logk_cov` |
| `cosmolike/covariances/gaussian_cov.c`, `.h` | Gaussian Wick terms, projection, pair areas, pair noise, matrix drivers | `gaussian_wick_cov`, `gaussian_project_cov`, `annulus_pair_area_cov`, `gaussian_noise_pair_cov`, `gaussian_matrix_cov`, `connected_matrix_cov`, `realspace_operator_cov`, `bandpower_operator_cov`, `mask_pair_area_cov` |
| `cosmolike/covariances/nongaussian_cov.c`, `.h` | Halo moments, tree averages, trispectrum, SSC responses | `halo_moments_cov`, `halo_response_cov`, `halo_trispectrum_cov`, `tree_averages_cov`, `ssc_mask_variance_cov`, `ssc_shell_response_cov` |
| `cosmolike/covariances/cluster_cov.c`, `.h` | Cluster count shells, halo samples, moments, spectra | `counts_shell_cluster_cov`, `halo_samples_cluster_cov`, `moments_cluster_cov`, `limber_cluster_cov`, `cluster_nonlimber_cov` |
| `cosmolike/covariances/*_interface_cov.cpp`, `.hpp` (spectra, gaussian, nongaussian, cluster) | Production bindings (NumPy storage) | `bind_covariance_production`, `bind_production_gaussian_cov`, `bind_production_nongaussian_cov`, `bind_production_cluster_cov`, `covariance_cluster_halo_samples` |
| `cosmolike/covariances/*_wrapper_cov.cpp`, `.hpp` (same four) | Notebook bindings (Armadillo) | `bind_covariance_spectra_notebook`, `bind_covariance_gaussian_notebook`, `bind_covariance_nongaussian_notebook`, `bind_covariance_cluster_notebook`, `covariance_cluster_halo_samples_cpp` |
| `cosmolike/covariances/dimensions_cov.hpp` | Shared production and notebook checks | `checked_count_cov`, `require_angle_edges_cov`, `require_scale_edges_cov`, `require_quadrature_cov`, `require_raw_mask_cov`, `require_finite_shift_cov` |
| `cosmolike/covariances/notebook_bindings_cov.hpp` | NumPy-to-Armadillo copy helper | `notebook_input_cov` |

### 6.3 CMB lensing (`cosmolike/cmb_data_vector/`)

Physics: `cosmolike/cmb_data_vector/README.md`.

| File | Computes | Main names |
|---|---|---|
| `cosmolike/cmb_data_vector/structs_cmb.c`, `.h` | The `cmb` struct (`CMBparams`) | `cmb`, `reset_cmb_struct` |
| `cosmolike/cmb_data_vector/redshift_spline_cmb.c`, `.h` | CMB lensing efficiency | `g_cmb` |
| `cosmolike/cmb_data_vector/radial_weights_cmb.c`, `.h` | CMB convergence kernel | `W_k` |
| `cosmolike/cmb_data_vector/cosmo2D_cmb.c`, `.h` | gk, ks, kk spectra, beam and pixel filters, real-space gk and ks | `C_gk_tomo_limber`, `C_ks_tomo_limber`, `C_kk_limber`, `C_gk_tomo_limber_work`, `dC_ks_dlnk_tomo_limber_work`, `beam_cmb`, `w_pixel`, `w_gk_tomo`, `w_ks_tomo` |
| `cosmolike/cmb_data_vector/cosmo2D_scuts_cmb.c`, `.h` | Wavenumber responses of ks | `RF_C_ks_tomo_limber_work`, `RF_w_ks_tomo_limber_work`, `dlnC_ks_dlnk_tomo_limber` |
| `cosmolike/cmb_data_vector/generic_interface_cmb.cpp`, `.hpp` | CMB production interface | `IPCMB`, `init_probes_cmb`, `init_accuracy_boost_cmb`, `set_kk_binning_bandpower`, `set_wxk_beam_size`, `fill_cmb_blocks`, `reset_cmb`, `apply_cmb_accuracy_boost` |
| `cosmolike/cmb_data_vector/cosmo2D_wrapper_cmb.cpp`, `.hpp` | Notebook CMB spectra | `C_gk_tomo_limber_cpp`, `C_ks_tomo_limber_cpp`, `C_kk_limber_cpp`, `w_ks_tomo_cpp` |
| `cosmolike/cmb_data_vector/cosmo2D_scuts_wrapper_cmb.cpp`, `.hpp` | Notebook ks responses | `RF_C_ks_tomo_limber_cpp`, `RF_w_ks_tomo_cpp` |

### 6.4 Clusters (`cosmolike/cluster_data_vector/`)

Physics: `cosmolike/cluster_data_vector/README.md`.

| File | Computes | Main names |
|---|---|---|
| `cosmolike/cluster_data_vector/structs_cluster.c`, `.h` | The `cluster` struct (`clusterparams`) | `cluster`, `clusterparams`, `reset_cluster_struct` |
| `cosmolike/cluster_data_vector/halo_cluster.c`, `.h` | Richness probabilities, cluster n, b and one-halo tables, checks against the halo model | `prob_richness_bin_given_m`, `ncl_richness`, `bcl_richness`, `pcm_1h_richness`, `cluster_warmup`, `cluster_mass_tables`, `cluster_p1h_table`, `cluster_tinker_check` |
| `cosmolike/cluster_data_vector/redshift_spline_cluster.c`, `.h` | Selection kernel, cluster n(z), lensing efficiency, pair maps | `phi_cluster`, `nz_cluster`, `g_cluster`, `amin_cluster`, `amax_cluster`, `N_cc_richness`, `N_cg`, `N_cs` |
| `cosmolike/cluster_data_vector/radial_weights_cluster.c`, `.h` | Cluster density and magnification kernels | `W_cluster`, `W_mag_cluster` |
| `cosmolike/cluster_data_vector/cosmo2D_cluster.c`, `.h` | Counts, cs/cc/cg spectra, non-Limber w_cc and w_cg | `N_cluster_tomo`, `C_cs_tomo_limber`, `C_cc_tomo_limber`, `C_cg_tomo_limber`, `w_cc_tomo`, `w_cg_tomo`, `w_gammat_cluster_tomo` |
| `cosmolike/cluster_data_vector/generic_interface_cluster.cpp`, `.hpp` | Cluster production interface | `init_cluster_model`, `init_probes_cluster`, `init_cluster_richness_bins`, `set_nuisance_cluster_mor`, `fill_cluster_blocks`, `reset_cluster`, `init_accuracy_boost_cluster`, `apply_cluster_accuracy_boost` |
| `cosmolike/cluster_data_vector/cosmo2D_wrapper_cluster.cpp`, `.hpp` | Notebook counts and spectra | `N_cluster_tomo_cpp`, `C_cs_tomo_limber_cpp`, `C_cc_tomo_limber_cpp`, `C_cg_tomo_limber_cpp` |
| `cosmolike/cluster_data_vector/halo_wrapper_cluster.cpp`, `.hpp` | Notebook cluster halo quantities | `prob_richness_bin_given_m_cpp`, `ncl_richness_cpp`, `bcl_richness_cpp`, `pcm_1h_richness_cpp` |

### 6.5 One-loop redshift-space power (`cosmolike/pk_1loop/`)

Physics: `cosmolike/pk_1loop/README.md`.

| File | Computes | Main names |
|---|---|---|
| `cosmolike/pk_1loop/rept.c`, `.h` | REPT kernels: smooth spectrum, moments, multipoles | `peakaverage_rept`, `continue_rept_power`, `sigma8_rept`, `pt_rept_moments`, `multipoles_rept_grid`, `reset_pt_rept` |
| `cosmolike/pk_1loop/rept_interface.cpp`, `.hpp` | Accuracy, grid sizes, production call | `init_pk_accuracy`, `prepare_rept_interface`, `ReptAnchor` |
| `cosmolike/pk_1loop/rept_wrapper.cpp`, `.hpp` | Notebook view of the prepared spectra | `rept_spectra_wrapper` |
| `cosmolike/pk_1loop/likelihood_interface.cpp`, `.hpp` | Windowed prediction and chi2 | `IPk` |

### 6.6 Three-point statistics (`cosmolike/3pcf/`)

Physics: `cosmolike/3pcf/README.md`, with `NUMERICS.md`, `COVARIANCE.md`,
`RADIAL_REUSE.md` and `CREDITS.md` beside it; skill hub: `threepcf.md`.

| File | Computes | Main names |
|---|---|---|
| `cosmolike/3pcf/physics_3pcf.c`, `.h` | Physical tables, bispectrum, TATT, projection, aperture mean | `physics_matter_3pcf`, `physics_projected_3pcf`, `physics_aperture_full_3pcf`, `physics_multipoles_3pcf`, `physics_destroy_3pcf` |
| `cosmolike/3pcf/physics_grid_3pcf.c`, `.h` | Source triplets, triangle/multipole grids, baryon responses | `physics_grid_create_many_3pcf`, `physics_grid_projected_3pcf`, `physics_grid_multipoles_3pcf`, `feedback_bispectrum_3pcf` |
| `cosmolike/3pcf/transform_3pcf.c`, `.h` | Two-Bessel 2D FFTLog, angular coupling | `fftlog_forward_3pcf`, `transform_natural_3pcf`, `transform_aperture_3pcf`, `legendre_coupling_3pcf` |
| `cosmolike/3pcf/threepcf.c`, `.h` | Bridge from the core structs to the 3PCF model | `threepcf_core_initial_setup`, `threepcf_core_set_cosmological_parameters`, `threepcf_core_set_growth`, `threepcf_bridge_set_sources`, `reset_threepcf_core_bridge` |
| `cosmolike/3pcf/covariance_3pcf.c`, `.h` | Filtered pairs, Gaussian contractions, halo terms, joint covariance | `covariance_physical_3pcf`, `connected_gram_3pcf`, `gaussian_aperture_covariance_3pcf`, `covariance_halos_3pcf` |
| `cosmolike/3pcf/*_interface.cpp`, `.hpp` (threepcf, physics, transform, covariance) | pybind submodules `production` and `notebook` | `bind_threepcf`, `bind_threepcf_physics`, `bind_threepcf_transform`, `bind_threepcf_covariance`, `reset_threepcf_state` |
| `cosmolike/3pcf/*_wrapper.cpp`, `.hpp` (same four) | Notebook copies into Armadillo | `aperture_apply_cpp_3pcf`, `physics_multipoles_cpp_3pcf`, `bessel_forward_cpp_3pcf`, `covariance_physical_cpp_3pcf` |

## 7. Outside `cosmolike/`

| Path | Holds | Main names |
|---|---|---|
| `cfastpt/` | C FAST-PT engine | `J_abl`, `J_abJ1J2Jk`, `J_table` |
| `log.c/src/` | Logging library | `log_log`, `log_set_level` |
| `theory/bihalofit/`, `theory/bacco_bispectrum/` | Cobaya theory blocks for the 3PCF bispectrum (README in each) | `bihalofit`, `bacco_bispectrum` |
| `cosmolike_notebook_utils/` | Shared notebook Python: data-vector and covariance plots, CAMB, Fisher, caches (README) | `plot_C_ss_tomo_limber`, `plot_xi`, `plot_scale_cuts`, `get_camb_cosmology`, `get_ddv`, `get_ddv_dkit`, `get_Fisher`, `get_FoM`, `cache_name` |
| `cosmolike_notebook_utils/covariance/` | Covariance forecast driver (README) | `compute_forecast`, `run_covariance`, `fourier_covariance`, `realspace_covariance`, `_matter_covariance_tables` |
| `cosmolike_notebook_utils/3pcf/` | 3PCF figures (README) | `plot_Map3`, `plot_Gamma`, `plot_derivative_templates` |
| `shared_test_units/` | Shared project test machinery (README, `MAINTAINERS.md`) | `CocoaTestHarness`, `example_suite`, `pair_quadrature_suite`, `lowrank_gg_suite`, `check_leftover_state`, `run_worker`, `freeze_example` |
| `shared_test_units/tests/` | Pytest checks of the shared machinery, and the native checks of the compiled core: one folder per check under `shared_test_units/tests/native_checks/` (allocator_zero_check, bridge_cache_check, bridge_state_check, fft_parity_check, likelihood_state_check, supplied_baseline_check, threepcf_fft_plan_check, threepcf_variance_check) | `test_settings_candidates`, `test_fisher_point_derivatives`, `selected_module`, `verify_snapshot`, `check_round_trip`, `check_production_route`, `test_owned_snapshot_and_replacement` |
| `shared_test_units/covariance_suites/` | Shared covariance checks that drive the compiled covariance code | `build_primitives`, `build_fftlog`, `build_svd`, `build_survey`, `make_command_line_tests` |
| `shared_test_units/covariance_suites/reference.py` | The independent NumPy/mpmath reference of the covariance checks | `harmonic_covariance`, `project_block`, `spherical_annulus_kernel`, `tree_trispectrum` |
| `cocoa_hybrid_sampling.py` | Hybrid-emulator minimization, profile and Nautilus driver | `evaluate`, `minimize`, `nested_likelihood` |
