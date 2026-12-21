#ifndef __COSMOLIKE_PT_C_FASTPT_H
#define __COSMOLIKE_PT_C_FASTPT_H
#ifdef __cplusplus
extern "C" {
#endif

// Row order shared by the C and Python FAST-PT producers and by the
// projection kernels. In each table the spectra come first, followed
// by the wavenumber grid and the linear matter power at a = 1.

// Intrinsic alignments. TT and TA denote the tidal-torquing and
// tidal-alignment terms. MIX couples the two contributions.
enum {
  FPTIA_TT_E    = 0,
  FPTIA_TT_B    = 1,
  FPTIA_TA_DE1  = 2,
  FPTIA_TA_DE2  = 3,
  FPTIA_TA_0E0E = 4,
  FPTIA_TA_0B0B = 5,
  FPTIA_MIX_A   = 6,
  FPTIA_MIX_B   = 7,
  FPTIA_MIX_DEE = 8,
  FPTIA_MIX_DBB = 9,
  FPTIA_K       = 10,
  FPTIA_PLIN    = 11,
  FPTIA_NROWS   = 12,
  FPTIA_NSPECTRA = FPTIA_K
};

// Galaxy bias. D1, D2 and S2 denote density, density squared and the
// squared tidal field. C-FAST-PT uses the fixed spectrum below for D1P3.
enum {
  FPTBIAS_D1D2 = 0,
  FPTBIAS_D2D2 = 1,
  FPTBIAS_D1S2 = 2,
  FPTBIAS_D2S2 = 3,
  FPTBIAS_S2S2 = 4,
  FPTBIAS_D1P3 = 5,
  FPTBIAS_K    = 6,
  FPTBIAS_PLIN = 7,
  FPTBIAS_NROWS = 8,
  FPTBIAS_NSPECTRA = FPTBIAS_K
};

// One-loop density and velocity divergences, followed by k and P_lin.
enum {
  FPTKAISER_P22_DT, FPTKAISER_P22_TT, FPTKAISER_P13_D, FPTKAISER_P13_T,
  FPTKAISER_K, FPTKAISER_PLIN, FPTKAISER_NROWS,
  FPTKAISER_NSPECTRA = FPTKAISER_K
};

// Common output grid of the density bias and tidal alignment tables.
int fpt_output_nodes(void);

// The ten one-loop TATT spectra of FPTIA.tab (rows FPTIA_*), built with
// C-FAST-PT and rebuilt when the cosmology or Ntable changes; layout and
// cache keys at the definition in pt_cfastpt.c
void get_FPT_IA(void);

// The two P13 kernels before the FFT tilt. Each output has 2*Nk-1 entries.
void fpt_ia_kernels(
    const int Nk,      // number of k values
    const double dlnk, // spacing of log k
    double* k_ratio,   // k'/k on the offset grid
    double* delta_e2,  // density-weighted alignment
    double* mix_b      // tidal torquing
  );

// The five one-loop galaxy-bias spectra of FPTbias.tab (rows FPTBIAS_*)
// and the fixed Pd1p3 row, rebuilt like get_FPT_IA
void get_FPT_bias(void);

// the one-loop velocity templates of the nonlinear Kaiser terms
// (FPTkaiser.tab), rebuilt when the cosmology or Ntable changes
void get_FPT_kaiser(void);

// Mark FPTIA.tab (set_FPT_IA_from_python) or FPTbias.tab
// (set_FPT_bias_from_python) as the Python FAST-PT table that set_IA_PS /
// set_bias_PS (pt_cfastpt_interface.cpp) installed (nuisance.IA_code = 1)
void set_FPT_IA_from_python(void);

void set_FPT_bias_from_python(void);

// Read the current producer's permission flag before a Python resend.
int is_FPT_IA_from_python(void);

int is_FPT_bias_from_python(void);

// initial_setup clears both Python read-permission flags, so a model
// never reads tables installed by an earlier model. Native ownership
// markers survive the reset to force a rebuild of Python-sized storage
// before the next C-FAST-PT calculation.
void reset_FPT_from_python(void);

// The FAST-PT tables a data vector reads: with IA_code = 0 the C-FAST-PT
// tables, built on demand; with IA_code = 1 the installed Python tables,
// refused when a C-FAST-PT rebuild (a covariance call) replaced them
void FPT_IA_tables(void);

void FPT_bias_tables(void);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
