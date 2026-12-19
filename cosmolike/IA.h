#ifndef __COSMOLIKE_IA_H
#define __COSMOLIKE_IA_H
#ifdef __cplusplus
extern "C" {
#endif

// Rows of nuisance.ia for binned or power-law alignments.
enum { IA_ROW_A1, IA_ROW_A2, IA_ROW_BTA };

// Intrinsic-alignment model (nuisance.IA_MODEL, set by init_IA_fastpt in
// IA_interface.cpp): NLA, the linear tidal alignment only, or TATT,
// which adds tidal torquing and density weighting (Blazek et al. 2019,
// arXiv:1708.09247).
#define IA_MODEL_NLA 0
#define IA_MODEL_TATT 1

// Redshift dependence of the amplitudes (nuisance.IA); the layout of
// nuisance.ia for each one is at the top of IA.c:
//   NO_IA                  no intrinsic alignment
//   IA_NLA_LF              luminosity-function model of Joachimi et al.
//                          2011 (arXiv:1008.3491), NLA only
//   IA_REDSHIFT_BINNING    one value per source bin
//   IA_REDSHIFT_EVOLUTION  one power law in (1 + z)/(1 + z0), all bins
#define NO_IA 0
#define IA_NLA_LF 1
#define IA_REDSHIFT_BINNING 2
#define IA_REDSHIFT_EVOLUTION 3

// The TATT amplitudes of source bins n1 and n2 at scale factor a, with
// growfac_a = D(a), the linear growth factor normalized to D(1) = 1. The
// *_Z1Z2 forms fill res[0] (bin n1) and res[1] (bin n2); the *_Z1 forms
// return the value of bin n1. All amplitudes are dimensionless.
//
// IA_A1_*: A1 Omega_m c1rhocrit_ia / D(a), positive for A1 > 0. It leaves
// out the minus sign of C1 in Blazek et al. 2019; the callers apply it.
void IA_A1_Z1Z2(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1,           // first source bin
    const int n2,           // second source bin
    double res[2]           // two alignment amplitudes
  );

double IA_A1_Z1(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1            // first source bin
  );

// IA_A2_*: A2 Omega_m c1rhocrit_ia / D(a)^2. It leaves out the factor 5
// of C2 in Blazek et al. 2019; the callers apply it.
void IA_A2_Z1Z2(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1,           // first source bin
    const int n2,           // second source bin
    double res[2]           // two alignment amplitudes
  );

double IA_A2_Z1(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1            // first source bin
  );

// IA_BTA_*: the density-weighting coefficient b_TA (C1delta = b_TA C1);
// a and growfac_a are unused.
void IA_BTA_Z1Z2(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1,           // first source bin
    const int n2,           // second source bin
    double res[2]           // two alignment amplitudes
  );

double IA_BTA_Z1(
    const double a,         // cosmic scale factor
    const double growfac_a, // linear growth factor at a
    const int n1            // first source bin
  );

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
