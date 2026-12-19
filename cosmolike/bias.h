#ifndef __COSMOLIKE_BIAS_H
#define __COSMOLIKE_BIAS_H
#ifdef __cplusplus
extern "C" {
#endif

// Matching rows of nuisance.gb and like.galaxy_bias_model.
enum {
  GB_B1, GB_B2, GB_BS2, GB_B3NL, GB_BMAG, GB_BK, GB_ALPHA2, GB_ASEL
};

// Redshift-evolution models of the galaxy-bias parameters. init_bias
// (bias_interface.cpp) writes the model of bias row r into
// like.galaxy_bias_model[r], and the gb* functions of bias.c turn the
// amplitudes gb = nuisance.gb[r][bin] into the value at redshift z.
//
// Linear bias b1 (row 0), dimensionless; D is the linear growth factor
// (D(1) = 1) and z_c the center of the bin's redshift range:
//   B1_PER_BIN             b1 = gb[0][ni]
//   B1_PER_BIN_EVOLV       b1 = gb[0][ni] (1 + z)/(1 + zmean(ni))
//   B1_PER_BIN_PASS_EVOLV  b1 = 1 + (gb[0][ni] - 1) D(z_c)/D(z)
//   B1_GROWTH_SCALING      b1 = gb[0][0]/D(z), one value for all bins
//   B1_POWER_LAW           b1 = gb[0][0] (1 + z)^gb[0][1], all bins
#define B1_PER_BIN 0
#define B1_PER_BIN_EVOLV 1
#define B1_PER_BIN_PASS_EVOLV 2
#define B1_GROWTH_SCALING 3
#define B1_POWER_LAW 4

// Quadratic bias b2 (row 1), dimensionless: per bin, or from b1 through
// the fit of Lazeyras et al. 2016 (arXiv:1511.01096, Eq. 5.2)
#define B2_PER_BIN 0
#define B2_FROM_B1 1

// Tidal bias bs2 (row 2), dimensionless: per bin, or the coevolution
// value -(4/7)(b1 - 1) (Saito et al. 2014, arXiv:1405.1447)
#define BS2_PER_BIN 0
#define BS2_FROM_B1 1

// Third-order nonlocal bias b3 (row 3), dimensionless: per bin, or
// b1 - 1 (gb3 in bias.c states the convention)
#define B3_PER_BIN 0
#define B3_FROM_B1 1

// Magnification-bias coefficient (row 4), dimensionless: per bin only
#define BMAG_PER_BIN 0

// Coefficient bK of the k^2 P(k) term (row 5), in (c/H0)^2: per bin only
#define BK_PER_BIN 0

// ----------------------------------------------------------------------
// ----------------------------------------------------------------------
// galaxy bias evolution with redshift
// ----------------------------------------------------------------------
// ----------------------------------------------------------------------

// The bias parameters of clustering bin ni at redshift z, by the model
// that like.galaxy_bias_model selects (definitions in bias.c). Each
// function stops with an error for an out-of-range bin index or an
// unknown model code.
double gb1(
    const double z, // redshift
    const int ni    // clustering bin index
  ); // g = galaxy, b1 = linear galaxy bias

double gb2(
    const double z, // redshift
    const int ni    // clustering bin index
  ); // quadratic bias b2

double gbs2(
    const double z, // redshift
    const int ni    // clustering bin index
  ); // tidal bias bs2

double gb3(
    const double z, // redshift
    const int ni    // clustering bin index
  ); // third-order bias b3

// magnification-bias coefficient, dimensionless; z is unused
double gbmag(
    const double z, // redshift
    const int ni    // clustering bin index
  );

// coefficient bK of bK k^2 P(k), in (c/H0)^2; z is unused
double gbK(
    const double z, // redshift
    const int ni    // clustering bin index
  );

// redshift-space counterterm alpha_2, in (c/H0)^2
double galpha2(const int ni);

// orientation-dependent selection A_sel, dimensionless
double gsel(const int ni);

// refuse a nonzero A_sel in a path that has no selection term
void selection_unsupported(const char* where);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
