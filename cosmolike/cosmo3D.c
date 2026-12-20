#include <assert.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_interp2d.h>
#include <gsl/gsl_odeiv.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_sf.h>
#include <math.h>
#include <limits.h>
#include <omp.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "log.c/src/log.h"

#include "basics.h"
#include "exp4.h"
#include "baryons.h"
#include "cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "structs.h"

// ---------------------------------------------------------------------------
// cosmo3D.c: background, growth and P(k) lookups over CAMB-fed tables.
//
// Data flow:
//
//   CAMB (via the C-interface setters)
//     set_distances                 -> cosmology.chi  (z, chi(z) in Mpc/h)
//     set_growth                    -> cosmology.G    (z, G(z), f(z);
//                                      D = G*a, f = dlnD/dlna)
//     set_linear_power_spectrum     -> cosmology.lnPL (ln P on log10k x z)
//     set_linear_power_spectrum_cb  -> cosmology.lnPL_cb (ln P_cb, cold
//                                      dark matter + baryons, on the
//                                      lnPL grid; optional)
//     set_non_linear_power_spectrum -> cosmology.lnP  (same layout)
//   -> the lookup functions below (chi_all, norm_growfac*, f_growth, p_lin,
//      p_lin_cb, p_nonlin, ...) interpolate those tables
//   -> radial weights and Limber integrands (cosmo2D.c) consume them.
//
// Unit conventions, once for the whole file (cosmology.coverH0 = c/H0
// in Mpc/h = 2997.92458):
//
//   distances = c/H0 units        (table Mpc/h, divided by coverH0)
//   k         = (c/H0)^-1 units   (k[h/Mpc]*coverH0)
//   P(k)      = (c/H0)^3 units    (table (Mpc/h)^3, divided by coverH0^3)
//
// Grid contract: redshift axes consist of at most MAX_GRID_SEGMENTS
// uniform segments; the power spectra also have a uniform log10 k axis.
// The setters check this structure and record each segment's start and
// inverse spacing. All builds use that metadata for direct indexing.
//
// A caller must install tables through those setters so the grid and
// its metadata remain consistent. The inverse distance reader a_chi
// uses its separate bucket index because chi itself is not uniform.
// ---------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Background
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Comoving distance chi(a) in c/H0 units. Thin wrapper returning the chi
// field of chi_all (see chi_all for the table, units and interpolation);
// callers that also need dchi/da should call chi_all once instead.
//
// Parameters:
//   a - scale factor (a = 1/(1+z))
//
// Returns:
//   chi(a) in c/H0 units (cosmology.coverH0 = c/H0 in Mpc/h)
// ---------------------------------------------------------------------------
double chi(const double a)
{
  struct chis r = chi_all(a);
  return r.chi;
}

// ---------------------------------------------------------------------------
// Distance derivative |dchi/da| = (1/a^2) dchi/dz in c/H0 units. Thin
// wrapper returning the dchida field of chi_all; positive by the sign
// convention documented there (the minus sign of dz/da is dropped).
//
// Parameters:
//   a - scale factor
//
// Returns:
//   (1/a^2) dchi/dz at a, in c/H0 units
// ---------------------------------------------------------------------------
double dchi_da(const double a)
{
  struct chis r = chi_all(a);
  return r.dchida;
}

// ---------------------------------------------------------------------------
// Comoving distance chi(a) and its derivative in one table lookup.
//
// Reads the CAMB-fed table cosmology.chi (chi[0][j] = z_j, chi[1][j] =
// chi(z_j) in Mpc/h, loaded by set_distances in the C interface). With
// z = 1/a - 1 and dy = (z - z_j)/(z_{j+1} - z_j) in the bracket [j, j+1]:
//
//   chi(z)  = chi_j + dy*(chi_{j+1} - chi_j)
//   dchi/dz = down + dy*(up - down)
//     up   = (chi_{j+2} - chi_j)/(z_{j+2} - z_j)         (centered at j+1)
//     down = (chi_{j+1} - chi_{j-1})/(z_{j+1} - z_{j-1}) (centered at j;
//            one-sided slope over [j, j+1] when j = 0)
//
// Unit conventions: the table stores chi in Mpc/h; the result divides by
// cosmology.coverH0 = c/H0 in Mpc/h (2997.92458), so cosmolike distances
// are in c/H0 units. The derivative is returned per unit a,
//
//   result.dchida = (dchi/dz)/coverH0/a^2,
//
// i.e. |dchi/da|: only the magnitude |dz/da| = 1/a^2 of the Jacobian is
// applied, so dchida is positive although chi decreases with a.
//
// A direct-index lookup uses the piecewise-uniform z grid metadata
// populated by set_distances. Clamp j so the j+2 read of the "up" slope
// stays within the table.
//
// Cache invalidation:
// no static state. The cosmology.chi table and its
// grid metadata are replaced by set_distances, which also bumps
// cosmology.random so downstream caches rebuild.
//
// Parameters:
//   a - scale factor (a = 1/(1+z))
//
// Returns:
//   struct chis { chi = chi(a) in c/H0 units, dchida = (1/a^2) dchi/dz }
// ---------------------------------------------------------------------------
struct chis chi_all(const double a)
{
  const double z = 1.0/a - 1.0;

  // Direct-index lookup on the piecewise-uniform z grid (cosmology.chi_z_*
  // metadata, populated by whichever function fills cosmology.chi).
  const int j = piecewise_index(z, 
                                cosmology.chi_z_nseg,
                                cosmology.chi_z_seg_start, 
                                cosmology.chi_z_seg_len,
                                cosmology.chi_z_seg_xmin,  
                                cosmology.chi_z_seg_inv_dx,
                                cosmology.chi_nz);

  // Pre-load the grid points and chi values used by both the chi(z)
  // interpolation and the dchi/dz finite-difference derivative.
  //
  // The j+2 access requires j <= chi_nz - 3; piecewise_index already
  // clamps to chi_nz - 2, so jc clamps once more for the j+2 read. In the
  // last interval, [z_{nz-2}, z_{nz-1}], jc is the previous bracket nz-3:
  // there dy >= 1, so chi and dchi/dz are linear extrapolations from that
  // bracket rather than interpolations.
  const int jc = (j > cosmology.chi_nz - 3) ? cosmology.chi_nz - 3 : j;

  // the jc-1 reads below are unused when jc == 0
  const double zjm1 = (jc > 0) ? cosmology.chi[0][jc-1] : 0.0;
  const double zj   = cosmology.chi[0][jc  ];
  const double zj1  = cosmology.chi[0][jc+1];
  const double zj2  = cosmology.chi[0][jc+2];

  const double cjm1 = (jc > 0) ? cosmology.chi[1][jc-1] : 0.0;
  const double cj   = cosmology.chi[1][jc  ];
  const double cj1  = cosmology.chi[1][jc+1];
  const double cj2  = cosmology.chi[1][jc+2];

  const double dy = (z - zj) / (zj1 - zj);

  // chi(z) by linear interpolation between j and j+1.
  const double chi_interp = cj + dy * (cj1 - cj);

  // dchi/dz by linear interpolation of two centered finite differences:
  //   "up"   = slope between (j, j+2)
  //   "down" = slope between (j-1, j+1)   (or (j, j+1) at the boundary j=0)
  const double up = (cj2 - cj) / (zj2 - zj);
  const double down = (jc > 0)
      ? (cj1 - cjm1) / (zj1 - zjm1)
      : (cj1 - cj  ) / (zj1 - zj  );
  const double dchidz = down + dy * (up - down);

  // convert Mpc/h -> c/H0 units (divide by coverH0 = c/H0 in Mpc/h =
  // 2997.92458), and d(chi)/dz -> d(chi)/da via |dz/da| = 1/a^2
  struct chis result;
  result.chi    = chi_interp / cosmology.coverH0;
  result.dchida = dchidz / cosmology.coverH0 / (a * a);
  return result;
}

// ---------------------------------------------------------------------------
// dchi/dz = a^2 * dchi_da(a) in c/H0 units. Equals c/H(z) in units of
// c/H0, i.e. H0/H(z): the inverse of hoverh0.
//
// Parameters:
//   a - scale factor
//
// Returns:
//   dchi/dz at a, in c/H0 units
// ---------------------------------------------------------------------------
double dchi_dz(const double a)
{
  return (a*a)*dchi_da(a);
}

// ---------------------------------------------------------------------------
// Dimensionless Hubble rate H(a)/H0 = 1/(dchi/dz), read off the tabulated
// distances (one chi_all lookup), so the expansion history is consistent
// with the chi table by construction.
//
// Parameters:
//   a - scale factor
//
// Returns:
//   H(a)/H0
// ---------------------------------------------------------------------------
double hoverh0(const double a)
{
  return 1.0/dchi_dz(a);
}

// ---------------------------------------------------------------------------
// H(a)/H0 = 1/(a^2 * dchida) from a dchi/da value the caller already
// holds. Node-precompute loops (see create_cosmo_nodes in cosmo2D.c)
// fetch chi and dchida in one chi_all call and use this to avoid
// hoverh0's second table lookup.
//
// Returns:
//   H(a)/H0
// ---------------------------------------------------------------------------
double hoverh0v2(
    const double a,      // scale factor
    const double dchida  // (1/a^2) dchi/dz at a, as returned by chi_all
  )
{
  return 1.0/((a*a)*dchida);
}

// ---------------------------------------------------------------------------
// Bucket index of the chi column for a_chi.
//
// Why it exists: a_chi runs millions of times per likelihood evaluation
// (the two-radius RSD kernel of the Limber C_gg calls it twice per lens
// bin, multipole and node), and a binary search there branches in ways
// the CPU cannot predict.
//
// The chi column is not uniform, so the direct-index trick of the z axes
// does not apply. Instead the chi range is cut into equal buckets, and
// each bucket stores the bracket of its lower edge:
//
//   chi_bucket[b] = largest j <= chi_nz-2 with chi_j <= chi_min + b*dx
//
// a_chi then starts at chi_bucket[b] and walks the few nodes to the
// bracket (see the exactness note there). Two buckets per node keep the
// walk at a step or two.
//
// A chi column that is not strictly increasing has no unique bracket (and
// a zero-width interval would divide by zero in a_chi): abort.
//
// Cache invalidation:
// set_distances calls this after every refill of cosmology.chi (always
// serially, from Python, before any parallel region reads a_chi).
//
// Returns:
//   nothing; fills the chi_bucket fields of cosmology
// ---------------------------------------------------------------------------
void set_chi_bucket_index(void)
{
  // drop the index of the replaced table
  free(cosmology.chi_bucket);
  cosmology.chi_bucket = NULL;
  cosmology.chi_nbucket = 0;

  // validation: chi must increase strictly for the brackets to be unique
  const int nz = cosmology.chi_nz;
  if (nz < 2 || nz > INT_MAX/2 || NULL == cosmology.chi) {
    log_fatal("invalid distance table size %d", nz);
    exit(1);
  }
  const double* x = cosmology.chi[1];
  for (int j=0; j<nz-1; j++) {
    if (!(x[j] < x[j+1])) {
      log_fatal("chi(z) is not strictly increasing at z = %g",
                cosmology.chi[0][j]);
      exit(1);
    }
  }

  // two buckets per node; one pass over the buckets, with j only moving
  // forward, finds every lower-edge bracket
  const int nb = 2*nz;
  int* idx = (int*) malloc(nb*sizeof(int));
  if (NULL == idx) {
    log_fatal("array allocation failed");
    exit(1);
  }
  const double dx = (x[nz-1] - x[0])/((double) nb);
  int j = 0;
  for (int b=0; b<nb; b++) {
    const double lo = x[0] + b*dx;
    while (j < nz-2 && x[j+1] <= lo) {
      j++;
    }
    idx[b] = j;
  }

  // publish the index
  cosmology.chi_bucket = idx;
  cosmology.chi_bucket_min = x[0];
  cosmology.chi_bucket_inv_dx = 1.0/dx;
  cosmology.chi_nbucket = nb;
}

// ---------------------------------------------------------------------------
// Inverse distance lookup a(chi): the bracket j of chi on the chi column
// of cosmology.chi, then linear inverse interpolation of z in it,
//
//   z = z_j + dy*(z_{j+1} - z_j),  dy = (chi - chi_j)/(chi_{j+1} - chi_j),
//
// and a = 1/(1+z). The input is converted from c/H0 units to the table's
// Mpc/h (io_chi * coverH0).
//
// The bracket comes from the bucket index (set_chi_bucket_index) and is
// exactly the one of the bisection "ihi = mid if chi_mid > chi, else
// ilo = mid":
//   - inside [chi_0, chi_{nz-1}): the unique j with chi_j <= chi < chi_{j+1};
//   - 0 below chi_0;
//   - nz-2 at or above chi_{nz-1}, and for NaN (every comparison with NaN
//     is false, so ihi never moves).
// With the same interpolation, a_chi is bitwise equal to that bisection.
//
// Cache invalidation:
// no static state; the table and its bucket index are maintained by
// set_distances (see chi_all).
//
// Parameters:
//   io_chi - comoving distance in c/H0 units
//
// Returns:
//   scale factor a with chi(a) = io_chi
// ---------------------------------------------------------------------------
double a_chi(const double io_chi)
{
  // convert c/H0 units -> the table's Mpc/h (multiply by coverH0 =
  // c/H0 in Mpc/h = 2997.92458)
  const double chi = io_chi*cosmology.coverH0;

  const double* restrict x = cosmology.chi[1];
  const int nz = cosmology.chi_nz;
  int j = 0;
  if (chi >= x[0] && chi < x[nz-1]) // false for NaN
  {
    int b = (int) ((chi - cosmology.chi_bucket_min)*
                   cosmology.chi_bucket_inv_dx);
    if (b > cosmology.chi_nbucket - 1) {
      b = cosmology.chi_nbucket - 1;
    }
    j = cosmology.chi_bucket[b];
    // b can be one bucket off where chi sits on a bucket edge (the
    // product above rounds), so walk both ways to the bracket
    while (j > 0 && x[j] > chi) {
      j--;
    }
    while (j < nz-2 && x[j+1] <= chi) {
      j++;
    }
  }
  else {
    j = (chi < x[0]) ? 0 : nz-2;
  }

  const double dy = (chi                   - cosmology.chi[1][j])/
                    (cosmology.chi[1][j+1] - cosmology.chi[1][j]);
  double z =
      cosmology.chi[0][j] + dy*(cosmology.chi[0][j+1]-cosmology.chi[0][j]);
  return 1.0/(1.0+z);
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Growth Factor
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Linear growth factor D(a) normalized to D(a=1) = 1: shorthand for
// norm_growfac(a, true) = G(z)*a/G(0) (see norm_growfac).
//
// Parameters:
//   a - scale factor
//
// Returns:
//   D(a) with D(1) = 1
// ---------------------------------------------------------------------------
double growfac(const double a)
{
  return norm_growfac(a, true);
}

// ---------------------------------------------------------------------------
// Linear growth factor D(a) = G(z)*a from the CAMB-fed table cosmology.G
// (G[0][j] = z_j, G[1][j] = G(z_j) with D = G*a, loaded by set_growth in
// the C interface). With z = 1/a - 1 and linear interpolation in the
// bracket [j, j+1]:
//
//   G(z) = G_j + dy*(G_{j+1} - G_j),  dy = (z - z_j)/(z_{j+1} - z_j)
//   D(a) = G(z)*a          (normalize_z0 = false)
//   D(a) = G(z)*a/G(0)     (normalize_z0 = true: then D(a=1) = 1,
//                           since a = 1 at z = 0)
//
// G(0) comes from bracket j = 0 because the grid starts at z = 0.
// The query-z bracket comes from a direct-index lookup on the
// piecewise-uniform z grid (cosmology.G_z_* metadata).
//
// Cache invalidation:
// no static state. The cosmology.G table and its
// grid metadata are replaced by set_growth, which also bumps
// cosmology.random.
//
// Returns:
//   D(a), normalized per normalize_z0
// ---------------------------------------------------------------------------
double norm_growfac(
    const double a,          // scale factor
    const bool normalize_z0  // true: divide by G(0) so that D(a=1) = 1
  )
{
  // ---------------------------------------------------------------
  // First lookup: G(z=0), used as the z=0 normalization. Skipped
  // entirely if normalize_z0 == false (the value is unused).
  // ---------------------------------------------------------------
  double growfact1 = 0.0;
  if (normalize_z0) {
    // z=0 always falls in the first bracket of a grid that starts at 0.
    const int j = 0;
    const double dy = (0.0                 - cosmology.G[0][j]) /
                      (cosmology.G[0][j+1] - cosmology.G[0][j]);
    growfact1 =
        cosmology.G[1][j] + dy * (cosmology.G[1][j+1] - cosmology.G[1][j]);
  }

  // ---------------------------------------------------------------
  // Second lookup: G at the query redshift. Direct-index lookup on
  // the piecewise-uniform z grid (cosmology.G_z_* metadata).
  // ---------------------------------------------------------------
  const double z = 1.0/a - 1.0;

  const int j = piecewise_index(z, 
                                cosmology.G_z_nseg,
                                cosmology.G_z_seg_start,
                                cosmology.G_z_seg_len,
                                cosmology.G_z_seg_xmin,  
                                cosmology.G_z_seg_inv_dx,
                                cosmology.G_nz);

  const double dy = (z                   - cosmology.G[0][j])/
                    (cosmology.G[0][j+1] - cosmology.G[0][j]);

  const double G =
      cosmology.G[1][j] + dy*(cosmology.G[1][j+1] - cosmology.G[1][j]);

  return normalize_z0 ? (G*a)/growfact1 : G*a;
}

// ---------------------------------------------------------------------------
// Logarithmic growth rate f(z) = dlnD/dlna for D = G*a (note the argument
// is z, not a), by linear interpolation of row 2 of the cosmology.G table:
//
//   f(z) = f_j + dy*(f_{j+1} - f_j),  dy = (z - z_j)/(z_{j+1} - z_j)
//
// set_growth fills that row at every node, f = 1 - (1+z)(dG/dz)/G, with
// dG/dz from a five-point stencil of G (the derivation and the measured
// errors are in set_growth's comment). The bracket is found by direct
// indexing on the piecewise-uniform z grid, as in norm_growfac.
//
// Cache invalidation:
// no static state; the table is maintained by
// set_growth.
//
// Parameters:
//   z - redshift
//
// Returns:
//   f(z) = dlnD/dlna
// ---------------------------------------------------------------------------
double f_growth(const double z)
{
  // Direct-index lookup on the piecewise-uniform z grid; metadata
  // populated by whichever function fills cosmology.G.
  const int j = piecewise_index(z, cosmology.G_z_nseg,
                                cosmology.G_z_seg_start, cosmology.G_z_seg_len,
                                cosmology.G_z_seg_xmin,
                                 cosmology.G_z_seg_inv_dx,
                                cosmology.G_nz);

  const double zj  = cosmology.G[0][j];
  const double zj1 = cosmology.G[0][j+1];
  const double fj  = cosmology.G[2][j];
  const double fj1 = cosmology.G[2][j+1];

  const double dy = (z - zj) / (zj1 - zj);
  return fj + dy * (fj1 - fj);
}

// ---------------------------------------------------------------------------
// Growth factor D(a) and growth rate f(a) fused in one bracket lookup:
// the formulas of norm_growfac and f_growth (see those headers) evaluated
// in a single bracket of the cosmology.G table at z = 1/a - 1 (row 1 for
// G, row 2 for f), plus the j = 0 lookup of the G(0) normalization.
//
// Cache invalidation:
// no static state; the table is maintained by
// set_growth.
//
// Returns:
//   struct growths { D = D(a), f = dlnD/dlna at a }
// ---------------------------------------------------------------------------
struct growths norm_growfac_all(
    const double a,          // scale factor
    const bool normalize_z0  // true: D is divided by G(0) so that D(a=1) = 1
  )
{
  // ---------------------------------------------------------------
  // First lookup: G(z=0), used as the z=0 normalization. With z=0
  // and a piecewise-uniform grid that starts at z=0, the bracket is
  // always j=0, picked explicitly to skip the search entirely.
  // ---------------------------------------------------------------
  double growfact1;
  {
    const double z = 0.0;
    const int j = 0;
    const double dy = (z                   - cosmology.G[0][j]) /
                      (cosmology.G[0][j+1] - cosmology.G[0][j]);
    growfact1 =
        cosmology.G[1][j] + dy * (cosmology.G[1][j+1] - cosmology.G[1][j]);
  }

  // ---------------------------------------------------------------
  // Second lookup: G at the query redshift. Direct-index lookup on
  // the piecewise-uniform z grid; metadata populated by set_growth,
  // the setter that fills cosmology.G.
  // ---------------------------------------------------------------
  const double z = 1.0/a - 1.0;

  const int j = piecewise_index(z, cosmology.G_z_nseg,
                                cosmology.G_z_seg_start, cosmology.G_z_seg_len,
                                cosmology.G_z_seg_xmin,
                                 cosmology.G_z_seg_inv_dx,
                                cosmology.G_nz);

  const double zj  = cosmology.G[0][j  ];
  const double zj1 = cosmology.G[0][j+1];
  const double Gj  = cosmology.G[1][j  ];
  const double Gj1 = cosmology.G[1][j+1];
  const double fj  = cosmology.G[2][j  ];
  const double fj1 = cosmology.G[2][j+1];

  const double dy = (z - zj) / (zj1 - zj);
  const double G  = Gj + dy * (Gj1 - Gj);

  struct growths Gf;
  Gf.f = fj + dy * (fj1 - fj);
  Gf.D = normalize_z0 ? (G*a)/growfact1 : (G*a);
  return Gf;
}

// ---------------------------------------------------------------------------
// D(a)/D(1) and f(a) in one lookup: shorthand for norm_growfac_all(a, true).
//
// Parameters:
//   a - scale factor
//
// Returns:
//   struct growths { D, f }
// ---------------------------------------------------------------------------
struct growths growfac_all(const double a)
{
  return norm_growfac_all(a, true);
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Power Spectrum (LINEAR)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Only the bracket is clamped. Extrapolation still uses the requested
// log10(k). An out-of-range floating-point index must never be cast to int.
// ---------------------------------------------------------------------------
static inline int power_cell(
    double position, // fractional k-grid index
    int nk           // number of k-grid nodes (nk-1 cells)
  )
{
  if (!(position > 0.0)) {
    return 0;
  }
  return position >= nk - 2 ? nk - 2 : (int) position;
}

// ---------------------------------------------------------------------------
// Linear matter power spectrum P_lin(k, a) by bilinear interpolation of
// ln P on the CAMB-fed (log10 k, z) table cosmology.lnPL (loaded by
// set_linear_power_spectrum in the C interface). Table layout:
//
//   lnPL[i][j]       = ln P at (log10k_i, z_j), P in (Mpc/h)^3
//   lnPL[i][lnPL_nz] = log10k_i  (k axis, k in h/Mpc)
//   lnPL[lnPL_nk][j] = z_j       (z axis)
//
// Unit conventions: the input k is in (c/H0)^-1 units, i.e.
// k = k[h/Mpc]*coverH0, so the query point is (log10(k/coverH0),
// z = 1/a - 1); the result exp(lnP)/coverH0^3 converts (Mpc/h)^3 to
// (c/H0)^3 units.
//
// A query outside the grid keeps the nearest edge bracket, so ln P is
// linearly extrapolated from that bracket.
//
// Bracket selection uses direct indexing: one uniform segment in
// log10 k and piecewise-uniform z segments, via cosmology.lnPL_* metadata.
//
// Cache invalidation:
// no static state. The cosmology.lnPL table and its
// grid metadata are replaced by set_linear_power_spectrum, which also
// bumps cosmology.random.
//
// Returns:
//   P_lin(k, a) in (c/H0)^3 units
// ---------------------------------------------------------------------------
double p_lin(
    const double k, // wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0)
    const double a  // scale factor
  )
{
  // k is in (c/H0)^-1 units; dividing by coverH0 = c/H0 in Mpc/h gives
  // h/Mpc, whose log10 is the table's k axis
  const double log10k = log10(k / cosmology.coverH0);
  const double z      = 1.0 / a - 1.0;

  // logk = cosmology.lnPL[0:nk, cosmology.lnPL_nz]
  // z    = cosmology.lnPL[cosmology.lnPL_nk, 0:nz]

  // -----------------------------------------------------------------
  // Direct-index lookup on log10k axis (single uniform segment) and
  // z axis (piecewise-uniform): one multiply and one cast per axis (on z
  // after a short scan over the few segments) in place of a binary search
  // and its unpredictable branches.
  //
  // Index is clamped so [i, i+1] and [j, j+1] are always valid;
  // out-of-range queries keep the nearest edge bracket, from which ln P
  // is extrapolated linearly (dx or dy outside [0, 1]).
  // -----------------------------------------------------------------
  const int i = power_cell((log10k - cosmology.lnPL_log10k_min) *
                           cosmology.lnPL_log10k_inv_dx, cosmology.lnPL_nk);

  int j = piecewise_index(z, cosmology.lnPL_z_nseg,
                          cosmology.lnPL_z_seg_start, cosmology.lnPL_z_seg_len,
                          cosmology.lnPL_z_seg_xmin,
                           cosmology.lnPL_z_seg_inv_dx,
                          cosmology.lnPL_nz);

  // Compute interpolation fractions from the grid points stored in the table
  const double xi  = cosmology.lnPL[i  ][cosmology.lnPL_nz];
  const double xi1 = cosmology.lnPL[i+1][cosmology.lnPL_nz];
  const double zj  = cosmology.lnPL[cosmology.lnPL_nk][j  ];
  const double zj1 = cosmology.lnPL[cosmology.lnPL_nk][j+1];

  const double dx = (log10k - xi) / (xi1 - xi);
  const double dy = (z      - zj) / (zj1 - zj);

  const double out_lnP =   (1-dx)*(1-dy) * cosmology.lnPL[i  ][j  ]
                         + (1-dx)*   dy  * cosmology.lnPL[i  ][j+1]
                         +    dx *(1-dy) * cosmology.lnPL[i+1][j  ]
                         +    dx *   dy  * cosmology.lnPL[i+1][j+1];

  // (Mpc/h)^3 -> (c/H0)^3 units: divide by coverH0^3, with coverH0 =
  // c/H0 = 2997.92458 Mpc/h
  return exp(
      out_lnP) / (cosmology.coverH0 * cosmology.coverH0 * cosmology.coverH0);
}



// ---------------------------------------------------------------------------
// Linear power spectrum of cold dark matter plus baryons, P_cb(k, a): the
// matter field without the massive neutrinos, which free-stream out of
// halos. Its evolving variance is used by every halo statistic.
//
// Table: cosmology.lnPL_cb[i][j] = ln P_cb at (log10k_i, z_j), installed
// by set_linear_power_spectrum_cb on the grid of cosmology.lnPL; the axes
// and the direct-index metadata are read from lnPL.
//
// The function below is p_lin with lnPL_cb in place of lnPL in the four
// value reads: the same brackets, fractions and arithmetic, so a P_cb
// table equal to P_lin returns p_lin's values bit for bit.
//
// Precondition: cosmology.lnPL_cb installed. This reader does not check
// it (a NULL table is dereferenced), so the caller must. The halo
// variance does not call it: sigma2_fields_build reads lnPL_cb directly,
// and the cb variance reader aborts when the table is missing.
//
// Cache invalidation:
// no static state. set_linear_power_spectrum_cb bumps cosmology.random
// when it installs a new table.
//
// Returns:
//   P_cb(k, a) in (c/H0)^3 units
// ---------------------------------------------------------------------------
double p_lin_cb(
    const double k, // wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0)
    const double a  // scale factor
  )
{
  // k is in (c/H0)^-1 units; dividing by coverH0 = c/H0 in Mpc/h gives
  // h/Mpc, whose log10 is the table's k axis
  const double log10k = log10(k / cosmology.coverH0);
  const double z      = 1.0 / a - 1.0;

  // brackets by direct index on lnPL's axes (see p_lin)
  const int i = power_cell((log10k - cosmology.lnPL_log10k_min) *
                           cosmology.lnPL_log10k_inv_dx, cosmology.lnPL_nk);

  int j = piecewise_index(z, cosmology.lnPL_z_nseg,
                          cosmology.lnPL_z_seg_start, cosmology.lnPL_z_seg_len,
                          cosmology.lnPL_z_seg_xmin,
                           cosmology.lnPL_z_seg_inv_dx,
                          cosmology.lnPL_nz);

  // interpolation fractions from lnPL's grid points
  const double xi  = cosmology.lnPL[i  ][cosmology.lnPL_nz];
  const double xi1 = cosmology.lnPL[i+1][cosmology.lnPL_nz];
  const double zj  = cosmology.lnPL[cosmology.lnPL_nk][j  ];
  const double zj1 = cosmology.lnPL[cosmology.lnPL_nk][j+1];

  const double dx = (log10k - xi) / (xi1 - xi);
  const double dy = (z      - zj) / (zj1 - zj);

  // bilinear ln P_cb on the [i, i+1] x [j, j+1] cell
  const double out_lnP =   (1-dx)*(1-dy) * cosmology.lnPL_cb[i  ][j  ]
                         + (1-dx)*   dy  * cosmology.lnPL_cb[i  ][j+1]
                         +    dx *(1-dy) * cosmology.lnPL_cb[i+1][j  ]
                         +    dx *   dy  * cosmology.lnPL_cb[i+1][j+1];

  // (Mpc/h)^3 -> (c/H0)^3 units: divide by coverH0^3, with coverH0 =
  // c/H0 = 2997.92458 Mpc/h
  return exp(
      out_lnP) / (cosmology.coverH0 * cosmology.coverH0 * cosmology.coverH0);
}



// ---------------------------------------------------------------------------
// Omega_cb = Omega_m - Omega_nu, the density parameter of cold dark
// matter plus baryons, the matter that makes up halos.
//
// rho_crit Omega_cb is the rho/M factor of the mass function dn/dlnM (the
// callers in halo_model/halo.c, halo_model/halo_ia.c,
// cluster_data_vector/halo_cluster.c and covariances/nongaussian_cov.c).
// The same density sets the Lagrangian radius of the cb variance (formed
// directly in sigma2_fields_build).
//
// Free-streaming neutrinos contribute to the background and to lensing,
// but not to the mass in these halos. The overdensity radius r_200m and
// the lensing weight M/rho_m keep total matter.
//
// Returns:
//   Omega_m - Omega_nu, dimensionless
// ---------------------------------------------------------------------------
double omega_halo_field(void)
{
  return cosmology.Omega_m - cosmology.Omega_nu;
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Power Spectrum (NON-LINEAR)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Non-linear matter power spectrum P_nl(k, a): the same bilinear ln P
// interpolation, unit conventions, edge-bracket extrapolation and
// direct-index lookups as p_lin (see p_lin), reading the cosmology.lnP
// table loaded by set_non_linear_power_spectrum.
//
// When bary.is_Pk_bary == 1 the result is multiplied by the hydro-sim
// suppression PkRatio_baryons(k, a).
//
// Cache invalidation:
// no static state. The cosmology.lnP table and its
// grid metadata are replaced by set_non_linear_power_spectrum, which
// also bumps cosmology.random.
//
// Returns:
//   P_nl(k, a) in (c/H0)^3 units, times the baryonic ratio when enabled
// ---------------------------------------------------------------------------
double p_nonlin(
    const double k, // wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0)
    const double a  // scale factor
  )
{
  const double coverH0 = cosmology.coverH0;
  // k is in (c/H0)^-1 units; dividing by coverH0 = c/H0 in Mpc/h gives
  // h/Mpc, whose log10 is the table's k axis
  const double log10k = log10(k / coverH0);
  const double z      = 1.0 / a - 1.0;

  // logk = cosmology.lnP[0:nk, cosmology.lnP_nz]
  // z    = cosmology.lnP[cosmology.lnP_nk, 0:nz]

  // -----------------------------------------------------------------
  // Direct-index lookup, as in p_lin: single uniform segment in
  // log10 k, piecewise-uniform z, with the same clamping (an
  // out-of-range query snaps to the nearest interior bracket). The
  // lnP_* metadata fields are set in set_non_linear_power_spectrum.
  // -----------------------------------------------------------------
  const int i = power_cell((log10k - cosmology.lnP_log10k_min) *
                           cosmology.lnP_log10k_inv_dx, cosmology.lnP_nk);

  int j = piecewise_index(z, cosmology.lnP_z_nseg,
                          cosmology.lnP_z_seg_start, cosmology.lnP_z_seg_len,
                          cosmology.lnP_z_seg_xmin,  cosmology.lnP_z_seg_inv_dx,
                          cosmology.lnP_nz);

  const double xi  = cosmology.lnP[i  ][cosmology.lnP_nz];
  const double xi1 = cosmology.lnP[i+1][cosmology.lnP_nz];
  const double zj  = cosmology.lnP[cosmology.lnP_nk][j  ];
  const double zj1 = cosmology.lnP[cosmology.lnP_nk][j+1];

  const double dx = (log10k - xi) / (xi1 - xi);
  const double dy = (z      - zj) / (zj1 - zj);

  const double out_lnP =   (1-dx)*(1-dy) * cosmology.lnP[i  ][j  ]
                         + (1-dx)*   dy  * cosmology.lnP[i  ][j+1]
                         +    dx *(1-dy) * cosmology.lnP[i+1][j  ]
                         +    dx *   dy  * cosmology.lnP[i+1][j+1];

  const double ans = exp(out_lnP) / (coverH0 * coverH0 * coverH0);

  return (1 == bary.is_Pk_bary) ? ans * PkRatio_baryons(k, a) : ans;
}

// SIMD applies one instruction to several data values. Here a SIMDe v4d
// carries four neighboring ln P columns, one per lane; exp4 evaluates
// them together and the division restores (c/H0)^3 power units. The
// remaining 1 to 3 columns use scalar exp without reading past the row.
static void power_exponential(
    double* values, // [n] ln P on entry, P in (c/H0)^3 on return
    const int n      // number of columns
  )
{
  const double coverH0 = cosmology.coverH0;
  const double volume = coverH0*coverH0*coverH0;
  // scalar: for each column i, values[i] = exp(values[i]) / volume.
  // The input is ln P; volume=(c/H0)^3 restores the core's power units.
  // Lane j owns column i+j, with no sum between lanes. The vector loop
  // processes groups of four; the scalar tail handles the final n%4.
  // Put the same volume in all four lanes for the final division.
  const v4d scale = simde_mm256_set1_pd(volume);
  int i = 0;
  for (; i<=n-4; i+=4) {
    // Load ln P for columns i through i+3, one column per lane.
    const v4d logs = simde_mm256_loadu_pd(values+i);
    // Exponentiate each lane independently.
    const v4d y = cosmolike_exp4(logs);
    // Divide each P by the shared (c/H0)^3 volume.
    const v4d restored = simde_mm256_div_pd(y, scale);
    // Write the four restored power values to their original columns.
    simde_mm256_storeu_pd(values+i, restored);
  }
  for (; i<n; i++) {
    values[i] = exp(values[i])/volume;
  }
}

// ---------------------------------------------------------------------------
// P_lin at one scale factor and n wavenumbers: out[m] = p_lin(k[m], a).
//
// Why it exists: the Limber fills evaluate P on a (node, multipole) grid,
// and a node fixes a. p_lin recomputes the z half of its bilinear read
// (z = 1/a - 1, the z bracket j, the weight dy) at every call.
//
// Here that half runs once per node, and only the k half (log10 k, its
// bracket i, dx, the four table reads, exp) runs per wavenumber.
//
// Arbitrary k arrays use the same arithmetic as p_lin. Only a Limber
// grid supplies logell, so the split logarithm and four-lane exponential
// never change the general reader's scalar agreement.
//
// Returns:
//   nothing; P_lin(k[m], a) in (c/H0)^3 units into out[m]
// ---------------------------------------------------------------------------
static inline void p_lin_at_a_grid(
    const double* logell, // log10(ell + 1/2), or NULL for arbitrary k
    const double shift,  // log10(f_K * c/H0) for a Limber row
    const double a,  // scale factor
    const double* k, // wavenumbers in (c/H0)^-1 units, length n
    const int n,     // number of wavenumbers
    double* out      // output, length n
  )
{
  // z half, once per call: the z bracket j and its weight dy
  const double z = 1.0 / a - 1.0;
  const int j = piecewise_index(z, cosmology.lnPL_z_nseg,
                                cosmology.lnPL_z_seg_start,
                                cosmology.lnPL_z_seg_len,
                                cosmology.lnPL_z_seg_xmin,
                                 cosmology.lnPL_z_seg_inv_dx,
                                cosmology.lnPL_nz);
  const double zj  = cosmology.lnPL[cosmology.lnPL_nk][j  ];
  const double zj1 = cosmology.lnPL[cosmology.lnPL_nk][j+1];
  const double dy = (z      - zj) / (zj1 - zj);

  // For k=(ell+1/2)/f_K, split the logarithm exactly in real arithmetic:
  // log10(k/coverH0) = log10(ell+1/2)-log10(f_K*coverH0).
  // The second term is shared by this row. Arbitrary k keeps log10(k/
  // coverH0); only the Limber branch restores P four values at a time.
  const int vector_exp = NULL != logell;
  for (int m=0; m<n; m++) {
    const double log10k = NULL != logell ?
        logell[m]-shift : log10(k[m] / cosmology.coverH0);
    // Locate the uniform log-k cell, clamping its left index to
    // [0,nk-2] so i and i+1 remain valid at either extrapolation edge.
    const int i = power_cell((log10k - cosmology.lnPL_log10k_min) *
                             cosmology.lnPL_log10k_inv_dx, cosmology.lnPL_nk);
    const double xi  = cosmology.lnPL[i  ][cosmology.lnPL_nz];
    const double xi1 = cosmology.lnPL[i+1][cosmology.lnPL_nz];
    const double dx = (log10k - xi) / (xi1 - xi);

    // bilinear ln P on the [i, i+1] x [j, j+1] cell, then (c/H0)^3 units
    const double out_lnP =   (1-dx)*(1-dy) * cosmology.lnPL[i  ][j  ]
                           + (1-dx)*   dy  * cosmology.lnPL[i  ][j+1]
                           +    dx *(1-dy) * cosmology.lnPL[i+1][j  ]
                           +    dx *   dy  * cosmology.lnPL[i+1][j+1];
    if (vector_exp) {
      out[m] = out_lnP;
      continue;
    }
    out[m] = exp(
        out_lnP) / (cosmology.coverH0 * cosmology.coverH0 * cosmology.coverH0);
  }
  if (vector_exp) {
    power_exponential(out, n);
  }
}

void p_lin_at_a(
    const double a,  // cosmic scale factor
    const double* k, // [n] wavenumbers in (c/H0)^-1
    const int n,     // number of wavenumbers
    double* out      // [n] linear power in (c/H0)^3
  )
{
  p_lin_at_a_grid(NULL, 0.0, a, k, n, out);
}

// ---------------------------------------------------------------------------
// P_nl at one scale factor and n wavenumbers: out[m] = p_nonlin(k[m], a).
// The z half of the bilinear read runs once, the k half per wavenumber,
// with the same choice of logarithm as the linear reader. Baryonic
// corrections always use the physical wavenumber.
//
// Returns:
//   nothing; P_nl(k[m], a) in (c/H0)^3 units (times the baryonic ratio
//   when enabled) into out[m]
// ---------------------------------------------------------------------------
static inline void p_nonlin_at_a_grid(
    const double* logell, // log10(ell + 1/2), or NULL for arbitrary k
    const double shift,  // log10(f_K * c/H0) for a Limber row
    const double a,  // scale factor
    const double* k, // wavenumbers in (c/H0)^-1 units, length n
    const int n,     // number of wavenumbers
    double* out      // output, length n
  )
{
  // z half, once per call: the z bracket j and its weight dy
  const double coverH0 = cosmology.coverH0;
  const double z      = 1.0 / a - 1.0;
  const int j = piecewise_index(z, cosmology.lnP_z_nseg,
                                cosmology.lnP_z_seg_start,
                                cosmology.lnP_z_seg_len,
                                cosmology.lnP_z_seg_xmin,
                                 cosmology.lnP_z_seg_inv_dx,
                                cosmology.lnP_nz);
  const double zj  = cosmology.lnP[cosmology.lnP_nk][j  ];
  const double zj1 = cosmology.lnP[cosmology.lnP_nk][j+1];
  const double dy = (z      - zj) / (zj1 - zj);

  // Use the same split logarithm as the linear reader when logell is
  // present. Baryonic P(k) corrections need each physical k, so that
  // path keeps scalar exp and applies PkRatio_baryons after interpolation.
  const int vector_exp = NULL != logell && 1 != bary.is_Pk_bary;
  for (int m=0; m<n; m++) {
    const double log10k = NULL != logell ?
        logell[m]-shift : log10(k[m] / coverH0);
    // Locate the uniform log-k cell, clamping its left index to
    // [0,nk-2] so i and i+1 remain valid at either extrapolation edge.
    const int i = power_cell((log10k - cosmology.lnP_log10k_min) *
                             cosmology.lnP_log10k_inv_dx, cosmology.lnP_nk);
    const double xi  = cosmology.lnP[i  ][cosmology.lnP_nz];
    const double xi1 = cosmology.lnP[i+1][cosmology.lnP_nz];
    const double dx = (log10k - xi) / (xi1 - xi);

    // bilinear ln P on the cell, (c/H0)^3 units, then the baryonic ratio
    const double out_lnP =   (1-dx)*(1-dy) * cosmology.lnP[i  ][j  ]
                           + (1-dx)*   dy  * cosmology.lnP[i  ][j+1]
                           +    dx *(1-dy) * cosmology.lnP[i+1][j  ]
                           +    dx *   dy  * cosmology.lnP[i+1][j+1];
    if (vector_exp) {
      out[m] = out_lnP;
      continue;
    }
    const double ans = exp(out_lnP) / (coverH0 * coverH0 * coverH0);
    out[m] = (1 == bary.is_Pk_bary) ? ans * PkRatio_baryons(k[m], a) : ans;
  }
  if (vector_exp) {
    power_exponential(out, n);
  }
}

void p_nonlin_at_a(
    const double a,  // cosmic scale factor
    const double* k, // [n] wavenumbers in (c/H0)^-1
    const int n,     // number of wavenumbers
    double* out      // [n] nonlinear power in (c/H0)^3
  )
{
  p_nonlin_at_a_grid(NULL, 0.0, a, k, n, out);
}

// ---------------------------------------------------------------------------
// The dispatch of Pdelta, shared with Pdelta_at_a so the two can never
// disagree. pdelta_type is the run-mode latch: -1 selects p_nonlin, 3
// selects p_lin.
//
// The only write of the static is pdelta_type = 3 below. It happens in
// the first call of Pdelta or Pdelta_at_a that finds pdeltaparams.runmode
// equal to "linear". While the run mode is anything else, no call writes
// it: each call compares the string again and returns -1.
//
// The latch returns to -1 only through reset_pdelta_dispatch, which
// init_cosmo_runmode (cosmo3D_interface.cpp) calls on a mode change.
// initial_setup (generic_interface.cpp) also resets it on every setup.
//
// That first "linear" call could run inside an OpenMP loop, where
// several threads writing the static would race. Every threaded consumer
// therefore calls Pdelta once serially before its parallel region; the
// workers then only read the latch. The warm-up calls are in:
//   - cosmo2D.c and nonlimber/cosmo2D_nonlimber_svd.c;
//   - cluster_data_vector/cosmo2D_cluster.c and
//     cmb_data_vector/cosmo2D_cmb.c;
//   - covariances/spectra_cov.c, and halo_warmup in halo_model/halo.c.
// ---------------------------------------------------------------------------
static int pdelta_type = -1;

// ---------------------------------------------------------------------------
// Reset the run-mode latch to -1: the next Pdelta reads pdeltaparams.runmode.
//
// Thread safety: writes the static pdelta_type; call it serially, outside
// OpenMP regions (init_cosmo_runmode and initial_setup do).
// ---------------------------------------------------------------------------
void reset_pdelta_dispatch(void)
{
  pdelta_type = -1;
}

// ---------------------------------------------------------------------------
// Dispatch code of Pdelta and Pdelta_at_a: 3 selects p_lin, else p_nonlin.
//
// Side effects: the first call that finds the run mode "linear" writes
// pdelta_type = 3. That first call must be serial (see the warm-up note
// above); later calls only read the static.
//
// Returns:
//   pdelta_type, 3 or -1
// ---------------------------------------------------------------------------
static inline int pdelta_dispatch(void)
{
  if (-1 == pdelta_type)
  {
    if (0 == strcmp(pdeltaparams.runmode,"linear"))
    {
      pdelta_type = 3;
    }
  }
  return pdelta_type;
}

// ---------------------------------------------------------------------------
// Matter power spectrum dispatch: p_lin when pdeltaparams.runmode is
// "linear", p_nonlin otherwise. The linear choice is latched in a static
// (pdelta_dispatch, shared with Pdelta_at_a) the first time the run mode
// reads "linear" and reused until the run mode changes
// (reset_pdelta_dispatch).
//
// Cache invalidation:
// none here; init_cosmo_runmode bumps cosmology.random when the run mode
// changes, and the tables read by p_lin/p_nonlin refresh on their own
// keys (see those headers).
//
// Returns:
//   P(io_kNL, io_a) in (c/H0)^3 units from the selected branch
// ---------------------------------------------------------------------------
double Pdelta(
    double io_kNL, // wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0)
    double io_a    // scale factor
  )
{
  double out_PK;
  const int P_type = pdelta_dispatch();
  // P_type encoding: 3 = linear (latched above when runmode is
  // "linear"); every other value - including the -1 "unset" latch -
  // falls through to p_nonlin
  switch (P_type) 
  {
    case 3:
      out_PK = p_lin(io_kNL, io_a);
      break;
    default:
      out_PK = p_nonlin(io_kNL, io_a);
      break;
  }
  return out_PK;
}

// ---------------------------------------------------------------------------
// Pdelta at one scale factor and n wavenumbers: out[m] = Pdelta(k[m], a),
// bitwise (Pdelta's dispatch, then p_lin_at_a or p_nonlin_at_a). The
// Limber fills call it once per quadrature node with the node's Limber
// wavenumbers k = (l + 1/2)/f_K of every multipole.
//
// Returns:
//   nothing; P(k[m], a) in (c/H0)^3 units into out[m]
// ---------------------------------------------------------------------------
void Pdelta_at_a(
    const double a,  // scale factor
    const double* k, // wavenumbers in (c/H0)^-1 units, length n
    const int n,     // number of wavenumbers
    double* out      // output, length n
  )
{
  switch (pdelta_dispatch())
  {
    case 3:
      p_lin_at_a(a, k, n, out);
      break;
    default:
      p_nonlin_at_a(a, k, n, out);
      break;
  }
}

// Compute log10(ell+1/2) once per grid. The physical k array remains
// available for the baryonic correction in the nonlinear reader.
double* limber_log_ell(
    const double* ell, // [n] multipoles
    const int n        // number of multipoles
  )
{
  double* logs = (double*) malloc1d(n);
  for (int i=0; i<n; i++) {
    logs[i] = log10(ell[i] + 0.5);
  }
  return logs;
}

// All modes in this row share f_K, so the split logarithm saves one
// log10 per multipole. Its rounding can change the final digits relative
// to log10(k/coverH0); the grids and physical power are unchanged.
void limber_power_row(
    const double a,       // cosmic scale factor
    const double* k,      // [n] physical wavenumbers in (c/H0)^-1
    const int n,          // number of multipoles
    double* out,          // [n] power in (c/H0)^3
    const double* logell, // [n] log10(ell+1/2)
    const double fk,      // transverse distance f_K in c/H0
    const int linear      // 1 selects linear power, 0 uses run mode
  )
{
  const double shift = log10(fk*cosmology.coverH0);
  if (linear || 3 == pdelta_dispatch()) {
    p_lin_at_a_grid(logell, shift, a, k, n, out);
  } else {
    p_nonlin_at_a_grid(logell, shift, a, k, n, out);
  }
}


// ---------------------------------------------------------------------------
// Comoving angular diameter distance f_K(chi). Bartelmann & Schneider
// 2001 (BS01) eqs 2.4, 2.30: f_K is a trigonometric, linear, or
// hyperbolic function of chi, depending on the curvature of the
// Universe.
//
// With K = Omega_m + Omega_v - 1 in (H0/c)^2 units (so the K_h =
// sqrt(|K|) of the code below is in H0/c units) and chi in c/H0
// units:
//
//   K >  1e-6:  f_K = sin(sqrt(K)*chi)/sqrt(K)
//   K < -1e-6:  f_K = sinh(sqrt(-K)*chi)/sqrt(-K)
//   else:       f_K = chi                          (flat)
//
// The 1e-6 threshold: at K = 0 the closed forms are 0/0, and their
// K -> 0 limit is chi. Treating |K| <= 1e-6 as flat drops the leading
// curvature term -K*chi^3/6, a fractional error |K|*chi^2/6 of at
// most a few times 1e-6 over the tabulated chi range.
//
// Parameters:
//   chi - comoving distance in c/H0 units
//
// Returns:
//   f_K(chi) in c/H0 units
// ---------------------------------------------------------------------------
double f_K(double chi)
{
  double K, K_h, f;
  K = (cosmology.Omega_m + cosmology.Omega_v - 1.);
  if (K > 1e-6) 
  { // closed
    K_h = sqrt(K); // K_h in units H0/c (K itself carries (H0/c)^2);
                   // BS01 eq. 2.30
    f = 1. / K_h * sin(K_h * chi);
  } else if (K < -1e-6) 
  { // open
    K_h = sqrt(-K);
    f = 1. / K_h * sinh(K_h * chi);
  } else 
  { // flat
    f = chi;
  }
  return f;
}

// ------------------------------------------------------------------------
// ------------------------------------------------------------------------
// Baryons
// ------------------------------------------------------------------------
// ------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Baryonic feedback ratio P(k)_bary/P(k)_DMO from hydro sims.
//
// Returns 1 when bary.is_Pk_bary == 0. Otherwise evaluates the GSL
// bilinear interpolator bary.interp2d of log10(P_bary/P_DMO) on the
// (log10 k, a) grid (bary.logk_bins, bary.a_bins; k in h/Mpc, so the
// input is converted with k_NL/coverH0).
//
// Outside the grid it extends the edge cell's bilinear form. It returns
// 10^result and aborts on GSL error.
//
// Cache invalidation:
// no static state; the bary tables are maintained by
// the baryons module (baryons.c).
//
// Returns:
//   P_bary/P_DMO at (k_NL, a), or 1 when baryonic feedback is off
// ---------------------------------------------------------------------------
double PkRatio_baryons(
    double k_NL, // wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0)
    double a     // scale factor
  )
{
  if (0 == bary.is_Pk_bary)
  {
    return 1.;
  } else
  {
    const double kintern = k_NL/cosmology.coverH0;
    double result;
    int status = gsl_interp2d_eval_extrap_e(bary.interp2d, bary.logk_bins,
      bary.a_bins, bary.log_PkR, log10(kintern), a, NULL, NULL, &result);
    if (status)
    {
      log_fatal(gsl_strerror(status));
      exit(1);
    }
    return pow(10.0, result);
  }
}

// ------------------------------------------------------------------------
// ------------------------------------------------------------------------
// MODIFIED GRAVITY
// ------------------------------------------------------------------------
// ------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Modified-gravity Sigma(a) hook (lensing-amplitude modification). This
// implementation is GR-only: it returns 0 for every a.
//
// Parameters:
//   a - scale factor (unused)
//
// Returns:
//   0.0
// ---------------------------------------------------------------------------
double MG_Sigma(double a __attribute__((unused))) {
  return 0.0;
}

// ============================================================================
// [SECTION] MASS VARIANCE OF TOTAL MATTER AND COLD MATTER
// ============================================================================
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// 1. Associate a smoothing radius with the halo mass.
//
//    Imagine spreading the halo's mass uniformly at the mean cosmic
//    density of the chosen field. The radius of that sphere is R:
//
//      M = (4 pi/3) rho_field R^3,
//      R = [3 M / (4 pi rho_field)]^(1/3).
//
//    Total matter uses rho_field = rho_crit Omega_m. Cold dark matter
//    plus baryons (cb) uses rho_field = rho_crit (Omega_m - Omega_nu).
//    R is a Lagrangian smoothing radius, not the smaller radius r_200m
//    of the collapsed halo used in its NFW profile.
//
// 2. Smooth the linear density field and calculate its variance.
//
//    A uniform sphere in real space has the Fourier-space window
//
//      W(x) = 3 (sin x - x cos x) / x^3,       x = k R.
//
//    Squaring the smoothed density and averaging gives
//
//      sigma^2(R,a) = integral dlnk Delta^2(k,a) W(kR)^2,
//      Delta^2(k,a) = k^3 P(k,a) / (2 pi^2).
//
//    Delta^2 is the variance per logarithmic interval in wavenumber.
//    For cb the build integrates P_cb at this a, rather than growing a
//    z=0 variance with a single growth factor. Massive neutrinos make the
//    growth depend on k, hence on the mass scale being smoothed.
//
// 3. Replace a separate integral at every R by a Fourier transform.
//
//    Put u = ln k. Divide Delta^2 by a smooth power law k^b before
//    taking its Fourier transform:
//
//      g(u,a) = exp(-b u) Delta^2(exp(u),a).
//
//    This division reduces the difference between the two ends of the
//    finite input interval. The number b is called the FFTLog bias;
//    it is a numerical choice, unrelated to the physical halo bias.
//    The power k^b is restored analytically below.
//
//    On an evenly spaced u grid the FFT writes g as a sum of modes
//    exp(i eta u). Restoring k^b turns each mode into k^s, where
//
//      s = b + i eta.
//
//    The variance integral of this one mode can be done analytically.
//    Substituting x = kR gives dlnk = dx/x and k^s = x^s R^(-s):
//
//      integral dlnk k^s W(kR)^2
//        = R^(-s) integral_0^infinity dx x^(s-1) W(x)^2
//        = R^(-s) Mellin(s).
//
//    The last integral defines the Mellin transform of W^2. Its closed
//    form is a ratio of Gamma functions (valid for 0 < Re(s) < 4):
//
//                      (9 pi/2) Gamma(4-s) Gamma(s/2)
//      Mellin(s) = ------------------------------------------------- .
//                  2^(4-s) Gamma((5-s)/2)^2 Gamma(4-s/2)
//
//    Thus no oscillatory mode needs a numerical integration.
//    Multiply each FFT coefficient by Mellin(s), then sum the modes
//    at every lnR with an inverse FFT. The factor R^(-b) restores the
//    real power removed before the forward transform.
//
// 4. Obtain the mass slope from the same Fourier coefficients.
//
//    The only R dependence of a mode is R^(-s). Therefore
//
//      d[R^(-s)]/dlnR = -s R^(-s).
//
//    A second inverse FFT, with Mellin(s) replaced by -s Mellin(s),
//    gives d sigma^2/dlnR. No finite difference in mass is required.
//    Since M is proportional to R^3 and sigma is sqrt(sigma^2),
//
//      dln sigma/dlnM = (1 / (6 sigma^2)) d sigma^2/dlnR.
//
// 5. Store the result on the grids used by the halo integrals.
//
//    FFTLog returns values uniformly spaced in lnR. A cubic spline
//    evaluates them at the desired lnM nodes. Repeat this calculation
//    for each scale factor and each field. The public readers then
//    interpolate these tables in lnM and a.
//
// Units throughout this calculation:
//   k: h/Mpc; R: Mpc/h; M: M_sun/h; P: (Mpc/h)^3.
//   The variance and its logarithmic slope are dimensionless.
//
// The work arrays below live between calls. Arrays of the same shape
// share one allocation, with a documented extra index for their role.
// All rows use the aligned allocators in basics.c, including the FFTW
// complex rows. Each thread writes only its own work rows.
// ---------------------------------------------------------------------------
static struct sigma_fields_cache {
  uint64_t cosmology_tag; // cosmology generation represented by the tables
  uint64_t ntable_tag;    // numerical-settings generation used for the grids

  int nfft;              // transform length, including appended zeros
  int ninput;            // k nodes containing the continued power spectrum
  int nradial;           // radius nodes of the spline, with end margins
  int nthreads;          // number of threads with allocated work buffers
  int base_mass_nodes;
  double mass_min;
  double mass_max;
  double sigma_min;
  int nmass;             // mass nodes in each output row
  int na;                // scale-factor nodes in each output table
  int nk;                // k nodes in the supplied power-spectrum table

  double lnk0;           // natural logarithm of the first supplied k in h/Mpc
  double dlnk;           // spacing in lnk, also the FFT output spacing in lnR
  double lnm0;           // ln of the minimum halo mass in M_sun/h
  double lnm1;           // ln of the maximum halo mass in M_sun/h
  double dlnm;           // spacing between output mass nodes in lnM
  double amin;           // smallest tabulated scale factor
  double da;             // spacing between scale-factor nodes

  // [quantity][field][a][mass]: quantity 0 = ln(sigma^2/a^2),
  // quantity 1 = dln sigma/dlnM; field 0 = matter, field 1 = cb.
  double**** table;      // cached variance and mass slope for both fields

  // [thread][role][FFT node]: role 0 = input g, role 1 = variance,
  // role 2 = its lnR derivative (before normalization and splining).
  double*** fft_real;    // each thread's real input and two inverse-FFT outputs

  // [thread][role][radial node]: role 0 = cubic coefficients,
  // role 1 = temporary values for the tridiagonal spline solve.
  double*** spline_work; // each thread's spline coefficients and workspace

  // [2*thread+role][frequency]: role 0 = forward FFT of g,
  // role 1 = forward coefficients multiplied by the integration kernel.
  fftw_complex** fft_complex; // each thread's forward FFT and kernel product

  double** mellin;       // [amplitude/phase][frequency], grid-only kernel
  fftw_complex** kernel; // [2*field+derivative][frequency], shifted kernel
  fftw_plan plan_forward; // cached instructions for the real-to-complex FFT
  fftw_plan plan_inverse; // cached instructions for the complex-to-real FFT
} sigma_fields_ = {0};


// ---------------------------------------------------------------------------
// Choose an even transform length that FFTW can factor efficiently.
//
// A direct discrete Fourier transform of N samples evaluates N sums,
// each containing N terms: its work grows as N^2. An FFT reduces that
// work by splitting the transform into smaller transforms and combining
// their results. If N = r*m, one such step splits the problem into r
// transforms of length m. The number r is the radix of that step.
//
// Small radices mean each combination step handles only a few values.
// FFTW has efficient routines for these short transforms, particularly
// lengths 2, 3, 5 and 7. When N is a product of those factors, FFTW can
// repeatedly split it into these small pieces.
//
// For example, 1024 = 2^10 permits repeated radix-2 splits. A large prime
// length cannot be split this way and needs a different, potentially
// more expensive algorithm. FFTW supports such lengths too; they are not
// invalid.
//
// The build therefore appends zeros until the length has only the
// chosen prime factors, as in the non-Limber calculation. It also
// requires an even N, so the real-FFT indexing has a Nyquist coefficient
// at N/2; the even requirement is this implementation's convention, not
// an FFTW limit.
//
// The shared next_even_fft_size_radix7 helper selects the first even
// length with no prime factor above 7. This wrapper keeps the FFT length
// within the int range used by the sigma^2 tables.
//
// Parameters:
//   length - number of physical input samples; must be at least two
//
// Returns:
//   the smallest qualifying even length >= length. The caller fills
//   the added entries with zeros after continuing the physical spectrum
//   across the chosen k range; the helper changes no sampling interval.
// ---------------------------------------------------------------------------
static int sigma2_fft_size(
    int length  // minimum transform length
  )
{
  if (length < 2 || length == INT_MAX) {
    log_fatal("sigma2_fft_size: at least two input samples are required");
    exit(1);
  }

  const long found = next_even_fft_size_radix7((long) length);
  if (found > INT_MAX) {
    log_fatal("sigma2_fft_size: no representable transform length");
    exit(1);
  }
  return (int) found;
}


// ---------------------------------------------------------------------------
// Natural cubic spline on the evenly spaced lnR grid.
//
// Why a spline is needed:
//   the inverse FFT gives sigma^2 at its own radii, while halo integrals
//   ask for values at a different set of mass nodes. The spline
//   interpolates ln(sigma^2/a^2) and dln sigma/dlnM, which vary
//   smoothly with lnR.
//
// Write the polynomial in interval j as
//
//   S(x_j + t) = y_j + B_j t + C_j t^2 + E_j t^3,    0 <= t <= h,
//
// where x = lnR, h is the grid spacing, and y_j is the supplied value.
// Matching S and its first two derivatives at neighboring nodes gives
//
//   C_(j-1) + 4 C_j + C_(j+1) = 3 (y_(j-1) - 2 y_j + y_(j+1)) / h^2.
//
// This linear system has only three nonzero diagonals. The first loop
// eliminates the lower diagonal; the second substitutes backward to
// obtain every C_j. The caller then constructs
//
//   B_j = (y_(j+1)-y_j)/h - h (C_(j+1)+2 C_j)/3,
//   E_j = (C_(j+1)-C_j)/(3 h).
//
// The natural boundary condition sets C=0 at both ends (S''=0).
// The physical variance need not have zero curvature there, so the
// caller supplies extra radius nodes beyond both ends of the requested
// mass range.
//
// This moves that artificial boundary away from all queried masses; its
// effect decays rapidly through the tridiagonal equations.
//
// Parameters:
//   values  - y_j on the uniform lnR grid, including extra end nodes
//   count   - number of radial nodes
//   spacing - h = delta lnR
//   coeff   - output C_j = S''(x_j)/2, length count
//   scratch - temporary reciprocal diagonal entries, length count
//
// Returns:
//   nothing; fills coeff and overwrites scratch. Both arrays are
//   supplied by the caller, so this function allocates no memory.
//   Parallel callers must provide a separate pair for each thread.
// ---------------------------------------------------------------------------
static void sigma2_spline_coeffs(
    const double* restrict values, // function on a uniform grid
    const int count,               // number of radial nodes
    const double spacing,          // spacing in lnR
    double* restrict coeff,        // half the second derivative
    double* restrict scratch       // elimination multipliers
  )
{
  const double rhs_scale = 3.0/(spacing*spacing);

  // Left natural boundary and forward elimination of the lower diagonal.
  coeff[0] = 0.0;
  scratch[0] = 0.0;
  for (int node=1; node<count-1; node++) {
    const double rhs = rhs_scale*(values[node-1] - 2.0*values[node]
                                 + values[node+1]);
    scratch[node] = 1.0/(4.0 - scratch[node-1]);
    coeff[node] = (rhs - coeff[node-1])*scratch[node];
  }

  // Right natural boundary, then solve for the remaining coefficients.
  coeff[count-1] = 0.0;

  for (int node=count-2; node>0; node--) {
    coeff[node] -= scratch[node]*coeff[node+1];
  }
}


// ---------------------------------------------------------------------------
// Analytic endpoint tails of the FFTLog variance.
//
// FFTLog makes g(k) = k^-b Delta^2(k) periodic. If an endpoint power law
// Delta^2 = A k^s grows after this weighting, its distant periodic image
// can contaminate an otherwise converged smoothing integral. For example,
// P proportional to k^-2 has s = 1 > b = 0.8 and gave a 9.7% error in R_NL.
//
// Here s is the endpoint slope of Delta^2, not of P and not the FFT bias:
// s = 3 + dlnP/dlnk. At each scale-factor row, use the first two supplied
// k nodes for s_low and the last two for s_high, after interpolating lnP
// to that row's redshift. Each amplitude is A = Delta^2(k_end)/k_end^s.
//
// These measured slopes can change with redshift and cosmology; b = 0.8
// remains fixed. Low-k growth occurs when s_low < b; high-k growth when
// s_high > b. The constant high-k case s_high = b is treated too below.
// Extending the same growing tail to larger k does not cure that image.
//
// Subtract each growing endpoint power law at all k before the transform,
// then add its analytic infinite integral A R^-s Mellin_W(s). Linearity
// makes this an identity for the supplied spectrum, not a change of its
// extrapolation. This removes the growing weighted endpoint terms.
//
// Ordinary turnover spectra already decay after weighting and retain
// the original path. The matched-bias constant is handled below too.
// Each row owns this small descriptor; the shared FFT kernels and plans
// still depend only on the fixed bias and geometry.
//
// Index 0 of every member is the low-k end, index 1 the high-k end.
// ---------------------------------------------------------------------------
struct sigma2_tails {
  int use[2];          // low/high tails that need analytic subtraction
  double exponent[2];  // s = d ln Delta^2 / d ln k at each endpoint
  double ln_delta[2];  // ln Delta^2 at the corresponding input endpoint
  double lnk[2];       // endpoint ln(k), with k in h/Mpc
  double ln_mellin[2]; // logarithm of the window's real Mellin integral
};

// ---------------------------------------------------------------------------
// Fill one scale-factor row's tail descriptor (struct sigma2_tails).
//
// For each end, the row's ln P at the two outermost k nodes (interpolated
// linearly in z with the row's fraction) gives the Delta^2 slope s and
// ln Delta^2 at the endpoint. The end needs a tail when s < bias (low k)
// or s >= bias (high k), with a shared 1e-10 margin.
//
// For a used tail the function also stores ln of the window's Mellin
// integral at the real s: the top-hat ratio of Gamma functions, or
// Gamma(s/2)/2 for the Gaussian window.
//
// Validation: a used tail needs finite s > 0 and, for the top-hat
// window, s < 4; the caller reports failures after its worker loop.
//
// Thread safety: writes only this row's outputs. A bad slope returns
// its status so the caller logs after the OpenMP team has joined.
//
// Returns:
//   zero after filling *tails; 1 for a nonpositive/nonfinite slope,
//   2 for a top-hat high-k slope at least four.
// ---------------------------------------------------------------------------
static int sigma2_prepare_tails(
  double* const* power, // supplied log-power table, including its axes
  const int nk, // number of supplied wavenumbers
  const int lower, // lower redshift index
  const double fraction, // linear redshift interpolation weight
  const double lnk0, // first supplied ln(k)
  const double dlnk, // uniform ln(k) spacing
  const double bias, // fixed FFTLog weighting exponent
  const int gaussian, // one for Gaussian smoothing, zero for top-hat
  struct sigma2_tails* tails, // output owned by this scale-factor row
  double* bad_exponent // invalid slope for the serial error message
)
{
  for (int end=0; end<2; end++) {
    // endpoint slope and amplitude of Delta^2 = k^3 P/(2 pi^2) at this row
    const int left = (0 == end) ? 0 : nk-2;
    const double first = power[left][lower]
        +fraction*(power[left][lower+1]-power[left][lower]);
    const double second = power[left+1][lower]
        +fraction*(power[left+1][lower+1]-power[left+1][lower]);
    const double exponent = 3.0+(second-first)/dlnk;
    tails->exponent[end] = exponent;
    tails->lnk[end] = lnk0+(0 == end ? 0 : nk-1)*dlnk;
    const double endpoint = (0 == end) ? first : second;
    tails->ln_delta[end] = endpoint+3.0*tails->lnk[end]
        -log(2.0*M_PI*M_PI);

    // Assign a bias-matched tail to the high-k correction as well: its
    // weighted amplitude is constant, and zero FFT padding would leave
    // a small offset whose parameter derivative grows as the step shrinks.
    // The small shared threshold keeps roundoff in a matched spectrum
    // from selecting inconsistent low/high treatments in different rows.
    tails->use[end] = (0 == end) ? exponent < bias-1.e-10
                                : exponent >= bias-1.e-10;
    if (0 == tails->use[end]) {
      continue;
    }

    // validation, then the window's Mellin integral at the real s
    if (!isfinite(exponent) || !(0.0 < exponent)) {
      *bad_exponent = exponent;
      return 1;
    }
    if (0 == gaussian) {
      if (!(exponent < 4.0)) {
        *bad_exponent = exponent;
        return 2;
      }
      tails->ln_mellin[end] = log(4.5*M_PI)
          +gsl_sf_lngamma(4.0-exponent)+gsl_sf_lngamma(exponent/2.0)
          -(4.0-exponent)*log(2.0)
          -2.0*gsl_sf_lngamma((5.0-exponent)/2.0)
          -gsl_sf_lngamma(4.0-exponent/2.0);
    } else {
      tails->ln_mellin[end] = gsl_sf_lngamma(exponent/2.0)-log(2.0);
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------
// FFT input at one continued k node with the used tails subtracted:
// g(k) = k^-bias Delta^2(k) minus the weighted endpoint power laws
// A k^(s - bias).
//
// The primary tail is the low-k one, unless that end needs none or the
// node lies at or beyond the high-k end of a used high-k tail. Beyond
// its own endpoint the spectrum is that continued power law, so the
// primary residual is exactly zero there.
//
// Inside the table the primary difference is formed as
// exp(logvalue) - exp(logtail) = -exp(logvalue)*expm1(logtail - logvalue),
// which keeps full relative precision when the two terms are close (no
// cancellation of two rounded exponentials). The other used tail is then
// subtracted directly.
//
// Callers use it only when at least one tail is used (correct_tail).
//
// Returns:
//   the residual g(k) at node source, in the FFT input's units.
// ---------------------------------------------------------------------------
static inline double sigma2_tail_residual(
  const double lnP, // interpolated or continued ln(P)
  const double lnk, // requested ln(k)
  const int source, // integer input-grid index, possibly outside the table
  const int nk, // number of supplied k nodes
  const double bias, // fixed FFTLog weighting exponent
  const struct sigma2_tails* tails // this row's analytic endpoint terms
)
{
  // ln g = ln(k^-bias Delta^2) at this node
  const double logvalue = lnP+(3.0-bias)*lnk-log(2.0*M_PI*M_PI);

  // pick the primary tail and whether this node is on its continued power law
  int primary = 0;
  if (0 == tails->use[0]) {
    primary = 1;
  }
  if (source >= nk-1) {
    if (0 != tails->use[1]) {
      primary = 1;
    }
  }
  double result = 0.0;
  int continued = 0;
  if (0 == primary) {
    if (source <= 0) {
      continued = 1;
    }
  } else {
    if (source >= nk-1) {
      continued = 1;
    }
  }

  // primary residual without cancellation (header)
  if (0 == continued) {
    const double logtail = tails->ln_delta[primary]
        +tails->exponent[primary]*(lnk-tails->lnk[primary])-bias*lnk;
    result = -exp(logvalue)*expm1(logtail-logvalue);
  }

  // Beyond its own endpoint P is exactly that continued power law.
  // The primary residual is zero there by algebra, not subtraction of
  // huge rounded exponentials. A second tail is still subtracted.
  const int other = 1-primary;
  if (0 != tails->use[other]) {
    result -= exp(tails->ln_delta[other]
        +tails->exponent[other]*(lnk-tails->lnk[other])-bias*lnk);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Add back the analytic integral of every used tail at one radius:
// A R^-s Mellin_W(s) to the variance and -s times it to its lnR
// derivative, both in the unnormalized units of the inverse FFT
// (factors nfft and R^bias), so the normalization that follows treats
// them like the transform.
//
// Returns:
//   nothing; updates *variance and *derivative in place.
// ---------------------------------------------------------------------------
static inline void sigma2_restore_tails(
  double* variance, // unnormalized inverse FFT at this radius
  double* derivative, // its unnormalized d/dlnR transform
  const double lnR, // ln(R / (Mpc/h)): the logarithm of the radius
  const double bias, // fixed FFTLog weighting exponent
  const double lnnfft, // logarithm of the FFTW normalization
  const struct sigma2_tails* tails // this row's analytic endpoint terms
)
{
  for (int end=0; end<2; end++) {
    if (0 == tails->use[end]) {
      continue;
    }
    const double exponent = tails->exponent[end];
    // Express the analytic term in the same nfft R^b units as the
    // inverse FFT. Its derivative is -s times its variance contribution.
    const double value = exp(tails->ln_delta[end]+tails->ln_mellin[end]
        -exponent*tails->lnk[end]+(bias-exponent)*lnR+lnnfft);
    *variance += value;
    *derivative -= exponent*value;
  }
}


// ---------------------------------------------------------------------------
// Build both fields' variance and mass-slope tables at all scale factors.
//
// The derivation above explains the integral; this function implements
// it in three stages:
//
//   1. Set the grids and allocate work arrays. Cache two FFTW plans and
//      the Mellin transform of W^2. These depend on grid geometry, not
//      on the amplitudes of the power spectra.
//
//   2. Map mass to radius for this cosmology. The two mean densities
//      give different radius origins. Shift the cached Mellin kernel
//      to each origin and form the derivative kernel once per field.
//
//   3. For each (field, a) row, read P(k,a), take one forward FFT and
//      two inverse FFTs, then interpolate from lnR to the mass grid.
//
// Input range and padding are different operations:
//   The supplied spectrum is continued to lower and higher k with its
//   edge power laws, just as p_lin does. This retains high-k power that
//   contributes to small halos.
//
//   Only after that physical continuation are zeros appended, if
//   necessary, to reach a transform length that FFTW can factor
//   efficiently. The two operations must not be swapped.
//
// Threading and plan reuse follow cfftlog_ells_p1/p2 in
// nonlimber/cosmo2D_nonlimber.c:
//   FFTW planning is done here, outside OpenMP, only when the workspace
//   is rebuilt. Cosmology changes reuse those plans.
//
//   Parallel workers execute a shared plan on their own arrays through
//   FFTW's new-array interface. Each worker completes an entire
//   (field, a) row, so no sum or temporary array is shared between
//   workers.
//
// Cache invalidation:
//   geometry/workspace: Ntable.random, k grid, mass/a limits, threads
//   table values:      cosmology.random, or any geometry rebuild
//   Mellin factors:    only a geometry rebuild; shared by both fields
//
// Parameters:
//   none. Reads cosmology.lnPL and lnPL_cb, the mean densities, limits,
//   and Ntable. The spectrum axes are lnPL[i][nz] = log10 k_i and
//   lnPL[nk][j] = z_j; lnPL[i][j] contains ln P(k_i,z_j).
//
// Returns:
//   nothing; fills sigma_fields_.table. If P_cb is absent, only the
//   total-matter table is filled; a cb request is rejected by the reader.
//
// Call once outside any consumer's OpenMP loop to build the lazy cache.
// Subsequent reads of the unchanged cache return immediately.
// ---------------------------------------------------------------------------
static void sigma2_fields_build(void)
{
  // Parallel consumers read the table warmed by the serial caller.
  // A nested OpenMP team can have a different prospective team size.
  if (NULL != sigma_fields_.table
      && !fdiff2(sigma_fields_.cosmology_tag, cosmology.random)
      && !fdiff2(sigma_fields_.ntable_tag, Ntable.random)
      && sigma_fields_.amin == limits.a_min
      && sigma_fields_.na == Ntable.N_a
      && sigma_fields_.base_mass_nodes == Ntable.N_M[NODES_DENSE]
      && sigma_fields_.mass_min == limits.halo_m[RANGE_MIN]
      && sigma_fields_.mass_max == limits.halo_m[RANGE_MAX]
      && sigma_fields_.sigma_min == limits.halo_sigma_min
      && (omp_in_parallel() ||
          sigma_fields_.nthreads == omp_get_max_threads())) {
    return;
  }
  if (omp_in_parallel()) {
    log_fatal("Warm the variance tables before entering a parallel region");
    exit(1);
  }



  // --- 1a. CHOOSE THE INPUT k GRID AND OUTPUT MASS/a GRIDS ---

  // FFTLog divides Delta^2 by k^bias before transforming, then restores
  // that power analytically. The weighting must balance two errors:
  // a large bias amplifies roundoff through R^-bias at tiny radii,
  // whereas a small bias leaves more power in periodic FFT images.
  //
  // Bias 0.8 agrees with a doubled FFT interval at both ends of this
  // mass range. This changes numerical weighting, not P(k) or the window.
  const double bias = 0.8;        // power divided out before the FFT
  const double kmin = 1.e-7;      // h/Mpc: low-k continuation
  const double kmax = 1.e25;      // h/Mpc: log-log continuation for tiny M
  const int padding = 16;        // radial spline boundary margin
  const int nk = cosmology.lnPL_nk;
  const int nz = cosmology.lnPL_nz;
  const int threads = omp_get_max_threads();

  if (NULL == cosmology.lnPL || nk < 2 || nz < 2) {
    log_fatal("sigma2_field needs a linear power table with at least two "
              "k and z nodes; call set_linear_power_spectrum first");
    exit(1);
  }

  // The likelihood supplies uniform log10 k nodes. Convert the origin
  // and spacing to natural logarithms, the coordinate used by FFTLog.
  const double lnk0 = log(10.0)*cosmology.lnPL[0][nz];
  const double dlnk = log(10.0)*(cosmology.lnPL[nk-1][nz]
                                - cosmology.lnPL[0][nz])/(nk-1);

  if (!(dlnk > 0.0)) {
    log_fatal("sigma2_field: the input k grid must be increasing");
    exit(1);
  }

  // Continue on the same grid until both integration bounds are covered.
  // first/last are integer offsets relative to the first supplied k node;
  // first may be negative when the continuation reaches lower k.
  const double begin = floor((log(kmin)-lnk0)/dlnk);
  const double end = ceil((log(kmax)-lnk0)/dlnk);
  if (!(begin >= INT_MIN && end <= INT_MAX && end > begin &&
        end-begin < INT_MAX-1)) {
    log_fatal("The extended variance grid exceeds the FFT index range");
    exit(1);
  }
  const int first = (int) begin;
  const int last = (int) end;
  const int ninput = last-first+1;
  const int nfft = sigma2_fft_size(ninput);

  // The conjugate FFT grid has spacing delta lnR = delta lnk.
  // Since lnM = 3 lnR + constant, the required radius interval spans
  // one third of the mass interval in logarithmic coordinates.
  // Extra radius nodes on each side protect the cubic spline from its
  // artificial zero-curvature boundary condition.
  //
  // Append low-mass nodes at the existing lnM spacing. Stretching the
  // same number of nodes over the wider interval would coarsen all HOD
  // lookups. Anchoring at the upper mass keeps the original nodes.
  if (Ntable.N_M[NODES_DENSE] < 2) {
    log_fatal("Invalid variance mass grid");
    exit(1);
  }
  const double dlnm = log(limits.halo_m[RANGE_MAX]
                         /limits.halo_m[RANGE_MIN])
                      /(Ntable.N_M[NODES_DENSE]-1);
  const double extra_nodes = ceil(log(limits.halo_m[RANGE_MIN]
                                      /limits.halo_sigma_min)/dlnm);
  if (!isfinite(extra_nodes) ||
      extra_nodes < 0 || extra_nodes > INT_MAX - Ntable.N_M[NODES_DENSE]) {
    log_fatal("Invalid variance mass grid");
    exit(1);
  }
  const int extra = (int) extra_nodes;
  const int nmass = Ntable.N_M[NODES_DENSE]+extra;
  const int na = Ntable.N_a;
  const double lnm0 = log(limits.halo_m[RANGE_MIN])-extra*dlnm;
  const double lnm1 = log(limits.halo_m[RANGE_MAX]);
  const double radial_count =
    ceil((lnm1-lnm0)/(3.0*dlnk))+2.0*padding+1.0;
  if (!isfinite(radial_count) || radial_count < 2.0 ||
      radial_count > nfft || nmass < 2 || na < 2) {
    log_fatal("sigma2_field: incompatible FFT/mass/a grid; use finer "
              "logarithmic k sampling and at least two mass and a nodes");
    exit(1);
  }
  const int nradial = (int) radial_count;



  // --- 1b. REUSE THE WORKSPACE, OR REBUILD IT IF ITS SHAPE CHANGED ---

  if (NULL == sigma_fields_.table
      || fdiff2(sigma_fields_.ntable_tag, Ntable.random)
      || sigma_fields_.nk != nk
      || sigma_fields_.lnk0 != lnk0
      || sigma_fields_.dlnk != dlnk
      || sigma_fields_.nthreads != threads
      || sigma_fields_.base_mass_nodes != Ntable.N_M[NODES_DENSE]
      || sigma_fields_.mass_min != limits.halo_m[RANGE_MIN]
      || sigma_fields_.mass_max != limits.halo_m[RANGE_MAX]
      || sigma_fields_.sigma_min != limits.halo_sigma_min
      || sigma_fields_.nmass != nmass || sigma_fields_.na != na
      || sigma_fields_.lnm0 != lnm0
      || sigma_fields_.lnm1 != lnm1
      || sigma_fields_.amin != limits.a_min) {
    // Each multidimensional allocator returns one owned block. Free it
    // once, including its row pointers; never free the individual rows.
    if (NULL != sigma_fields_.table) {
      fftw_destroy_plan(sigma_fields_.plan_forward);
      fftw_destroy_plan(sigma_fields_.plan_inverse);
      free(sigma_fields_.table);
      free(sigma_fields_.fft_real);
      free(sigma_fields_.spline_work);
      free(sigma_fields_.fft_complex);
      free(sigma_fields_.kernel);
      free(sigma_fields_.mellin);
    }

    sigma_fields_.table = (double****) malloc4d(2, 2, na, nmass);
    sigma_fields_.fft_real = (double***) malloc3d(threads, 3, nfft);
    sigma_fields_.spline_work = (double***) malloc3d(threads, 2, nradial);
    sigma_fields_.fft_complex =
        (fftw_complex**) malloc2d_fftwc(2*threads, nfft/2+1);
    sigma_fields_.kernel = (fftw_complex**) malloc2d_fftwc(4, nfft/2+1);
    sigma_fields_.mellin = (double**) malloc2d(2, nfft/2+1);

    // The plans describe transforms of length nfft, not a cosmology.
    // Plan against thread zero's aligned arrays. During execution each
    // thread supplies its own equally aligned rows to the same plan.
    // FFTW_ESTIMATE chooses the transform recipe without timing trial
    // transforms; later execute calls apply that recipe to new data.
    sigma_fields_.plan_forward = fftw_plan_dft_r2c_1d(nfft,
        sigma_fields_.fft_real[0][0], sigma_fields_.fft_complex[0],
        FFTW_ESTIMATE);
    sigma_fields_.plan_inverse = fftw_plan_dft_c2r_1d(nfft,
        sigma_fields_.fft_complex[1], sigma_fields_.fft_real[0][1],
        FFTW_ESTIMATE);

    sigma_fields_.nfft = nfft;
    sigma_fields_.ninput = ninput;
    sigma_fields_.nradial = nradial;
    sigma_fields_.nthreads = threads;
    sigma_fields_.base_mass_nodes = Ntable.N_M[NODES_DENSE];
    sigma_fields_.mass_min = limits.halo_m[RANGE_MIN];
    sigma_fields_.mass_max = limits.halo_m[RANGE_MAX];
    sigma_fields_.sigma_min = limits.halo_sigma_min;
    sigma_fields_.nmass = nmass;
    sigma_fields_.na = na;
    sigma_fields_.nk = nk;
    sigma_fields_.lnk0 = lnk0;
    sigma_fields_.dlnk = dlnk;
    sigma_fields_.lnm0 = lnm0;
    sigma_fields_.lnm1 = lnm1;
    sigma_fields_.dlnm = (lnm1-lnm0)/(nmass-1);
    sigma_fields_.amin = limits.a_min;
    sigma_fields_.da = (1.0-limits.a_min)/(na-1);



    // --- 1c. INTEGRATE EACH FOURIER MODE ANALYTICALLY ---

    // Like the non-Limber c-window cache, the Mellin factors depend on
    // the FFT grid, not the cosmology. Evaluate the Gamma functions
    // once here; both fields and every a row reuse them below.
    for (int mode=0; mode<=nfft/2; mode++) {
      const double eta = 2.0*M_PI*mode/(nfft*dlnk);

      // GSL returns ln|Gamma| and arg(Gamma), so products and ratios
      // of potentially enormous Gamma values become sums of logarithms.
      // With s = bias + i eta, the four entries are the Gamma factors
      // in Mellin(s), in the order written in the derivation above.
      gsl_sf_result amplitude[4]; // logarithms of the four Gamma magnitudes
      gsl_sf_result phase[4];     // complex arguments of the four Gamma factors
      gsl_sf_lngamma_complex_e(4.0-bias, -eta, &amplitude[0], &phase[0]);
      gsl_sf_lngamma_complex_e(bias/2.0, eta/2.0, &amplitude[1], &phase[1]);
      gsl_sf_lngamma_complex_e((5.0-bias)/2.0, -eta/2.0,
                               &amplitude[2], &phase[2]);
      gsl_sf_lngamma_complex_e(4.0-bias/2.0, -eta/2.0,
                               &amplitude[3], &phase[3]);

      // Numerator factors add; denominator factors subtract. Gamma
      // ((5-s)/2) is squared, hence its coefficient of two below.
      const double lnamp = log(4.5*M_PI) + amplitude[0].val + amplitude[1].val
          -(4.0-bias)*log(2.0)-2.0*amplitude[2].val-amplitude[3].val;
      const double angle = phase[0].val+phase[1].val+eta*log(2.0)
          -2.0*phase[2].val-phase[3].val;

      // A finite FFT treats its input as periodically repeating. The
      // meeting of the two distant k endpoints can create oscillations
      // in the result. Reduce the highest-frequency coefficients with
      // a smooth window, leaving the lower-frequency modes untouched.
      // The window t-sin(2 pi t)/(2 pi) joins 0 and 1 with zero slope.
      const double fraction = 2.0*mode/nfft;
      double window = 1.0;
      if (fraction > 0.75) {
        const double taper = (1.0-fraction)/0.25;
        window = taper-sin(2.0*M_PI*taper)/(2.0*M_PI);
      }

      sigma_fields_.mellin[0][mode] = exp(lnamp)*window;
      sigma_fields_.mellin[1][mode] = angle;
    }
  }



  // --- 2. THIS COSMOLOGY: MASS-RADIUS MAPS AND THE TWO KERNELS ---

  const int nfields = (NULL == cosmology.lnPL_cb) ? 1 : 2;
  double lnR0[2];
  const double lnkin = lnk0+first*dlnk;

  // rho_crit is stored per (c/H0)^3. Convert to the Mpc/h volume unit
  // before solving M = (4 pi/3) rho_field R^3 for the smoothing radius.
  const double rho_unit = cosmology.rho_crit/pow(cosmology.coverH0, 3.0);

  for (int field=0; field<nfields; field++) {
    double omega = cosmology.Omega_m;
    if (field == HALO_FIELD_CB) {
      omega -= cosmology.Omega_nu;
    }

    if (omega <= 0.0) {
      log_fatal("sigma2_field: Omega_field = %g must be positive", omega);
      exit(1);
    }

    // Radius of the minimum tabulated mass, then move left by the
    // extra spline nodes. Different mean densities shift this origin.
    lnR0[field] = (lnm0-log(4.0*M_PI*rho_unit*omega/3.0))/3.0-padding*dlnk;

    // Fourier coefficients refer to samples starting at lnkin, whereas
    // the output must start at lnR0. Account for both nonzero origins
    // with exp[-i eta (lnkin+lnR0)] multiplying Mellin(s).
    for (int mode=0; mode<=nfft/2; mode++) {
      const double eta = 2.0*M_PI*mode/(nfft*dlnk);
      const double angle = sigma_fields_.mellin[1][mode]
          -eta*(lnkin+lnR0[field]);
      const double amplitude = sigma_fields_.mellin[0][mode];

      // FFTW's inverse uses exp(+i eta lnR), while the integrated mode
      // varies as exp(-i eta lnR). Conjugate both the kernel here and
      // the forward coefficient below to obtain the required real sum.
      const double real_kernel = amplitude*cos(angle);
      const double imag_kernel = -amplitude*sin(angle);
      sigma_fields_.kernel[2*field][mode][0] = real_kernel;
      sigma_fields_.kernel[2*field][mode][1] = imag_kernel;

      // Differentiating R^(-bias-i*eta) gives -(bias+i*eta).
      // Conjugation reverses that sign of i in the inverse-FFT kernel.
      sigma_fields_.kernel[2*field+1][mode][0] =
          -bias*real_kernel-eta*imag_kernel;
      sigma_fields_.kernel[2*field+1][mode][1] =
          -bias*imag_kernel+eta*real_kernel;
    }
  }



  // --- 3. TRANSFORM EACH (FIELD, a) ROW INDEPENDENTLY ---

  // collapse(2) treats the (field,row) pairs as one list of independent
  // jobs. schedule(static) divides that list among the workers. A worker
  // finishes a row before reusing its scratch arrays for the next one.
  const size_t tail_rows = (size_t)nfields*(size_t)na;
  if (tail_rows > SIZE_MAX/sizeof(double) ||
      tail_rows > SIZE_MAX/sizeof(int)) {
    log_fatal("sigma2_fields: tail status size overflow");
    exit(1);
  }
  int* tail_problem = calloc(tail_rows, sizeof(int));
  double* tail_slope = malloc(tail_rows*sizeof(double));
  if (NULL == tail_problem || NULL == tail_slope) {
    log_fatal("sigma2_fields: cannot allocate tail status");
    exit(1);
  }
  int bad_row = INT_MAX;
  #pragma omp parallel for collapse(2) schedule(static) reduction(min:bad_row)
  for (int field=0; field<nfields; field++) {
    for (int row=0; row<na; row++) {
      const int thread = omp_get_thread_num();

      // Each work/output row occupies a separate region of memory.
      // restrict promises that stores through one local pointer cannot
      // change values read through another, so the compiler need not
      // reload them to account for possible overlap. The calculations
      // below use these local pointers to make that promise effective.
      //
      // The thread index also gives each worker its own scratch rows;
      // workers share no writable data during the row calculation.
      double* restrict input = sigma_fields_.fft_real[thread][0];
      double* restrict radial = sigma_fields_.fft_real[thread][1];
      double* restrict derivative = sigma_fields_.fft_real[thread][2];

      double* restrict coeff = sigma_fields_.spline_work[thread][0];
      double* restrict scratch = sigma_fields_.spline_work[thread][1];

      double* restrict variance = sigma_fields_.table[0][field][row];
      double* restrict slope = sigma_fields_.table[1][field][row];

      fftw_complex* restrict forward = sigma_fields_.fft_complex[2*thread];
      fftw_complex* restrict product = sigma_fields_.fft_complex[2*thread+1];


      // --- 3a. READ THE POWER SPECTRUM AT THIS SCALE FACTOR ---

      const double a = limits.a_min+row*sigma_fields_.da;
      const double redshift = 1.0/a-1.0;

      // Locate the two input redshifts surrounding this scale factor.
      // The setter records the few uniform segments of the z grid.
      // Within one segment, (z-z_start)/dz gives the node directly.
      //
      // piecewise_index adds the segment's starting index and keeps
      // the result in [0,nz-2], so both lower and lower+1 exist.
      // Both fields share this grid and its metadata, as in p_lin_cb.
      const int lower = piecewise_index(redshift, cosmology.lnPL_z_nseg,
          cosmology.lnPL_z_seg_start, cosmology.lnPL_z_seg_len,
          cosmology.lnPL_z_seg_xmin, cosmology.lnPL_z_seg_inv_dx, nz);

      // Keep the edge bracket for z outside the supplied range. The
      // fraction can then lie outside [0,1]: this continues lnP linearly
      // in z, matching the power-spectrum readers' edge behavior.
      const double fraction_z = (redshift-cosmology.lnPL[nk][lower])
          /(cosmology.lnPL[nk][lower+1]-cosmology.lnPL[nk][lower]);

      double** power = cosmology.lnPL;
      if (field == HALO_FIELD_CB) {
        power = cosmology.lnPL_cb;
      }

      struct sigma2_tails tails;
      double bad_exponent = 0.0;
      const int tail_status = sigma2_prepare_tails(
          power, nk, lower, fraction_z, lnk0, dlnk,
          bias, 0, &tails, &bad_exponent);
      if (0 != tail_status) {
        const size_t slot = (size_t)field*(size_t)na+(size_t)row;
        tail_problem[slot] = tail_status;
        tail_slope[slot] = bad_exponent;
        continue;
      }
      const int correct_tail = tails.use[0] || tails.use[1];

      // Each extended k node is an integer step from the supplied grid.
      // Use its two neighboring k nodes, or the first/last pair outside
      // the input range. Continuing lnP linearly in lnk is a power-law
      // continuation of P, not a constant or a zero beyond the table.
      for (int node=0; node<ninput; node++) {
        const int source = node+first;
        const int bracket = (int) fmin(fmax(source, 0), nk-2);

        // Interpolate lnP in redshift at each end of the k interval.
        const double left = power[bracket][lower]
            +fraction_z*(power[bracket][lower+1]-power[bracket][lower]);
        const double right = power[bracket+1][lower]
            +fraction_z*(power[bracket+1][lower+1]-power[bracket+1][lower]);

        // Then interpolate (or continue) along lnk, and form
        // g = k^(-bias) Delta^2 = k^(3-bias) P / (2 pi^2).
        const double lnP = left+(source-bracket)*(right-left);
        const double lnk = lnkin+node*dlnk;
        if (0 != correct_tail) {
          input[node] = sigma2_tail_residual(lnP, lnk, source, nk,
              bias, &tails);
        }
        else {
          input[node] = exp(lnP+(3.0-bias)*lnk)/(2.0*M_PI*M_PI);
        }
      }

      // ninput covers the entire chosen physical k range. nfft may be
      // slightly larger because FFTW is faster at lengths whose prime
      // factors are small. The remaining entries are numerical padding:
      // set them to zero so they add no power to the integral. They lie
      // after the high-k power-law continuation, never inside it.
      for (int node=ninput; node<nfft; node++) {
        input[node] = 0.0;
      }


      // --- 3b. ONE FORWARD FFT, TWO INVERSE FFTS ---

      fftw_execute_dft_r2c(sigma_fields_.plan_forward, input, forward);

      // Reuse the one forward FFT for sigma^2 and its mass derivative.
      // Only the inverse FFT differs, just as non-Limber p2 reuses p1.
      for (int derivative_order=0; derivative_order<2; derivative_order++) {
        const fftw_complex* restrict kernel =
            sigma_fields_.kernel[2*field+derivative_order];

        for (int mode=0; mode<=nfft/2; mode++) {
          const double real_kernel = kernel[mode][0];
          const double imag_kernel = kernel[mode][1];

          // conj(forward) times the conjugated Mellin/phase kernel.
          const double real_product = forward[mode][0]*real_kernel
                                      +forward[mode][1]*imag_kernel;
          const double imag_product = forward[mode][0]*imag_kernel
                                      -forward[mode][1]*real_kernel;

          product[mode][0] = real_product;
          product[mode][1] = imag_product;
        }

        double* output = radial;
        if (1 == derivative_order) {
          output = derivative;
        }

        // The shared plan is executed on this thread's arrays. The
        // forward coefficients remain intact for the second inverse.
        fftw_execute_dft_c2r(sigma_fields_.plan_inverse, product, output);
      }


      // --- 3c. RESTORE NORMALIZATION AND FORM THE MASS SLOPE ---

      // FFTW leaves its inverse transform unnormalized. Divide by nfft
      // and multiply by R^(-bias) to recover sigma^2. Those two factors
      // cancel in the derivative/variance ratio; the factor 1/6 converts
      // d sigma^2/dlnR into dln sigma/dlnM (derivation above).
      for (int node=0; node<nradial; node++) {
        const double lnR = lnR0[field]+node*dlnk;
        if (0 != correct_tail) {
          sigma2_restore_tails(&radial[node], &derivative[node], lnR,
              bias, log(nfft), &tails);
        }
        if (!(radial[node] > 0.0)) {
          if (row < bad_row) {
            bad_row = row;
          }
          break;
        }

        derivative[node] /= 6.0*radial[node];

        // Divide out a^2 before the linear a interpolation: in matter
        // domination sigma^2 is nearly proportional to a^2. Removing
        // that curvature keeps the early-time interpolation accurate.
        radial[node] = log(radial[node]/nfft)-bias*lnR-2.0*log(a);
      }


      if (row >= bad_row) {
        continue;
      }

      // --- 3d. FROM FFT RADIUS NODES TO THE HALO MASS NODES ---

      for (int quantity=0; quantity<2; quantity++) {
        const double* values = radial;
        double* output = variance;
        if (1 == quantity) {
          values = derivative;
          output = slope;
        }

        sigma2_spline_coeffs(values, nradial, dlnk, coeff, scratch);

        // lnR-lnR0 = padding*dlnk + (lnM-lnMmin)/3. This directly
        // locates each requested mass in the uniform radial grid.
        for (int mass=0; mass<nmass; mass++) {
          const double position = padding+mass*sigma_fields_.dlnm/(3.0*dlnk);
          const int node = (int) floor(position);
          const double offset = (position-node)*dlnk;

          // S(t) = y + B t + C t^2 + E t^3 in this interval. The spline
          // solve supplied C; form B and E from the two end values.
          const double linear = (values[node+1]-values[node])/dlnk
              -dlnk*(coeff[node+1]+2.0*coeff[node])/3.0;
          const double cubic = (coeff[node+1]-coeff[node])/(3.0*dlnk);

          output[mass] = values[node]+offset*(linear
                          +offset*(coeff[node]+offset*cubic));
        }
      }
    }
  }

  for (size_t slot=0; slot<tail_rows; slot++) {
    if (1 == tail_problem[slot]) {
      log_fatal("sigma2: low-k power law has Delta^2 slope %g; "
                "the infinite variance requires a finite positive slope",
                tail_slope[slot]);
      exit(1);
    }
    if (2 == tail_problem[slot]) {
      log_fatal("sigma2: high-k power law has Delta^2 slope %g; "
                "top-hat variance requires a slope below four",
                tail_slope[slot]);
      exit(1);
    }
  }
  free(tail_problem);
  free(tail_slope);
  if (INT_MAX != bad_row) {
    log_fatal("sigma2_fields: invalid FFTLog variance at a=%g",
              limits.a_min+bad_row*sigma_fields_.da);
    exit(1);
  }

  // Publish the cache tags only after every parallel row is complete.
  sigma_fields_.cosmology_tag = cosmology.random;
  sigma_fields_.ntable_tag = Ntable.random;
}


// ---------------------------------------------------------------------------
// Read a variance or slope from the cached (lnM, a) table.
//
// First interpolate between neighboring masses in each of the two
// neighboring a rows, then interpolate between those two results in a.
// The variance table stores ln(sigma^2/a^2); sigma2_field restores a^2
// after this interpolation. The mass-slope table needs no rescaling.
//
// Parameters:
//   M          - positive halo mass in M_sun/h
//   a          - scale factor in [limits.a_min, 1]
//   field      - HALO_FIELD_MATTER or HALO_FIELD_CB
//   derivative - 0 reads ln(sigma^2/a^2); 1 reads dln sigma/dlnM
//
// Returns:
//   the requested dimensionless table value. Masses outside the halo
//   interval use the nearest mass endpoint. Invalid scale factors and
//   a missing cb spectrum are errors; neither has an implicit substitute.
// ---------------------------------------------------------------------------
static double sigma2_field_read(
    const double M,      // mass in M_sun/h
    const double a,      // scale factor
    const int field,     // HALO_FIELD_MATTER or HALO_FIELD_CB
    const int derivative // 0: ln(sigma^2/a^2), 1: dln sigma/dlnM
  )
{
  if (!isfinite(M) || M <= 0.0 || !isfinite(a) || a < limits.a_min || a > 1.0
      || (field != HALO_FIELD_MATTER && field != HALO_FIELD_CB)) {
    log_fatal("sigma2_field: M=%g a=%g field=%d; require positive M, "
              "a in [%g,1], field 0 or 1", M, a, field, limits.a_min);
    exit(1);
  }
  if (field == HALO_FIELD_CB && NULL == cosmology.lnPL_cb) {
    log_fatal("sigma2_field: cb variance needs P_cb; request delta_nonu "
              "and call set_linear_power_spectrum_cb");
    exit(1);
  }

  sigma2_fields_build();

  // --- 1. LOCATE THE MASS AND SCALE FACTOR IN THE TABLE ---

  // The table is uniform in lnM, not M: neighboring nodes have a fixed
  // mass ratio, rather than a fixed mass difference. Convert M to lnM
  // and keep out-of-range queries at the nearest tabulated endpoint.
  double lnM = log(M);
  if (lnM < sigma_fields_.lnm0) {
    lnM = sigma_fields_.lnm0;
  } else if (lnM > sigma_fields_.lnm1) {
    lnM = sigma_fields_.lnm1;
  }

  // Subtract the grid origin and divide by the spacing to measure the
  // location in units of table intervals. For example, position 12.25
  // lies one quarter of the way from node 12 to node 13. The same rule
  // applies to a, whose valid range was checked above.
  const double mass_position = (lnM-sigma_fields_.lnm0)/sigma_fields_.dlnm;
  const double a_position = (a-sigma_fields_.amin)/sigma_fields_.da;

  // Both positions are nonnegative, so conversion to int takes their
  // integer part: the node on the left of the interpolation interval.
  int mass_node = (int) mass_position;
  int a_node = (int) a_position;

  // A table with N nodes has intervals starting at 0,...,N-2. At the
  // final node, position N-1 must use interval [N-2,N-1]; there is no
  // node N to read. Moving the left index back makes the fraction below
  // equal to 1, which returns the final node's value exactly.
  if (mass_node >= sigma_fields_.nmass-1) {
    mass_node = sigma_fields_.nmass-2;
  }
  if (a_node >= sigma_fields_.na-1) {
    a_node = sigma_fields_.na-2;
  }

  // These are distances from the left nodes, measured as fractions of
  // one interval: 0 selects the left endpoint, 1 the right endpoint.
  const double mass_fraction = mass_position-mass_node;
  const double a_fraction = a_position-a_node;


  // --- 2. SELECT THE PHYSICAL QUANTITY AND DENSITY FIELD ---

  // The first two indices of table select quantity and field. Fixing
  // them leaves a two-dimensional view values[a_node][mass_node]:
  //   quantity 0: ln(sigma_field^2/a^2), for the variance reader;
  //   quantity 1: dln sigma_field/dlnM, for the mass-slope reader.
  // field 0 selects total matter; field 1 selects cold matter+baryons.
  // Only the view changes here; no table is copied or allocated.
  double** values = sigma_fields_.table[0][field];
  if (derivative) {
    values = sigma_fields_.table[1][field];
  }


  // --- 3. INTERPOLATE BETWEEN THE FOUR SURROUNDING VALUES ---

  // For one interval, linear interpolation is y = y_left + f*(y_right
  // - y_left). Apply it in mass at each of the two bounding a values:
  // lower is the mass-interpolated value at a_node; upper is the same
  // at a_node+1. Finally interpolate these two numbers to the requested
  // a. These two linear steps are called bilinear interpolation.
  const double lower = values[a_node][mass_node]+mass_fraction
      *(values[a_node][mass_node+1]-values[a_node][mass_node]);
  const double upper = values[a_node+1][mass_node]+mass_fraction
      *(values[a_node+1][mass_node+1]-values[a_node+1][mass_node]);

  return lower+a_fraction*(upper-lower);
}


// ---------------------------------------------------------------------------
// Variance of the smoothed linear matter or cb density at (M,a).
// Parameters: M in M_sun/h, a the scale factor, field as in the reader.
// Returns: sigma_field^2(M,a), dimensionless.
// ---------------------------------------------------------------------------
double sigma2_field(
    const double M, // halo mass in M_sun/h
    const double a, // scale factor
    const int field // HALO_FIELD_MATTER or HALO_FIELD_CB
  )
{
  return exp(sigma2_field_read(M, a, field, 0))*a*a;
}


// ---------------------------------------------------------------------------
// Logarithmic mass slope of the linear rms density fluctuation.
// Parameters: M in M_sun/h, a the scale factor, field as in the reader.
// Returns: dln sigma_field(M,a)/dlnM, dimensionless (usually negative).
// ---------------------------------------------------------------------------
double dlnsigma_dlnm_field(
    const double M, // halo mass in M_sun/h
    const double a, // scale factor
    const int field // HALO_FIELD_MATTER or HALO_FIELD_CB
  )
{
  return sigma2_field_read(M, a, field, 1);
}


// ---------------------------------------------------------------------------
// Variance of the smoothed linear cold dark matter + baryon density at
// (M,a): sigma2_field with HALO_FIELD_CB.
//
// Halo consumers use the cold variance at the requested scale factor.
// The separate sigma2_field reader also exposes total-matter variance.
//
// Parameters: M in M_sun/h, a the scale factor.
// Returns: sigma_cb^2(M,a), dimensionless. Aborts when no P_cb table is
// installed (sigma2_field_read).
// ---------------------------------------------------------------------------
double sigma2(
    const double M, // halo mass in M_sun/h
    const double a  // scale factor
  )
{
  return sigma2_field(M, a, HALO_FIELD_CB);
}


// ---------------------------------------------------------------------------
// Variance of the smoothed linear total-matter density at (M,a), from
// the saved top-hat table of sigma2_fields_build (its field 0 slice,
// built from cosmology.lnPL).
//
// Why a dedicated total-matter reader: the BiHalofit bispectrum fit
// (Takahashi et al., arXiv:1911.07886) and the halofit convention it
// inherits (Smith et al., astro-ph/0207664) calibrate their background
// quantities - sigma8(z), the nonlinear radius and the effective
// spectral slope - on the variance of the total matter field, the
// field whose spectra the simulations measured.
//
// Production halo statistics instead use the cold dark matter + baryon
// variance (sigma2 above selects HALO_FIELD_CB): halos form from the
// clustering cold matter while massive neutrinos free-stream.
//
// A consumer of the BiHalofit convention reads this function; a
// halo-model consumer keeps sigma2.
//
// Parameters: M in M_sun/h, a the scale factor.
// Returns: sigma_m^2(M,a), dimensionless.
// ---------------------------------------------------------------------------
double sigma2_matter(
    const double M, // halo mass in M_sun/h
    const double a  // scale factor
  )
{
  return sigma2_field(M, a, HALO_FIELD_MATTER);
}


// ============================================================================
// [SECTION] GAUSSIAN-WINDOW VARIANCE AND THE BIHALOFIT BACKGROUND
// ============================================================================
//
// PHYSICAL DERIVATION & LOGIC FLOW
//
// 1. Why a second, Gaussian-smoothed variance exists.
//
//    The halofit family of nonlinear fits defines its background not
//    through halo masses but through a smoothing radius of the linear
//    total-matter density field. Smoothing with a Gaussian ball of
//    radius R instead of a uniform sphere gives the variance
//
//      sigma_G^2(R,a) = integral dlnk Delta^2(k,a) exp(-(k R)^2),
//      Delta^2(k,a)   = k^3 P(k,a) / (2 pi^2),
//
//    where the real-space window W_G(x) = exp(-x^2/2), x = k R, enters
//    squared, giving exp(-x^2). Smith et al. (astro-ph/0207664)
//    introduced this convention for halofit, and the BiHalofit
//    bispectrum fit of Takahashi et al. (arXiv:1911.07886) keeps it.
//    Both fits read three numbers from sigma_G^2 at each redshift:
//
//      R_NL(a):  the radius where sigma_G(R_NL, a) = 1, i.e. where the
//                Gaussian-smoothed linear field reaches unit variance.
//                Its inverse is the nonlinear wavenumber k_NL = 1/R_NL.
//
//      n_eff(a): the effective spectral slope at that radius,
//                n_eff = -3 - dln sigma_G^2/dlnR at R = R_NL. For a
//                pure power law P ~ k^n this equals n exactly, so it
//                summarizes the local shape of the spectrum at the
//                nonlinear scale.
//
//      sigma8(a): the ordinary top-hat variance at R = 8 Mpc/h, read
//                from the total-matter top-hat table (sigma2_matter).
//
//    The Gaussian window is used for R_NL and n_eff because it is
//    smooth in both real and Fourier space: sigma_G(R) decreases
//    strictly and smoothly in R, so its unit crossing and logarithmic
//    slope are well defined without the oscillatory tail of the
//    top-hat window.
//
// 2. The same FFTLog method, with the Gaussian window's Mellin factor.
//
//    The derivation before sigma2_fields_build applies unchanged: put
//    u = ln k, divide Delta^2 by k^bias, Fourier-expand on the uniform
//    u grid, and integrate each mode k^s, s = bias + i eta,
//    analytically against the squared window. Only the window integral
//    differs. Substituting t = x^2 (so dx = dt / (2 sqrt(t))) gives
//
//      Mellin_G(s) = integral_0^infinity dx x^(s-1) exp(-x^2)
//                  = (1/2) integral_0^infinity dt t^(s/2-1) exp(-t)
//                  = Gamma(s/2) / 2,
//
//    the Gamma-function integral itself, valid for Re(s) > 0 (the
//    bias below satisfies this). |Gamma(s/2)| decays exponentially in
//    |eta|, so high-frequency modes are strongly damped: the Gaussian
//    kernel is better conditioned than the top-hat one.
//
// 3. The slope from the same forward transform.
//
//    Each mode depends on R only through R^(-s), and d[R^(-s)]/dlnR =
//    -s R^(-s). A second inverse FFT with kernel -s Mellin_G(s) gives
//    d sigma_G^2/dlnR directly; dividing by sigma_G^2 forms the
//    logarithmic slope with no finite difference in R.
//
// 4. Inverting sigma_G(lnR) for the nonlinear radius.
//
//    sigma_G^2 strictly decreases with R (its lnR derivative is
//    -2 integral dlnk Delta^2 x^2 e^(-x^2) < 0), so y = ln sigma_G^2
//    is monotone in lnR and has a single-valued inverse.
//
//    At each a the build tabulates lnR on a uniform grid in y, filled by
//    one monotone merge pass over the dense row (a table construction,
//    not a per-read search). The reader then finds y = 0, i.e.
//    sigma_G = 1, by pure index arithmetic, like every other reader in
//    this file.
//
// 5. Storage, units and grids.
//
//    k in h/Mpc, R in Mpc/h; the variance and slope are dimensionless.
//    The dense tables live on uniform (lnR, a) grids sized by
//    Ntable.sigma_gauss_nr and sigma_gauss_na; each row's inverse
//    table has Ntable.sigma_gauss_ninv nodes.
//
//    The variance is stored as ln(sigma_G^2/a^2), like the top-hat
//    table: in matter domination sigma_G^2 is nearly proportional to
//    a^2, and removing that curvature keeps the linear interpolation in
//    a accurate at early times.
//
//    Everything is built from the total-matter linear power
//    (cosmology.lnPL), the BiHalofit convention explained at
//    sigma2_matter; there is no cb variant of these tables.
// ---------------------------------------------------------------------------
static struct sigma_gauss_cache {
  uint64_t cosmology_tag; // cosmology generation represented by the tables
  uint64_t ntable_tag;    // numerical-settings generation used for the grids

  int nfft;               // transform length, including appended zeros
  int ninput;             // k nodes containing the continued power spectrum
  int nradial;            // FFT radius nodes for the spline, with end margins
  int nthreads;           // number of threads with allocated work buffers
  int nr;                 // radius nodes in each output row
  int na;                 // scale-factor rows in each output table
  int ninv;               // nodes of each row's inverse table
  int nk;                 // k nodes in the supplied power-spectrum table

  double lnk0;            // natural logarithm of the first supplied k (h/Mpc)
  double dlnk;            // spacing in lnk, also the FFT spacing in lnR
  double lnr0;            // natural logarithm of the smallest radius (Mpc/h)
  double dlnr;            // spacing between output radius nodes in lnR
  double amin;            // smallest tabulated scale factor
  double da;              // spacing between scale-factor rows

  // [quantity][a][radius]: quantity 0 = ln(sigma_G^2/a^2),
  // quantity 1 = dln sigma_G^2/dlnR.
  double*** table;        // cached Gaussian variance and radial slope

  // [a][node]: lnR at that row's uniform ln sigma_G^2 nodes.
  double** inverse;       // cached inverse of the monotone sigma_G(lnR)

  // [a][0] = the row's smallest ln sigma_G^2 (at the largest radius);
  // [a][1] = the row's uniform spacing in ln sigma_G^2.
  double** inverse_y;     // origin and spacing of each row's inverse grid

  // [thread][role][FFT node]: role 0 = input g, role 1 = variance,
  // role 2 = its lnR derivative (before normalization and splining).
  double*** fft_real;     // each thread's real input and two FFT outputs

  // [thread][role][radial node]: role 0 = cubic coefficients,
  // role 1 = temporary values for the tridiagonal spline solve.
  double*** spline_work;  // each thread's spline workspace

  // [2*thread+role][frequency]: role 0 = forward FFT of g,
  // role 1 = forward coefficients multiplied by the integration kernel.
  fftw_complex** fft_complex; // each thread's forward FFT and kernel product

  // [derivative][frequency]: 0 = Mellin_G(s), 1 = -s Mellin_G(s),
  // both conjugated and shifted to the FFT radius origin.
  fftw_complex** kernel;  // the two analytic integration kernels
  fftw_plan plan_forward; // cached instructions for the real-to-complex FFT
  fftw_plan plan_inverse; // cached instructions for the complex-to-real FFT
} sigma_gauss_ = {0};

// ---------------------------------------------------------------------------
// Clear both variance workspaces (sigma_fields_ and sigma_gauss_) at
// initial_setup (generic_interface.cpp) and threepcf_core_initial_setup
// (3pcf/threepcf.c).
//
// A reset represents a fresh calculation even when the next grids and
// power samples match the previous ones. The function destroys the FFTW
// plans, then releases the aligned arrays and zeroes both structs, so the
// next read rebuilds everything.
//
// The variance snapshots of the three-point covariance
// (3pcf/covariance_3pcf.c) are copies that own their values; they remain
// valid.
//
// Thread safety: FFTW plan destruction is not thread-safe, so a call
// inside an OpenMP region is log_fatal + exit(1).
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void reset_variance_tables(void)
{
  if (0 != omp_in_parallel()) {
    log_fatal(
      "reset_variance_tables must run outside OpenMP regions");
    exit(1);
  }
  if (NULL != sigma_fields_.plan_forward) {
    fftw_destroy_plan(sigma_fields_.plan_forward);
  }
  if (NULL != sigma_fields_.plan_inverse) {
    fftw_destroy_plan(sigma_fields_.plan_inverse);
  }
  free(sigma_fields_.table);
  free(sigma_fields_.fft_real);
  free(sigma_fields_.spline_work);
  free(sigma_fields_.fft_complex);
  free(sigma_fields_.kernel);
  free(sigma_fields_.mellin);
  sigma_fields_ = (struct sigma_fields_cache){0};

  // the Gaussian-window workspace, in the same order
  if (NULL != sigma_gauss_.plan_forward) {
    fftw_destroy_plan(sigma_gauss_.plan_forward);
  }
  if (NULL != sigma_gauss_.plan_inverse) {
    fftw_destroy_plan(sigma_gauss_.plan_inverse);
  }
  free(sigma_gauss_.table);
  free(sigma_gauss_.inverse);
  free(sigma_gauss_.inverse_y);
  free(sigma_gauss_.fft_real);
  free(sigma_gauss_.spline_work);
  free(sigma_gauss_.fft_complex);
  free(sigma_gauss_.kernel);
  sigma_gauss_ = (struct sigma_gauss_cache){0};
}


// ---------------------------------------------------------------------------
// Build the Gaussian-window variance, slope and inverse tables.
//
// The function mirrors sigma2_fields_build stage by stage - the same
// input continuation, FFT lengths, taper, plan reuse and threading -
// with three differences, each explained at its stage below:
//
//   - the analytic kernel is Gamma(s/2)/2, the Gaussian window's
//     Mellin transform (derivation above), not the top-hat ratio;
//   - the output axis is the radius itself on a uniform lnR grid,
//     so no mass-to-radius map enters and the kernels, including
//     their origin shift, depend only on the grids. They are built
//     in the geometry tier and reused across cosmologies;
//   - after each row's resample, a monotone merge pass fills that
//     row's uniform inverse table of lnR(ln sigma_G^2).
//
// Only the total-matter spectrum is transformed: one field, na rows.
//
// Cache invalidation:
//   geometry/workspace: Ntable.random, the three sigma_gauss_* node
//                       counts, k grid, a range, threads (each size
//                       the allocations use is compared directly)
//   table values:      cosmology.random, or any geometry rebuild
//   kernels:           only a geometry rebuild (cosmology-free here)
// initial_setup also calls reset_variance_tables, which releases both
// variance caches. Within one setup these tags and sizes control reuse.
//
// Call once outside any consumer's OpenMP loop to build the lazy
// cache (the serial warm-up discipline of the top-hat build; the
// thread test in the fast path assumes a single-valued
// OMP_NUM_THREADS, as explained there).
// ---------------------------------------------------------------------------
static void sigma2_gauss_build(void)
{
  // Parallel consumers read the table warmed by the serial caller.
  // A nested OpenMP team can have a different prospective team size.
  if (NULL != sigma_gauss_.table
      && !fdiff2(sigma_gauss_.cosmology_tag, cosmology.random)
      && !fdiff2(sigma_gauss_.ntable_tag, Ntable.random)
      && sigma_gauss_.amin == limits.a_min
      && sigma_gauss_.na == Ntable.sigma_gauss_na
      && sigma_gauss_.nr == Ntable.sigma_gauss_nr
      && sigma_gauss_.ninv == Ntable.sigma_gauss_ninv
      && (omp_in_parallel() ||
          sigma_gauss_.nthreads == omp_get_max_threads())) {
    return;
  }
  if (omp_in_parallel()) {
    log_fatal("Warm the variance tables before entering a parallel region");
    exit(1);
  }



  // --- 1a. CHOOSE THE INPUT k GRID AND THE OUTPUT (lnR, a) GRIDS ---

  // The FFTLog weighting and the continued k range are the measured
  // top-hat configuration (sigma2_fields_build): bias 0.8 balances
  // roundoff against periodic images, and the same continuation keeps
  // the two variance pipelines directly comparable. Re(s) = bias > 0
  // lies inside the Gaussian kernel's validity domain.
  const double bias = 0.8;        // power divided out before the FFT
  const double kmin = 1.e-7;      // h/Mpc: low-k continuation
  const double kmax = 1.e25;      // h/Mpc: log-log continuation
  const int padding = 16;         // radial spline boundary margin

  // The radius window must contain every radius a consumer reads:
  // the nonlinear radius R_NL stays below ~10 Mpc/h at z = 0 and
  // shrinks with redshift, so [1e-3, 1e2] Mpc/h brackets it with wide
  // margins on both sides.
  //
  // The inverse tables below then keep the unit crossing sigma_G = 1
  // well inside each row for ordinary amplitudes. Queries outside are
  // clamped to the edge, like the top-hat reader's mass clamp.
  const double rmin = 1.e-3;      // Mpc/h: smallest tabulated radius
  const double rmax = 1.e+2;      // Mpc/h: largest tabulated radius

  const int nk = cosmology.lnPL_nk;
  const int nz = cosmology.lnPL_nz;
  const int threads = omp_get_max_threads();

  if (NULL == cosmology.lnPL || nk < 2 || nz < 2) {
    log_fatal("sigma2_gauss needs a linear power table with at least two "
              "k and z nodes; call set_linear_power_spectrum first");
    exit(1);
  }

  // The likelihood supplies uniform log10 k nodes. Convert the origin
  // and spacing to natural logarithms, the coordinate used by FFTLog.
  const double lnk0 = log(10.0)*cosmology.lnPL[0][nz];
  const double dlnk = log(10.0)*(cosmology.lnPL[nk-1][nz]
                                - cosmology.lnPL[0][nz])/(nk-1);

  if (!(dlnk > 0.0)) {
    log_fatal("sigma2_gauss: the input k grid must be increasing");
    exit(1);
  }

  // Continue on the same grid until both integration bounds are
  // covered; first may be negative when the continuation reaches
  // lower k (the arithmetic of sigma2_fields_build).
  const double begin = floor((log(kmin)-lnk0)/dlnk);
  const double end = ceil((log(kmax)-lnk0)/dlnk);
  if (!(begin >= INT_MIN && end <= INT_MAX && end > begin &&
        end-begin < INT_MAX-1)) {
    log_fatal("The extended variance grid exceeds the FFT index range");
    exit(1);
  }
  const int first = (int) begin;
  const int last = (int) end;
  const int ninput = last-first+1;
  const int nfft = sigma2_fft_size(ninput);

  const int nr = Ntable.sigma_gauss_nr;
  const int na = Ntable.sigma_gauss_na;
  const int ninv = Ntable.sigma_gauss_ninv;
  const double lnr0 = log(rmin);
  const double dlnr = (log(rmax)-lnr0)/(nr-1);

  // The FFT writes the variance at radii spaced by dlnk; the output
  // grid is resampled from those nodes, so the FFT window must cover
  // the output window plus the spline's boundary margin on each side.
  const double radial_count =
    ceil((log(rmax)-lnr0)/dlnk)+2.0*padding+1.0;
  if (!isfinite(radial_count) || radial_count < 2.0 ||
      radial_count > nfft || nr < 2 || na < 2 || ninv < 2) {
    log_fatal("sigma2_gauss: incompatible FFT/radius/a grid; use finer "
              "logarithmic k sampling and at least two nodes per axis");
    exit(1);
  }
  const int nradial = (int) radial_count;



  // --- 1b. REUSE THE WORKSPACE, OR REBUILD IT IF ITS SHAPE CHANGED ---

  if (NULL == sigma_gauss_.table
      || fdiff2(sigma_gauss_.ntable_tag, Ntable.random)
      || sigma_gauss_.nk != nk
      || sigma_gauss_.lnk0 != lnk0
      || sigma_gauss_.dlnk != dlnk
      || sigma_gauss_.nthreads != threads
      || sigma_gauss_.nr != nr
      || sigma_gauss_.na != na
      || sigma_gauss_.ninv != ninv
      || sigma_gauss_.amin != limits.a_min) {
    // Each multidimensional allocator returns one owned block. Free it
    // once, including its row pointers; never free the individual rows.
    if (NULL != sigma_gauss_.table) {
      fftw_destroy_plan(sigma_gauss_.plan_forward);
      fftw_destroy_plan(sigma_gauss_.plan_inverse);
      free(sigma_gauss_.table);
      free(sigma_gauss_.inverse);
      free(sigma_gauss_.inverse_y);
      free(sigma_gauss_.fft_real);
      free(sigma_gauss_.spline_work);
      free(sigma_gauss_.fft_complex);
      free(sigma_gauss_.kernel);
    }

    sigma_gauss_.table = (double***) malloc3d(2, na, nr);
    sigma_gauss_.inverse = (double**) malloc2d(na, ninv);
    sigma_gauss_.inverse_y = (double**) malloc2d(na, 2);
    sigma_gauss_.fft_real = (double***) malloc3d(threads, 3, nfft);
    sigma_gauss_.spline_work = (double***) malloc3d(threads, 2, nradial);
    sigma_gauss_.fft_complex =
        (fftw_complex**) malloc2d_fftwc(2*threads, nfft/2+1);
    sigma_gauss_.kernel = (fftw_complex**) malloc2d_fftwc(2, nfft/2+1);

    // The plans describe transforms of length nfft, not a cosmology.
    // Plan against thread zero's aligned arrays; during execution each
    // thread supplies its own equally aligned rows to the same plan.
    sigma_gauss_.plan_forward = fftw_plan_dft_r2c_1d(nfft,
        sigma_gauss_.fft_real[0][0], sigma_gauss_.fft_complex[0],
        FFTW_ESTIMATE);
    sigma_gauss_.plan_inverse = fftw_plan_dft_c2r_1d(nfft,
        sigma_gauss_.fft_complex[1], sigma_gauss_.fft_real[0][1],
        FFTW_ESTIMATE);

    sigma_gauss_.nfft = nfft;
    sigma_gauss_.ninput = ninput;
    sigma_gauss_.nradial = nradial;
    sigma_gauss_.nthreads = threads;
    sigma_gauss_.nr = nr;
    sigma_gauss_.na = na;
    sigma_gauss_.ninv = ninv;
    sigma_gauss_.nk = nk;
    sigma_gauss_.lnk0 = lnk0;
    sigma_gauss_.dlnk = dlnk;
    sigma_gauss_.lnr0 = lnr0;
    sigma_gauss_.dlnr = dlnr;
    sigma_gauss_.amin = limits.a_min;
    sigma_gauss_.da = (1.0-limits.a_min)/(na-1);



    // --- 1c. INTEGRATE EACH FOURIER MODE ANALYTICALLY ---

    // Unlike the top-hat path, the radius origin of the output grid
    // is a fixed constant (lnr0 - padding*dlnk): no mean density maps
    // mass to radius here. The shifted kernels therefore depend only
    // on the grids and are built once per workspace, in this tier,
    // and reused across cosmologies.
    const double lnkin = lnk0+first*dlnk;
    const double lnr0_fft = lnr0-padding*dlnk;

    for (int mode=0; mode<=nfft/2; mode++) {
      const double eta = 2.0*M_PI*mode/(nfft*dlnk);

      // ln Gamma(s/2) at s = bias + i eta: GSL returns ln|Gamma| and
      // arg(Gamma), so the division by two in Mellin_G(s) =
      // Gamma(s/2)/2 becomes a subtraction of ln 2.
      gsl_sf_result amplitude; // logarithm of |Gamma(s/2)|
      gsl_sf_result phase;     // complex argument of Gamma(s/2)
      gsl_sf_lngamma_complex_e(bias/2.0, eta/2.0, &amplitude, &phase);

      const double lnamp = amplitude.val-log(2.0);

      // The same high-frequency taper as the top-hat build: a finite
      // FFT treats its input as periodic, and the window
      // t - sin(2 pi t)/(2 pi) smoothly reduces the top quarter of
      // frequencies to suppress oscillations from the periodic seam.
      const double fraction = 2.0*mode/nfft;
      double window = 1.0;
      if (fraction > 0.75) {
        const double taper = (1.0-fraction)/0.25;
        window = taper-sin(2.0*M_PI*taper)/(2.0*M_PI);
      }

      // Fourier coefficients refer to samples starting at lnkin, and
      // the output starts at lnr0_fft; exp[-i eta (lnkin+lnr0_fft)]
      // accounts for both origins.
      //
      // FFTW's inverse uses exp(+i eta lnR) while the integrated mode
      // varies as exp(-i eta lnR): conjugate the kernel here and the
      // forward coefficient below, as in the top-hat build.
      const double angle = phase.val-eta*(lnkin+lnr0_fft);
      const double real_kernel = exp(lnamp)*window*cos(angle);
      const double imag_kernel = -exp(lnamp)*window*sin(angle);
      sigma_gauss_.kernel[0][mode][0] = real_kernel;
      sigma_gauss_.kernel[0][mode][1] = imag_kernel;

      // Differentiating R^(-bias-i*eta) gives -(bias+i*eta);
      // conjugation reverses the sign of i in the inverse-FFT kernel.
      sigma_gauss_.kernel[1][mode][0] = -bias*real_kernel
                                        -eta*imag_kernel;
      sigma_gauss_.kernel[1][mode][1] = -bias*imag_kernel
                                        +eta*real_kernel;
    }
  }



  // --- 2. TRANSFORM AND INVERT EACH SCALE-FACTOR ROW INDEPENDENTLY ---

  const double lnkin = lnk0+first*dlnk;
  const double lnr0_fft = lnr0-padding*dlnk;

  // Each worker completes an entire a row: one forward FFT, two
  // inverse FFTs, the resample onto the output lnR grid, and the
  // row's inverse table. Workers share no writable data, so the
  // result cannot depend on the schedule or the thread count.
  if ((size_t)na > SIZE_MAX/sizeof(double) ||
      (size_t)na > SIZE_MAX/sizeof(int)) {
    log_fatal("sigma2_gauss: tail status size overflow");
    exit(1);
  }
  int* gauss_tail_problem = calloc((size_t)na, sizeof(int));
  double* gauss_tail_slope = malloc((size_t)na*sizeof(double));
  if (NULL == gauss_tail_problem || NULL == gauss_tail_slope) {
    log_fatal("sigma2_gauss: cannot allocate tail status");
    exit(1);
  }
  int bad_row = INT_MAX;
  #pragma omp parallel for schedule(static) reduction(min:bad_row)
  for (int row=0; row<na; row++) {
    const int thread = omp_get_thread_num();

    // Local restrict pointers, as in the top-hat build: each row
    // below is a separate region of memory, and the promise lets the
    // compiler keep values in registers across the loops.
    double* restrict input = sigma_gauss_.fft_real[thread][0];
    double* restrict radial = sigma_gauss_.fft_real[thread][1];
    double* restrict derivative = sigma_gauss_.fft_real[thread][2];

    double* restrict coeff = sigma_gauss_.spline_work[thread][0];
    double* restrict scratch = sigma_gauss_.spline_work[thread][1];

    double* restrict variance = sigma_gauss_.table[0][row];
    double* restrict slope = sigma_gauss_.table[1][row];
    double* restrict inverse = sigma_gauss_.inverse[row];

    fftw_complex* restrict forward = sigma_gauss_.fft_complex[2*thread];
    fftw_complex* restrict product =
        sigma_gauss_.fft_complex[2*thread+1];


    // --- 2a. READ THE TOTAL-MATTER SPECTRUM AT THIS SCALE FACTOR ---

    const double a = limits.a_min+row*sigma_gauss_.da;
    const double redshift = 1.0/a-1.0;

    // The z bracket and the k continuation repeat the top-hat build's
    // stage 3a (its comments explain the edge-bracket rule and the
    // power-law continuation); only the cb branch is absent, because
    // the BiHalofit convention reads total matter alone.
    const int lower = piecewise_index(redshift, cosmology.lnPL_z_nseg,
        cosmology.lnPL_z_seg_start, cosmology.lnPL_z_seg_len,
        cosmology.lnPL_z_seg_xmin, cosmology.lnPL_z_seg_inv_dx, nz);

    const double fraction_z = (redshift-cosmology.lnPL[nk][lower])
        /(cosmology.lnPL[nk][lower+1]-cosmology.lnPL[nk][lower]);

    struct sigma2_tails tails;
    double bad_exponent = 0.0;
    const int tail_status = sigma2_prepare_tails(
        cosmology.lnPL, nk, lower, fraction_z, lnk0,
        dlnk, bias, 1, &tails, &bad_exponent);
    if (0 != tail_status) {
      gauss_tail_problem[row] = tail_status;
      gauss_tail_slope[row] = bad_exponent;
      continue;
    }
    const int correct_tail = tails.use[0] || tails.use[1];

    for (int node=0; node<ninput; node++) {
      const int source = node+first;
      const int bracket = (int) fmin(fmax(source, 0), nk-2);

      const double left = cosmology.lnPL[bracket][lower]
          +fraction_z*(cosmology.lnPL[bracket][lower+1]
                       -cosmology.lnPL[bracket][lower]);
      const double right = cosmology.lnPL[bracket+1][lower]
          +fraction_z*(cosmology.lnPL[bracket+1][lower+1]
                       -cosmology.lnPL[bracket+1][lower]);

      // g = k^(-bias) Delta^2 = k^(3-bias) P / (2 pi^2)
      const double lnP = left+(source-bracket)*(right-left);
      const double lnk = lnkin+node*dlnk;
      if (0 != correct_tail) {
        input[node] = sigma2_tail_residual(lnP, lnk, source, nk,
            bias, &tails);
      }
      else {
        input[node] = exp(lnP+(3.0-bias)*lnk)/(2.0*M_PI*M_PI);
      }
    }

    // Zero the padding appended to reach the FFT-friendly length; it
    // lies after the high-k continuation and adds no power.
    for (int node=ninput; node<nfft; node++) {
      input[node] = 0.0;
    }


    // --- 2b. ONE FORWARD FFT, TWO INVERSE FFTS ---

    fftw_execute_dft_r2c(sigma_gauss_.plan_forward, input, forward);

    for (int derivative_order=0; derivative_order<2; derivative_order++) {
      const fftw_complex* restrict kernel =
          sigma_gauss_.kernel[derivative_order];

      for (int mode=0; mode<=nfft/2; mode++) {
        const double real_kernel = kernel[mode][0];
        const double imag_kernel = kernel[mode][1];

        // conj(forward) times the conjugated Mellin/phase kernel.
        const double real_product = forward[mode][0]*real_kernel
                                    +forward[mode][1]*imag_kernel;
        const double imag_product = forward[mode][0]*imag_kernel
                                    -forward[mode][1]*real_kernel;

        product[mode][0] = real_product;
        product[mode][1] = imag_product;
      }

      double* output = radial;
      if (1 == derivative_order) {
        output = derivative;
      }

      fftw_execute_dft_c2r(sigma_gauss_.plan_inverse, product, output);
    }


    // --- 2c. RESTORE NORMALIZATION AND FORM THE RADIAL SLOPE ---

    // The nfft and R^(-bias) factors cancel in the derivative/variance
    // ratio, which is already the logarithmic slope dln sigma_G^2/dlnR
    // (no 1/6: the output axis is lnR itself, not lnM). Divide out a^2
    // before storing the logarithm, as the top-hat build does, to keep
    // the early-time a interpolation accurate.
    for (int node=0; node<nradial; node++) {
      const double lnR = lnr0_fft+node*dlnk;
      if (0 != correct_tail) {
        sigma2_restore_tails(&radial[node], &derivative[node], lnR,
            bias, log(nfft), &tails);
      }
      if (!(radial[node] > 0.0)) {
        if (row < bad_row) {
          bad_row = row;
        }
        break;
      }

      derivative[node] /= radial[node];
      radial[node] = log(radial[node]/nfft)-bias*lnR-2.0*log(a);
    }


    if (row >= bad_row) {
      continue;
    }

    // --- 2d. FROM FFT RADIUS NODES TO THE OUTPUT RADIUS NODES ---

    for (int quantity=0; quantity<2; quantity++) {
      const double* values = radial;
      double* output = variance;
      if (1 == quantity) {
        values = derivative;
        output = slope;
      }

      sigma2_spline_coeffs(values, nradial, dlnk, coeff, scratch);

      // lnR - lnr0_fft = padding*dlnk + node*dlnr locates each output
      // radius in the uniform FFT grid; the Horner form repeats the
      // top-hat build's stage 3d.
      for (int node=0; node<nr; node++) {
        const double position = padding+node*sigma_gauss_.dlnr/dlnk;
        const int cell = (int) floor(position);
        const double offset = (position-cell)*dlnk;

        const double linear = (values[cell+1]-values[cell])/dlnk
            -dlnk*(coeff[cell+1]+2.0*coeff[cell])/3.0;
        const double cubic = (coeff[cell+1]-coeff[cell])/(3.0*dlnk);

        output[node] = values[cell]+offset*(linear
                        +offset*(coeff[cell]+offset*cubic));
      }
    }


    // --- 2e. THE ROW'S UNIFORM INVERSE TABLE OF lnR(ln sigma_G^2) ---

    // y = ln sigma_G^2 at the output nodes, with the a^2 restored:
    // the inverse answers "at which radius does sigma_G reach a given
    // value", a question about the physical variance. y decreases
    // strictly along the row (derivation note 4); the guard enforces
    // what the inversion assumes.
    const double two_lna = 2.0*log(a);
    for (int node=0; node<nr-1; node++) {
      if (!(variance[node]+two_lna > variance[node+1]+two_lna)) {
        if (row < bad_row) {
          bad_row = row;
        }
        break;
      }
    }

    if (row >= bad_row) {
      continue;
    }
    const double ymin = variance[nr-1]+two_lna; // at the largest radius
    const double ymax = variance[0]+two_lna;    // at the smallest radius
    const double dy = (ymax-ymin)/(ninv-1);
    sigma_gauss_.inverse_y[row][0] = ymin;
    sigma_gauss_.inverse_y[row][1] = dy;

    // One monotone merge pass: as the target y rises from ymin to
    // ymax, the radius falls, so the cell index only ever moves left.
    // Within a cell, invert the linear interpolant of y(lnR). The
    // whole pass costs O(nr + ninv); no per-node search occurs here
    // or in any reader.
    int cell = nr-2;
    for (int node=0; node<ninv; node++) {
      const double target = ymin+node*dy;
      while (cell > 0 && target > variance[cell]+two_lna) {
        cell--;
      }
      const double y_left = variance[cell]+two_lna;
      const double y_right = variance[cell+1]+two_lna;
      const double fraction = (y_left-target)/(y_left-y_right);
      inverse[node] = sigma_gauss_.lnr0
                      +(cell+fraction)*sigma_gauss_.dlnr;
    }
  }

  for (int row=0; row<na; row++) {
    if (0 != gauss_tail_problem[row]) {
      log_fatal("sigma2: low-k power law has Delta^2 slope %g; "
                "the infinite variance requires a finite positive slope",
                gauss_tail_slope[row]);
      exit(1);
    }
  }
  free(gauss_tail_problem);
  free(gauss_tail_slope);
  if (INT_MAX != bad_row) {
    log_fatal("sigma2_gauss: invalid FFTLog variance at a=%g",
              limits.a_min+bad_row*sigma_gauss_.da);
    exit(1);
  }

  // Publish the cache tags only after every parallel row is complete.
  sigma_gauss_.cosmology_tag = cosmology.random;
  sigma_gauss_.ntable_tag = Ntable.random;
}


// ---------------------------------------------------------------------------
// Read a Gaussian variance or slope from the cached (lnR, a) tables.
//
// Bilinear interpolation, exactly as sigma2_field_read: first in lnR
// within the two neighboring a rows, then in a between those results.
// The variance table stores ln(sigma_G^2/a^2); sigma2_gauss restores
// a^2 after this interpolation. The slope table needs no rescaling.
//
// Parameters:
//   R          - positive smoothing radius in Mpc/h
//   a          - scale factor in [limits.a_min, 1]
//   derivative - 0 reads ln(sigma_G^2/a^2); 1 reads dln sigma_G^2/dlnR
//
// Returns:
//   the requested dimensionless table value. Radii outside the
//   tabulated window use the nearest radius endpoint; invalid scale
//   factors are errors.
// ---------------------------------------------------------------------------
static double sigma2_gauss_read(
    const double R,      // smoothing radius in Mpc/h
    const double a,      // scale factor
    const int derivative // 0: ln(sigma_G^2/a^2), 1: dln sigma_G^2/dlnR
  )
{
  if (!isfinite(R) || R <= 0.0 || !isfinite(a) || a < limits.a_min
      || a > 1.0) {
    log_fatal("sigma2_gauss: R=%g a=%g; require positive R and "
              "a in [%g,1]", R, a, limits.a_min);
    exit(1);
  }

  sigma2_gauss_build();

  // Clamp out-of-window radii to the nearest tabulated endpoint, the
  // top-hat reader's convention for masses.
  double lnR = log(R);
  const double lnr1 = sigma_gauss_.lnr0
                      +(sigma_gauss_.nr-1)*sigma_gauss_.dlnr;
  if (lnR < sigma_gauss_.lnr0) {
    lnR = sigma_gauss_.lnr0;
  } else if (lnR > lnr1) {
    lnR = lnr1;
  }

  // Uniform grids: subtracting the origin and dividing by the spacing
  // measures the position in table intervals (sigma2_field_read walks
  // through the same arithmetic with a worked example).
  const double radius_position = (lnR-sigma_gauss_.lnr0)
                                 /sigma_gauss_.dlnr;
  const double a_position = (a-sigma_gauss_.amin)/sigma_gauss_.da;

  int radius_node = (int) radius_position;
  int a_node = (int) a_position;

  // The final node reads its interval from the left (fraction 1).
  if (radius_node >= sigma_gauss_.nr-1) {
    radius_node = sigma_gauss_.nr-2;
  }
  if (a_node >= sigma_gauss_.na-1) {
    a_node = sigma_gauss_.na-2;
  }

  const double radius_fraction = radius_position-radius_node;
  const double a_fraction = a_position-a_node;

  double** values = sigma_gauss_.table[0];
  if (derivative) {
    values = sigma_gauss_.table[1];
  }

  const double lower = values[a_node][radius_node]+radius_fraction
      *(values[a_node][radius_node+1]-values[a_node][radius_node]);
  const double upper = values[a_node+1][radius_node]+radius_fraction
      *(values[a_node+1][radius_node+1]-values[a_node+1][radius_node]);

  return lower+a_fraction*(upper-lower);
}


// ---------------------------------------------------------------------------
// Gaussian-window variance of the linear total-matter density at (R,a):
// sigma_G^2(R,a) = integral dlnk Delta^2(k,a) exp(-(kR)^2), the
// halofit/BiHalofit smoothing convention (derivation above).
// Parameters: R in Mpc/h (clamped to the tabulated window), a the
// scale factor. Returns: sigma_G^2(R,a), dimensionless.
// ---------------------------------------------------------------------------
double sigma2_gauss(
    const double R, // smoothing radius in Mpc/h
    const double a  // scale factor
  )
{
  return exp(sigma2_gauss_read(R, a, 0))*a*a;
}


// ---------------------------------------------------------------------------
// Logarithmic radial slope of the Gaussian-window variance,
// dln sigma_G^2/dlnR at (R,a); -3 minus this slope at the nonlinear
// radius is BiHalofit's effective spectral index (neff_gauss below).
// Parameters: R in Mpc/h (clamped to the tabulated window), a the
// scale factor. Returns: dln sigma_G^2/dlnR, dimensionless (negative).
// ---------------------------------------------------------------------------
double dlnsigma2_gauss_dlnr(
    const double R, // smoothing radius in Mpc/h
    const double a  // scale factor
  )
{
  return sigma2_gauss_read(R, a, 1);
}


// ---------------------------------------------------------------------------
// ln R_NL of one scale-factor row, read from that row's inverse table.
//
// The nonlinear radius solves sigma_G(R_NL) = 1, i.e. ln sigma_G^2 =
// 0. The row's inverse table is uniform in y = ln sigma_G^2, so the
// crossing is one index-arithmetic read: position = (0 - ymin)/dy,
// then linear interpolation between the two bracketing lnR values.
//
// A row whose variance never crosses one has no resolved nonlinear
// radius inside this table. At high redshift a low-amplitude cosmology
// can keep sigma_G below one over the tabulated radius range; a crossing
// at a smaller radius is not excluded. Stop with the sampled range so
// the caller can check its physical support instead of using a clamp.
// ---------------------------------------------------------------------------
static double rnl_gauss_row(
    const int row // scale-factor row index
  )
{
  const double ymin = sigma_gauss_.inverse_y[row][0];
  const double dy = sigma_gauss_.inverse_y[row][1];
  const double ymax = ymin+(sigma_gauss_.ninv-1)*dy;

  if (!(ymin <= 0.0 && 0.0 <= ymax)) {
    log_fatal("rnl_gauss: sigma_G(R) never reaches 1 at a=%g "
              "(ln sigma_G^2 spans [%g,%g] over the tabulated radii)",
              sigma_gauss_.amin+row*sigma_gauss_.da, ymin, ymax);
    exit(1);
  }

  const double position = (0.0-ymin)/dy;
  int node = (int) position;
  if (node >= sigma_gauss_.ninv-1) {
    node = sigma_gauss_.ninv-2;
  }
  const double fraction = position-node;

  const double* restrict inverse = sigma_gauss_.inverse[row];
  return inverse[node]+fraction*(inverse[node+1]-inverse[node]);
}


// ---------------------------------------------------------------------------
// BiHalofit nonlinear radius R_NL(a): the radius where the Gaussian-
// smoothed linear total-matter field reaches unit variance,
// sigma_G(R_NL, a) = 1 (Smith et al. astro-ph/0207664 define the
// nonlinear wavenumber k_NL = 1/R_NL this way; Takahashi et al.
// arXiv:1911.07886 keep the convention).
//
// Read from the per-row inverse tables at the two a rows bracketing the
// request, then interpolated linearly in a on ln R_NL.
//
// Parameters: a the scale factor in [limits.a_min, 1].
// Returns: R_NL(a) in Mpc/h. Errors if sigma_G never crosses one at
// a bracketing row (see rnl_gauss_row).
// ---------------------------------------------------------------------------
double rnl_gauss(
    const double a // scale factor
  )
{
  if (!isfinite(a) || a < limits.a_min || a > 1.0) {
    log_fatal("rnl_gauss: a=%g; require a in [%g,1]", a, limits.a_min);
    exit(1);
  }

  sigma2_gauss_build();

  const double a_position = (a-sigma_gauss_.amin)/sigma_gauss_.da;
  int a_node = (int) a_position;
  if (a_node >= sigma_gauss_.na-1) {
    a_node = sigma_gauss_.na-2;
  }
  const double a_fraction = a_position-a_node;

  const double lower = rnl_gauss_row(a_node);
  const double upper = rnl_gauss_row(a_node+1);

  return exp(lower+a_fraction*(upper-lower));
}


// ---------------------------------------------------------------------------
// BiHalofit effective spectral slope n_eff(a) = -3 - dln sigma_G^2/dlnR
// at R = R_NL(a): the local slope of the linear spectrum at the
// nonlinear scale (for a power law P ~ k^n it equals n exactly).
//
// Each bracketing a row reads its own nonlinear radius from its inverse
// table and its slope at that radius from the dense slope table, both
// by index arithmetic; the two row values interpolate linearly in a.
//
// Parameters: a the scale factor in [limits.a_min, 1].
// Returns: n_eff(a), dimensionless. Errors as rnl_gauss.
// ---------------------------------------------------------------------------
double neff_gauss(
    const double a // scale factor
  )
{
  if (!isfinite(a) || a < limits.a_min || a > 1.0) {
    log_fatal("neff_gauss: a=%g; require a in [%g,1]", a, limits.a_min);
    exit(1);
  }

  sigma2_gauss_build();

  const double a_position = (a-sigma_gauss_.amin)/sigma_gauss_.da;
  int a_node = (int) a_position;
  if (a_node >= sigma_gauss_.na-1) {
    a_node = sigma_gauss_.na-2;
  }
  const double a_fraction = a_position-a_node;

  double neff[2]; // the two bracketing rows' effective slopes
  for (int side=0; side<2; side++) {
    const int row = a_node+side;
    const double lnr_nl = rnl_gauss_row(row);

    // The row's slope at its own nonlinear radius, read from the
    // uniform lnR grid by index arithmetic (the radius lies inside
    // the window whenever the unit crossing does).
    const double position = (lnr_nl-sigma_gauss_.lnr0)
                            /sigma_gauss_.dlnr;
    int node = (int) position;
    if (node >= sigma_gauss_.nr-1) {
      node = sigma_gauss_.nr-2;
    }
    const double fraction = position-node;

    const double* restrict slope = sigma_gauss_.table[1][row];
    neff[side] = -3.0-(slope[node]
                       +fraction*(slope[node+1]-slope[node]));
  }

  return neff[0]+a_fraction*(neff[1]-neff[0]);
}


// ---------------------------------------------------------------------------
// sigma8(a): the rms of the linear total-matter density in a top-hat
// sphere of radius 8 Mpc/h, read from the saved total-matter table.
//
// The top-hat table's axis is halo mass, so the 8 Mpc/h sphere enters
// through the mass it contains, M_8 = (4 pi/3) rho_m 8^3 with rho_m
// the mean comoving total-matter density.
//
// M_8 generally falls between two lnM nodes, so this is an ordinary
// interpolated read of the table, not an exact node value.
//
// Parameters: a the scale factor in [limits.a_min, 1].
// Returns: sigma8(a) = sigma_m(8 Mpc/h, a), dimensionless.
// ---------------------------------------------------------------------------
double sigma8_matter(
    const double a // scale factor
  )
{
  // rho_crit is stored per (c/H0)^3; convert to the Mpc/h volume unit
  // before forming the mass of the 8 Mpc/h sphere, as the top-hat
  // build does for its mass-radius map.
  const double rho_unit = cosmology.rho_crit/pow(cosmology.coverH0, 3.0);
  const double radius = 8.0; // Mpc/h, the sigma8 convention
  const double mass_8 = 4.0*M_PI*rho_unit*cosmology.Omega_m
                        *radius*radius*radius/3.0;

  return sqrt(sigma2_matter(mass_8, a));
}
