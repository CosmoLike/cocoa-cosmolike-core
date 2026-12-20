#ifndef COSMOLIKE_COSMO2D_SCUTS_H
#define COSMOLIKE_COSMO2D_SCUTS_H
#ifdef __cplusplus
extern "C" {
#endif

// SCUTS_RESTRICT spells the restrict qualifier of the declarations
// below: restrict in C, __restrict__ in C++ (which has no restrict).
#ifdef __cplusplus
#define SCUTS_RESTRICT __restrict__
#else
#define SCUTS_RESTRICT restrict

// Limits and grids shared by the shear scale cuts (cosmo2D_scuts.c) and
// the CMB-lensing ones (cmb_data_vector/cosmo2D_scuts_cmb.c): both read
// the same logarithmic axes and apply the same zero limits. C sources
// only (this block sits in the #else branch).
//
//   SCUTS_MIN_RESPONSE_NORM - an RF denominator (the total absolute
//                             response) at or below it gives RF = 0
//   SCUTS_MIN_SIGNAL_ABS    - a derivative or a signal at or below it in
//                             absolute value gives a log response of 0
//   SCUTS_MIN_CUBIC_NODES   - the fewest nodes a natural cubic spline
//                             needs; a coarse grid with fewer stays exact
#define SCUTS_MIN_RESPONSE_NORM 1e-300
#define SCUTS_MIN_SIGNAL_ABS 1.e-50
#define SCUTS_MIN_CUBIC_NODES 4

// The grid of a cached (ln k, ln l) table: bounds and uniform steps of
// both axes (l the multipole, k the wavenumber in (Mpc/h)^-1).
typedef struct {
  double lnl_min; // ln l at the first node
  double lnl_max; // ln l at the last node
  double dlnl;    // node step in ln l
  double lnk_min; // ln k at the first node
  double lnk_max; // ln k at the last node
  double dlnk;    // node step in ln k
} scuts_log_grid;

// The grid of a table in ln k alone (the real-space log responses).
typedef struct {
  double lnk_min; // ln k at the first node
  double lnk_max; // ln k at the last node
  double dlnk;    // node step in ln k
} scuts_lnk_grid;

// Allocate the shared shear and CMB response grid with the exact k bounds.
// The caller frees the returned nodes after integrating the response.
double* scuts_response_nodes(
    const int n,          // dense k sample count
    scuts_lnk_grid* grid  // log coordinates of the same nodes
  );
#endif

// Blend two k-rows of a cached (ln k, ln l) table at one fixed weight t:
// out[p][i] = row0[p][i] + t*(row1[p][i] - row0[p][i]) for every plane p
// and ell node i. This is linear interpolation in ln k at one fixed k,
// read on the table's own ell nodes; the body is SIMDe-vectorized.
void limber_krow_blend(
    const int ntab,                     // number of planes (1 or 2)
    const double** SCUTS_RESTRICT row0, // left k-row per plane [ntab][nell]
    const double** SCUTS_RESTRICT row1, // right k-row per plane [ntab][nell]
    double** SCUTS_RESTRICT out,        // output rows [ntab][nell]
    const double weight,                // fixed blend weight
    const int nell                      // number of multipoles
  );                    // row length

// Exact integral of |v| over one interval of width dx, with v linear
// from va (left node) to vb (right node). A sign change inside the
// interval splits the area into two triangles.
double scuts_abs_lin_full(
    const double va, // value at left endpoint
    const double vb, // value at right endpoint
    const double dx  // interval width
  );

// The same integral over the first part [0, tt] of the interval only
// (0 <= tt <= dx): the last, partial interval of an RF numerator.
double scuts_abs_lin_part(
    const double va, // value at left endpoint
    const double vb, // value at right endpoint
    const double dx, // interval width
    const double tt  // partial width from left
  );
#undef SCUTS_RESTRICT

// ----------------------------------------------------------------------------
// Naming convention:
// ----------------------------------------------------------------------------
// g = galaxy positions ("g" as in "galaxy")
// s = kappa from source galaxies ("s" as in "shear")
//
// The CMB-lensing scale cuts (C_ks, w_ks) are declared in
// cmb_data_vector/cosmo2D_scuts_cmb.h.

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// DERIVATIVE: dlnX/dlnk: important to determine scale cuts (2011.06469 eq 17)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// dlnxi_pm/dlnk at one wavenumber for every tomographic pair and angular
// bin: Legendre sums of the batched dC_ss/dlnk over every integer
// multipole, normalized by xi_pm(theta). Call it outside parallel
// regions: its static work arrays are shared by every caller.
double** dlnxi_dlnk_pm_tomo_nointerp(
    const double k    // wavenumber in (Mpc/h)^-1
  ); // returns [2][NSIZE*Ntheta] (caller frees): [0] = xi+, [1] = xi-

// Cached (in ln k) version of the function above; what the RF_xi
// integrals read. A k outside the Ntable.dCX_dlnk grid returns 0.
double dlnxi_dlnk_pm_tomo(
    const double k,   // wavenumber in (Mpc/h)^-1
    const int pm,     // 1 = xi_+, 0 = xi_-
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first source redshift bin
    const int nj      // second source redshift bin
  );

// Cached dC_ss/dlnk (2011.06469 eq 17) on a (ln k, ln l) table filled by
// dC_ss_dlnk_tomo_limber_work; a (k, l) outside the table returns 0
// (k <= 0 and l <= 0 included).
double dC_ss_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int EE      // 1 = E-mode, 0 = B-mode
  );

// Cached dlnC_ss/dlnk = (dC_ss/dlnk)/C_ss on the same grid, filled by the
// normalized mode of dC_ss_dlnk_tomo_limber_work.
double dlnC_ss_dlnk_tomo_limber(
    const double k,   // wavenumber in (Mpc/h)^-1
    const double l,   // multipole
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int EE      // 1 = E-mode, 0 = B-mode
  );

// Batch real-space response function RF(kmax, theta) =
// int_{-infty}^{ln kmax} |dlnxi_pm/dlnk| normalized by the full-line
// integral (2011.06469 eq 17), for every tomographic pair and angular
// bin on a ln kmax grid.
void RF_xi_tomo_limber_work(
    const double* lnkmaxx, // ln kmax values (length nkmax), k in (Mpc/h)^-1
    const int nkmax,       // number of ln kmax values
    const int NSIZE,       // number of tomo shear power spectra
    double**** table       // output [2][NSIZE][nkmax][Ntheta]: xi+ and xi-
  );

// Batch response function RF(kmax, l) = int_{-infty}^{ln kmax} |dlnC/dlnk|
// normalized by the full-line integral (2011.06469 eq 17), for every
// tomographic pair on a (ln kmax, ell) grid.
void RF_C_ss_tomo_limber_work(
    const double* lnkmaxx, // ln kmax values (length nkmax), k in (Mpc/h)^-1
    const int nkmax,       // number of ln kmax values
    const double* lx,      // multipole values (length nl)
    const int nl,          // number of multipole values
    const int NSIZE,       // number of tomo shear power spectra
    double**** table       // output [2][NSIZE][nkmax][nl]: EE and BB
  );

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_gg (arXiv:2603.13031)
// The split C_l = C_l^IR + C_l^UV, with C_l^IR computed from the 3D
// power spectrum times a step keeping k <= kmax/D(z) (kmax in h/Mpc at
// z = 0, D the linear growth factor with D(0) = 1); a band is kept
// while |C_l^UV|/(|C_l^UV| + |C_l^IR|) < alpha
//
// Every UV-fraction function below turns the global k window gg_kwin
// (structs.h) on and off again: call them outside parallel regions.
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// The Fourier gg spectra of one evaluation (autos, then the cross pairs
// when installed) along the data-vector path, with the k window on for
// kmax > 0 (the IR part for keep_ir = 1, the UV part for keep_ir = 0)
// or off for kmax <= 0 (the full spectra).
void C_gg_kwindow_tomo_ells(
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out,         // output autos [clustering_Npowerspectra][nell]
    double** outx         // output pairs [gg_cross_npairs][nell] (or NULL)
  );

// The UV-fraction scale cuts of every gg spectrum (s = autos, then
// pairs: the data-vector order) on an ascending kmax grid: the full
// spectra, their IR parts, the UV fractions and the number of bands
// kept (a prefix in l, shortened where needed so the cut tightens as
// kmax decreases). nspec = clustering_Npowerspectra + gg_cross_npairs.
void gg_scale_cuts_tomo_ells_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    const double* ells,   // band centers, ascending (nell)
    const int nell,       // number of band centers
    double** full,        // out: full C_l^gg [nspec][nell]
    double*** ir,         // out: C_l^IR [nkmax][nspec][nell]
    double*** uvfrac,     // out: UV fraction [nkmax][nspec][nell]
    int** nkeep           // out: kept-band count [nkmax][nspec]
  );

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: FOURIER C_ss AND C_gs (arXiv:2603.13031)
// The split of the C_gg section above, for cosmic shear (Limber) and
// galaxy-galaxy lensing (Limber or FKEM, as the likelihood selected),
// through the same k window gg_kwin (declared in structs.h, defined in
// structs.c; set_gg_kwindow and unset_gg_kwindow in cosmo2D.c)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// The Fourier cosmic-shear EE spectra of every source pair along the
// data-vector path, with the k window on for kmax > 0 (the IR part for
// keep_ir = 1, the UV part for keep_ir = 0) or off for kmax <= 0 (the
// full spectra).
void C_ss_kwindow_tomo_ells(
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out_EE       // out: C_l^EE (full, IR or UV part)
                          // [shear_Npowerspectra][nell]
  );

// The Fourier galaxy-galaxy lensing spectra of every ggl pair along the
// data-vector path (Limber or FKEM, as adopt_limber_gs selects), with
// the k window on for kmax > 0 or off for kmax <= 0.
void C_gs_kwindow_tomo_ells(
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out          // out: C_l^gs (full, IR or UV part)
                          // [ggl_Npowerspectra][nell]
  );

// The UV-fraction scale cuts of every cosmic-shear spectrum (rows =
// source pairs in the ss data-vector order) on an ascending kmax grid:
// as gg_scale_cuts_tomo_ells_work.
void ss_scale_cuts_tomo_ells_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    const double* ells,   // band centers, ascending (nell)
    const int nell,       // number of band centers
    double** full,        // out: full C_l^EE [shear_Npowerspectra][nell]
    double*** ir,         // out: C_l^IR [nkmax][shear_Npowerspectra][nell]
    double*** uvfrac,     // out: UV fraction [nkmax][shear_Npowerspectra][nell]
    int** nkeep           // out: kept-band count [nkmax][shear_Npowerspectra]
  );

// The UV-fraction scale cuts of every galaxy-galaxy lensing spectrum
// (rows = ggl pairs in the gs data-vector order) on an ascending kmax
// grid: as gg_scale_cuts_tomo_ells_work.
void gs_scale_cuts_tomo_ells_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    const double* ells,   // band centers, ascending (nell)
    const int nell,       // number of band centers
    double** full,        // out: full C_l^gs [ggl_Npowerspectra][nell]
    double*** ir,         // out: C_l^IR [nkmax][ggl_Npowerspectra][nell]
    double*** uvfrac,     // out: UV fraction [nkmax][ggl_Npowerspectra][nell]
    int** nkeep           // out: kept-band count [nkmax][ggl_Npowerspectra]
  );

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// UV-FRACTION SCALE CUT: REAL-SPACE w_gg (arXiv:2603.13031)
// The same split projected to w(theta) with the bin-averaged Legendre
// kernel of w_gg_tomo: w = w_IR + w_UV; an angular bin is kept while
// |w_UV|/(|w_UV| + |w_IR|) < alpha
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// w(theta) of every lens bin (autos) with the engine the likelihood
// selected (Limber, FKEM or low-rank), with the k window on for
// kmax > 0 (IR part for keep_ir = 1, UV part for keep_ir = 0) or off
// for kmax <= 0 (the full w; with adopt_limber_gg = 1 equal to
// w_gg_tomo bit for bit). Its kernel and Limber table are its own; it
// never touches the caches of the data vector.
void w_gg_kwindow_tomo(
    const double kmax,    // cut at z = 0 in h/Mpc; <= 0 = no window
    const int keep_ir,    // 1 = IR part, 0 = UV part
    double* w_vec         // output [clustering_nbin*Ntheta], nz*Ntheta + i
  );

// The UV-fraction scale cuts of w(theta) per lens bin on an ascending
// kmax grid: the full w, its IR parts, the UV fractions and the number
// of angular bins kept (a suffix in theta, shortened where needed so
// the cut tightens as kmax decreases).
void w_gg_scale_cuts_tomo_work(
    const double* kmax,   // cuts at z = 0 in h/Mpc, ascending (nkmax)
    const int nkmax,      // number of cuts
    const double alpha,   // allowed UV fraction
    double** full,        // out: full w(theta) [clustering_nbin][Ntheta]
    double*** ir,         // out: w_IR [nkmax][clustering_nbin][Ntheta]
    double*** uvfrac,     // out: UV fraction [nkmax][clustering_nbin][Ntheta]
    int** nkeep           // out: kept-bin count [nkmax][clustering_nbin]
  );

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
