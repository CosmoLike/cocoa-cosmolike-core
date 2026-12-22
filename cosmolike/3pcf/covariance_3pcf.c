#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <gsl/gsl_sf_bessel.h>
#include "simde/x86/sse2.h"
#include "covariance_3pcf.h"
#include "cosmolike/basics.h"
#include "log.c/src/log.h"
#include <string.h>
#include "cosmolike/halo_model/halo_profile.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------------------
// Covariance of aperture-mass statistics and shear correlation functions.
//
// The file has two parts:
//
//   - Generic contractions (filtered_pair_3pcf, connected_gram_3pcf,
//     gaussian_aperture_covariance_3pcf): kernels for any filtered
//     scalar fields, with no survey, cosmology or halo model inside.
//   - The physical covariance (covariance_physical_3pcf and the helpers
//     after it): six covariance terms of aperture-mass moments and
//     binned shear correlations in a pure-lensing halo model.
//
// Conventions shared by both parts:
//
//   - Arrays use contiguous C order: the last index changes fastest.
//   - size_t is an unsigned type large enough for any array offset.
//     Each dimension is cast to size_t before a product, so index
//     arithmetic cannot overflow int.
//   - Errors stop through log_fatal; tables come from the core
//     allocators (malloc1d, calloc1d, malloc1d_int).
//   - No function changes its inputs, and outputs overlap no input.
//   - Quadrature sums keep their input order, so results do not depend
//     on the number of OpenMP threads.
//
// SIMD (single instruction, multiple data) applies one arithmetic
// operation to several numbers held in positions called lanes. A v2d
// (defined in halo_profile.h) holds two doubles, lane 0 and lane 1.
// SIMDe, a portable header library, maps these SSE2 intrinsics to the
// vector instructions of each processor (NEON included).
//
// In this file the lanes hold separate outputs or separate quadrature
// nodes; they never reorder a sum. Unaligned loads and stores (loadu,
// storeu) accept ordinary buffers, which make no alignment promise.
//
// In C, volatile marks accesses to an object as observable side
// effects that the compiler must preserve. A hardware register, whose
// value may change independently of the program, is a common example.
// Here each volatile double is a private local temporary used to
// control floating-point rounding. Volatile alone supplies no thread
// synchronization.
//
// Equal bits in vector and scalar paths. A compiler may contract
// sum += a*b into one fused multiply-add (FMA), which rounds once.
// The separate SIMD multiply and add here round twice: first the
// product, then the sum. Storing a*b in a volatile double and reading
// it back for the addition forces the product to round separately,
// preventing contraction across that store and read. This lets the
// scalar remainder round in the same way as the vector lanes.
// ---------------------------------------------------------------------------

// Critical density at z = 0 in (Msun/h)/(Mpc/h)^3.
static const double critical_density_3pcf = 2.77536627e11;


// ============================================================================
// [SECTION] GENERIC CONTRACTIONS FOR FILTERED SCALAR FIELDS
// ============================================================================
//
// A circular aperture filter turns a map into one scalar value at each
// aperture center. These functions build covariances of such values in
// two ways:
//
//   - Gaussian fields: Wick's theorem writes a six-field expectation as
//     a sum of products of two-field correlations
//     (gaussian_aperture_covariance_3pcf).
//   - Connected part, the part of a covariance that no product of
//     two-field correlations accounts for: when a model writes it as an
//     integral over responses (below), the covariance is a weighted
//     Gram matrix (connected_gram_3pcf).
//
// The connected form is
//
//   C_ij = integral dnu H_i(nu) H_j(nu),
//
// with nu the integration label and H_i the response of observable i.
// A Gram matrix has entry (i,j) equal to the weighted inner product of
// response i with response j. filtered_pair_3pcf supplies the radial
// pair correlation that the Gaussian contraction reads.
//
// Linke et al. (2023), arXiv:2212.04485, discuss the Gaussian aperture
// covariance and the survey-window distinction; the sums below
// implement their stated equations directly. The connected contraction
// does not supply the bispectrum-squared or power-times-trispectrum
// terms.
//
// The caller checks array lengths, finite values and physical domains;
// the guards below catch invalid dimensions, pointers and field labels.
// Only the pair transform allocates: one temporary J0 Bessel table,
// filled by an OpenMP team before the field-pair workers start.


// ---------------------------------------------------------------------------
// Radial pair correlation from an angular power spectrum.
//
// Derivation and logic:
// The Fourier convention is
//
//   X(theta) = integral d^2ell/(2*pi)^2 X(ell) exp(i ell.theta),
//
// with theta the angular position and ell the angular wavevector.
// Isotropy makes the power depend on ell's length alone. Integrating
// the polar angle of ell gives 2*pi*J0(ell*r), with J0 the Bessel
// function of the first kind of order zero and r the separation, so
// the remaining measure is dell*ell/(2*pi).
//
// Each of the two fields contributes one real circular filter U. The
// caller's quadrature approximates that integral, and the result is
// the pair correlation K_ij(r) of the two filtered fields. A finite ell
// interval returns a finite-interval correlation; the caller must test
// that the interval and spacing resolve the separations it requests.
//
// A field label can combine a source bin and an aperture radius. power
// may repeat the same source-bin spectrum for several radii. Noise,
// when present, already lives inside power; adding it again here would
// double count it. With angles in radians, ell*r is dimensionless, and
// K carries the units of the product of the two filtered fields.
//
// Cache invalidation:
// The temporary J0 table belongs to this call's ell and separation
// grids. Every source/filter pair shares it, and the call frees it on
// return.
//
// Thread safety:
// Each worker owns one ordered field-pair output row. The ell sum is
// serial within each radial sample, so scheduling does not change it.
// Calling within an existing OpenMP region does not create another team.
// ---------------------------------------------------------------------------
void filtered_pair_3pcf(
    const int nfield,           // number of field/filter labels
    const int nell,             // number of multipole quadrature nodes
    const int nradial,          // number of separation samples
    const double* ell,          // nonnegative multipoles [nell]
    const double* ell_weights,  // quadrature weights for dell [nell]
    const double* separations,  // separations in radians [nradial]
    const double* filters,      // real Fourier filters [nfield,nell]
    const double* power,        // total angular power [nfield,nfield,nell]
    double* out                 // pair functions [nfield,nfield,nradial]
  )
{
  if (nfield <= 0
      || nell <= 0
      || nradial <= 0
      || NULL == ell
      || NULL == ell_weights
      || NULL == separations
      || NULL == filters
      || NULL == power
      || NULL == out) {
    log_fatal("filtered_pair_3pcf: invalid dimensions or pointer");
    exit(1);
  }

  // The flat-sky measure factor 1/(2*pi) in dell*ell/(2*pi). Halving
  // M_1_PI, the nearest double to 1/pi, is exact and gives the nearest
  // double to 1/(2*pi).
  const double inverse_two_pi = 0.5*M_1_PI;

  if ((size_t)nell > (size_t)INT_MAX/(size_t)nradial) {
    log_fatal("filtered_pair_3pcf: Bessel table size overflow");
    exit(1);
  }

  double* bessel_table = malloc1d((int)((size_t)nell*nradial));

  // J0 depends only on the two geometric coordinates. Calculate it once
  // per (ell,r), before any field-pair contraction. A row stores adjacent
  // radii contiguously so that two SIMD lanes need one ordinary load.
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int multipole=0; multipole<nell; multipole++) {
    for (int radial=0; radial<nradial; radial++) {
      bessel_table[(size_t)multipole*nradial + radial] =
        gsl_sf_bessel_J0(ell[multipole]*separations[radial]);
    }
  }

  // collapse(2) distributes ordered pairs (i,j), each with its own row of
  // nradial outputs. No worker writes another pair's row. Both orders are
  // evaluated so that the caller's power rows determine their own values.
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int i=0; i<nfield; i++) {
    for (int j=0; j<nfield; j++) {
      const size_t field_pair = (size_t)i*nfield + j;
      const double* restrict filter_i = filters + (size_t)i*nell;
      const double* restrict filter_j = filters + (size_t)j*nell;
      const double* restrict spectrum = power + field_pair*nell;
      double* restrict correlation = out + field_pair*nradial;

      // restrict tells the compiler that writes through correlation do
      // not change the input rows. Read-only rows may coincide, as happens
      // for i=j. Accesses in this loop use these qualified row pointers.
      // scalar: for each radius r and increasing ell, add
      //   dell_weight*ell/(2*pi)*U_i*U_j*P_ij*J0(ell*r) to K_ij(r).
      // SIMD lanes own neighboring radii; an odd final radius uses the
      // same scalar expression after the pair loop.
      for (int radial=0; radial<nradial; radial++) {
        correlation[radial] = 0.0;
      }

      for (int multipole=0; multipole<nell; multipole++) {
        double coefficient = ell_weights[multipole]*ell[multipole]
          *inverse_two_pi;
        coefficient *= filter_i[multipole]*filter_j[multipole];
        coefficient *= spectrum[multipole];
        const double* restrict bessel_row =
          bessel_table + (size_t)multipole*nradial;

        // Each radius shares the same filter/power coefficient. Hoisting
        // it outside the radius loop avoids recomputing it for every pair
        // of lanes. Node order for each output remains increasing ell.
        // Broadcast that one coefficient into both lanes of a vector.
        const v2d amplitude = simde_mm_set1_pd(coefficient);
        int radial = 0;

        // Lanes hold neighboring radii: the low lane accumulates the
        // output at r[radial], the high lane at r[radial + 1]. Each sum
        // stays in its own lane; nothing crosses between them.
        for (; radial + 1 < nradial; radial += 2) {
          // Load the two running sums correlation[radial] and
          // correlation[radial + 1]; the unaligned load needs no
          // special address.
          const v2d previous = simde_mm_loadu_pd(correlation + radial);
          // Load J0(ell*r) at the same two radii from this node's row.
          const v2d bessel = simde_mm_loadu_pd(bessel_row + radial);
          // Multiply coefficient times J0 separately in each lane.
          const v2d contribution = simde_mm_mul_pd(amplitude, bessel);
          // Add this ell node's contribution to each lane's running sum.
          const v2d updated = simde_mm_add_pd(previous, contribution);
          // Store both updated sums back over the two slots just read.
          simde_mm_storeu_pd(correlation + radial, updated);
        }

        // An odd radial count leaves one value with the identical scalar
        // expression. It is updated at this same multipole node.
        if (radial < nradial) {
          // Volatile prevents FMA contraction here, preserving the lane's
          // separate product and sum rounding (see the SIMD note above).
          volatile double contribution = coefficient*bessel_row[radial];
          correlation[radial] += contribution;
        }
      }
    }
  }

  free(bessel_table);
}


// ---------------------------------------------------------------------------
// Symmetric weighted Gram matrix of connected responses.
//
// Derivation and logic:
// Suppose a connected covariance has the form
//
//   C_ij = integral dnu H_i(nu) H_j(nu),
//
// with nu the integration label and H_i the response of observable i.
// Quadrature replaces dnu by weights[node], and H_i by one row of
// responses.
//
// Example: in a Poisson one-halo model the node labels halo mass and
// distance; H_i is that halo's estimator response integrated over its
// center, and dnu carries the number-density measure and the inverse
// survey area. Deriving H_i for the actual estimator is the caller's
// task. This routine only performs the contraction, so any response
// model of the same mathematical form can use it.
//
// For nonnegative weights, the quadratic form x_i C_ij x_j of any test
// vector x equals a sum of nonnegative squares,
//
//   sum_node weights[node]*(sum_i x_i H_i[node])^2,
//
// so the matrix is positive semidefinite in exact arithmetic. Roundoff
// may still produce small negative eigenvalues; this code does not
// repair or invert the matrix, and it inserts no factor of two and no
// survey area.
//
// Cache invalidation:
// No cache. Responses and all measure factors come from the caller.
//
// Thread safety:
// Worker i computes columns j>=i and writes their symmetric partners.
// No other worker owns either member of those pairs. Each node sum keeps
// its original order; there is no OpenMP reduction across nodes.
// ---------------------------------------------------------------------------
void connected_gram_3pcf(
  const int nrow,              // number of observable responses
  const int nnode,             // number of shared quadrature nodes
  const double* responses,     // observable responses [nrow,nnode]
  const double* weights,       // nonnegative complete measure [nnode]
  double* out                  // symmetric covariance [nrow,nrow]
)
{
  if (nrow <= 0
      || nnode <= 0
      || NULL == responses
      || NULL == weights
      || NULL == out) {
    log_fatal("connected_gram_3pcf: invalid dimensions or pointer");
    exit(1);
  }

  // All output writes use this restrict-qualified pointer. No input
  // aliases its storage; the binding checks the weight domain and sizes.
  double* restrict covariance = out;

  // Row i owns every upper-triangle entry starting there and its mirror.
  // The two SIMD lanes below represent columns j and j+1 in that row.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int i=0; i<nrow; i++) {
    const double* restrict response_i = responses + (size_t)i*nnode;
    int j = i;

    // The loop bound keeps both columns j and j+1 inside the matrix.
    // scalar: for each column c,
    // covariance[i,c] += weights[node]*response_i[node]*response_c[node].
    for (; j + 1 < nrow; j += 2) {
      const double* restrict response_j = responses + (size_t)j*nnode;
      const double* restrict response_next =
        responses + (size_t)(j + 1)*nnode;

      // Zero the sums for columns j (low lane) and j+1 (high lane).
      v2d sum = simde_mm_setzero_pd();

      // Advance through the same quadrature nodes for both columns. Only
      // the right response changes between lanes; the left is shared.
      for (int node=0; node<nnode; node++) {
        const double weighted_left = weights[node]*response_i[node];
        // Copy the weighted left response into both lanes.
        const v2d left = simde_mm_set1_pd(weighted_left);
        // High lane is column j+1; low lane is column j.
        const v2d right = simde_mm_set_pd(
          response_next[node], response_j[node]);
        // Form the two response products at this node.
        const v2d contribution = simde_mm_mul_pd(left, right);
        // Add each product to its own ordered node sum.
        sum = simde_mm_add_pd(sum, contribution);
      }

      double values[2];
      // Extract the two ordered node sums into a local array:
      // values[0] is column j (low lane), values[1] is column j+1.
      simde_mm_storeu_pd(values, sum);
      covariance[(size_t)i*nrow + j] = values[0];
      covariance[(size_t)j*nrow + i] = values[0];
      covariance[(size_t)i*nrow + j + 1] = values[1];
      covariance[(size_t)(j + 1)*nrow + i] = values[1];
    }

    // A single remaining column gets the same ordered contraction.
    // When that column is the diagonal (j = i), both mirror writes
    // land on the same entry, which this row owns.
    if (j < nrow) {
      const double* restrict response_j = responses + (size_t)j*nnode;
      double sum = 0.0;
      for (int node=0; node<nnode; node++) {
        // Volatile rounds each product and prevents FMA contraction with
        // the sum, as in the vector loop (see the SIMD note above).
        volatile double weighted_left = weights[node]*response_i[node];
        volatile double contribution = weighted_left*response_j[node];
        sum += contribution;
      }
      covariance[(size_t)i*nrow + j] = sum;
      covariance[(size_t)j*nrow + i] = sum;
    }
  }
}


// ---------------------------------------------------------------------------
// Gaussian covariance of raw cubic products of filtered maps.
//
// Derivation and logic:
// Let row I describe M_a(x) M_b(x) M_c(x), averaged over centers x,
// and row J describe M_d(y) M_e(y) M_f(y), where M_a is the filtered
// map of field label a and every M has zero mean. For a Gaussian field
// the cubic mean vanishes, and Wick's theorem gives the six-field
// expectation as 15 pairings.
//
// A pairing divides the six labeled positions into three pairs:
//
//   - three cross-pairs between x and y: 3! = 6 choices;
//   - one cross-pair: 3*3 = 9 choices. The two fields left behind at
//     each center pair with each other there.
//
// A within-center pair contributes the zero-separation correlation
// K(0); a cross-pair contributes K(r) at the center separation
// r = |x-y|. Repeated field labels do not remove these choices.
//
// The resulting integrand for triplets a[3], b[3] is
//
//   sum_permutation product_p K_{a[p],b[permutation[p]]}(r)
//   + sum_pq K_{a[p],b[q]}(r)
//       *K_{a[remaining p,0],a[remaining p,1]}(0)
//       *K_{b[remaining q,0],b[remaining q,1]}(0).
//
// For six identical labels this becomes 6*K(r)^3 + 9*K(r)*K(0)^2.
//
// The caller's radial_weights integrate this expression together with
// the center window; for a uniform large area A they approximate
// 2*pi*r*dr/A. A finite common center window can instead supply its
// angular-averaged overlap measure, provided the filtered map
// correlations remain stationary. Masking the field before filtering
// generally breaks that stationarity, and radial_weights cannot fix it.
//
// Scope. This is the covariance of raw map products, including any
// noise in K. This routine does not cover:
//
//   - a catalogue statistic that excludes repeated galaxies (it removes
//     some internal noise contractions and needs its own overlap
//     counting);
//   - a finite-triangle shear estimator, which is not automatically the
//     complete aperture map product;
//   - connected non-Gaussian cumulants and spin-2 xi-plus/minus rows.
//
// The result carries the units of the product of the two cubic
// observables when the caller's radial measure is dimensionless.
//
// Cache invalidation:
// No cache. pair_zero is explicit, independent of the radial grid.
//
// Thread safety:
// One worker owns each upper-triangle entry and its mirror. SIMD forms
// integrands at two r values, then adds them to the scalar integral in
// radial order. No radial sum is shared or reduced across workers.
// ---------------------------------------------------------------------------
void gaussian_aperture_covariance_3pcf(
  const int nfield,            // number of field/filter labels
  const int nradial,                // number of radial quadrature nodes
  const int nrow,              // number of cubic observable rows
  const int* triplets,         // zero-based field labels [nrow,3]
  const double* pair,          // K_ij(r) [nfield,nfield,nradial]
  const double* pair_zero,     // K_ij(0) [nfield,nfield]
  const double* radial_weights, // complete radial/window measure [nradial]
  double* out                  // symmetric covariance [nrow,nrow]
)
{
  if (nfield <= 0
      || nradial <= 0
      || nrow <= 0
      || NULL == triplets
      || NULL == pair
      || NULL == pair_zero
      || NULL == radial_weights
      || NULL == out) {
    log_fatal("gaussian_aperture_covariance_3pcf: invalid dimensions or "
      "pointer");
    exit(1);
  }

  // Check positional field labels before any worker turns them into pair
  // table offsets. Repeated valid labels are expected and remain intact.
  for (int row=0; row<nrow; row++) {
    for (int position=0; position<3; position++) {
      const int field = triplets[(size_t)row*3 + position];
      if (field < 0
          || field >= nfield) {
        log_fatal("gaussian_aperture_covariance_3pcf: field index out of "
          "range");
        exit(1);
      }
    }
  }

  // Every permutation matches the three left positions to three right
  // positions once. remaining[p] names the two positions other than p.
  const int permutations[6][3] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
    {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
  };
  const int remaining[3][2] = {{1, 2}, {0, 2}, {0, 1}};

  double* restrict covariance = out;

  // Row i owns each upper-triangle pair (i,j) and the reflected (j,i).
  // Symmetric input correlations make that reflection the same covariance.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int i=0; i<nrow; i++) {
    const int* first_triplet = triplets + (size_t)i*3;

    // Each j supplies a second cubic estimator. The pointer tables below
    // name its nine possible cross-correlations without copying their
    // values; repeated labels may correctly point to the same input row.
    for (int j=i; j<nrow; j++) {
      const int* second_triplet = triplets + (size_t)j*3;
      const double* cross[9];
      double zero_product[9];

      // Choose one leg from each triplet for the cross-pair. The two
      // remaining legs in each triplet give its correlation at zero lag.
      for (int first_leg=0; first_leg<3; first_leg++) {
        const int left0 = first_triplet[remaining[first_leg][0]];
        const int left1 = first_triplet[remaining[first_leg][1]];
        const double left_zero = pair_zero[(size_t)left0*nfield + left1];
        for (int second_leg=0; second_leg<3; second_leg++) {
          const int right0 = second_triplet[remaining[second_leg][0]];
          const int right1 = second_triplet[remaining[second_leg][1]];
          const double right_zero =
            pair_zero[(size_t)right0*nfield + right1];
          const size_t field_pair = (size_t)first_triplet[first_leg]*nfield +
            second_triplet[second_leg];
          cross[first_leg*3 + second_leg] = pair + field_pair*nradial;
          zero_product[first_leg*3 + second_leg] = left_zero*right_zero;
        }
      }

      double sum = 0.0;
      int ir = 0;

      // scalar: at each radial node, density is the six K*K*K terms plus
      // nine K*K(0)*K(0) terms; sum += radial_weight*density. Lanes 0/1
      // visit adjacent nodes, then an odd last node runs the same scalar
      // calculation below.
      for (; ir + 1 < nradial; ir += 2) {
        // Start both radial-node integrands at zero.
        v2d density = simde_mm_setzero_pd();

        // Three-cross terms use all six permutations of the right labels.
        // Each load reads two valid adjacent r entries of its pair row.
        for (int permutation=0; permutation<6; permutation++) {
          const int* order = permutations[permutation];
          // Load K_{a[0],b[order[0]]} at r[ir] and r[ir+1].
          const v2d first = simde_mm_loadu_pd(cross[order[0]] + ir);
          // Load the second cross-pair at the same radial nodes.
          const v2d second = simde_mm_loadu_pd(cross[3 + order[1]] + ir);
          // Load the third cross-pair at the same radial nodes.
          const v2d third = simde_mm_loadu_pd(cross[6 + order[2]] + ir);
          // Multiply the first two pair values separately at each r.
          const v2d first_two = simde_mm_mul_pd(first, second);
          // Complete the product of all three cross-pairs at each r.
          const v2d contribution = simde_mm_mul_pd(first_two, third);
          // Add this positional pairing to each radial integrand.
          density = simde_mm_add_pd(density, contribution);
        }

        // One-cross terms use each of the 3*3 choices once, with their
        // corresponding two within-center correlations fixed at r=0.
        for (int choice=0; choice<9; choice++) {
          // Load the chosen cross-correlation at two adjacent radii.
          const v2d between = simde_mm_loadu_pd(cross[choice] + ir);
          // Both radial nodes share the two within-center correlations.
          const v2d within = simde_mm_set1_pd(zero_product[choice]);
          // Form K(r)*K_left(0)*K_right(0) separately in each lane.
          const v2d contribution = simde_mm_mul_pd(between, within);
          // Add this one-cross pairing to both radial integrands.
          density = simde_mm_add_pd(density, contribution);
        }

        // Load the two radial window/quadrature weights; the measure
        // already carries any area factor.
        const v2d measure = simde_mm_loadu_pd(radial_weights + ir);
        // Weight each radial integrand with its own integration measure.
        const v2d weighted = simde_mm_mul_pd(measure, density);

        double values[2];
        // Store both weighted samples in their radial order.
        simde_mm_storeu_pd(values, weighted);
        sum += values[0];
        sum += values[1];
      }

      // An odd grid has one last sample. Evaluate its pairings in the same
      // order as the two-lane loop, then add its weighted contribution.
      // The volatile products prevent FMA contraction with the sums,
      // preserving the lanes' rounding (see the SIMD note above).
      if (ir < nradial) {
        double density = 0.0;
        for (int permutation=0; permutation<6; permutation++) {
          const int* order = permutations[permutation];
          volatile double first_two =
            cross[order[0]][ir]*cross[3 + order[1]][ir];
          volatile double contribution = first_two*cross[6 + order[2]][ir];
          density += contribution;
        }
        for (int choice=0; choice<9; choice++) {
          volatile double contribution = cross[choice][ir]*zero_product[choice];
          density += contribution;
        }
        volatile double weighted = radial_weights[ir]*density;
        sum += weighted;
      }

      covariance[(size_t)i*nrow + j] = sum;
      covariance[(size_t)j*nrow + i] = sum;
    }
  }
}

// ============================================================================
// [SECTION] PHYSICAL COVARIANCE: ROWS, TERMS AND NOTATION
// ============================================================================
//
// The rest of the file computes the physical covariance of
// aperture-mass statistics and shear correlation functions measured on
// the same lensing fields. The requested observables arrive as rows:
//
//   - A quadratic row is second order in the shear: the aperture-mass
//     second moment Map^2 at one filter radius, or a binned shear
//     correlation function xi+ / xi-. The xi estimator averages the
//     product of two shears at points displaced by -theta/2 and
//     +theta/2 from a common center.
//   - A cubic row is third order: the aperture-mass third moment Map^3.
//
// For every pair of rows the engine fills six covariance terms, one per
// family of the joint-cumulant partition. A connected correlation is
// the part of a joint correlation that no product of lower-order
// correlations accounts for; a Gaussian field has none beyond second
// order. The six families, in their slab order:
//
//   0 Gaussian    products of two-point functions alone (Wick's theorem
//                 on the Gaussian part of the fields)
//   1 BB          bispectrum times bispectrum: two connected
//                 three-field factors; not the shear B mode
//   2 P*T         a two-point function P times a connected four-field
//                 correlation T (a trispectrum) from the one-halo
//                 model; crosses two cubic rows
//   3 P*B         a two-point function times one bispectrum; crosses a
//                 quadratic row with a cubic row
//   4 one-halo    the fully connected cumulant of all the fields of the
//                 two rows, every field sourced by the same halo
//   5 abundance   the halo-abundance response: survey-scale density
//                 modes change how many halos the survey volume holds
//
// The partitions follow the aperture-statistics covariance of Linke et
// al. (2023), arXiv:2212.04485; the xi rows enter through their
// separation-bin weights as in Wielders et al. (2025), arXiv:2509.20443.
// This code is written from those equations and the flat-sky Fourier
// rules; it does not translate the GPL threepoint implementation.
//
// Notation shared by the helpers and assemblers below:
//
//   U_R(ell)    compensated aperture filter of radius R
//               (covariance_filter_3pcf)
//   Q(p,q,phi)  quadratic kernel of one row: the weight its estimator
//               gives two shear Fourier modes of magnitudes p and q at
//               relative angle phi (covariance_quadratic_3pcf)
//   K_ab(r)     two-point function of filtered fields a and b, shape
//               noise included, at center separation r; K_ab(0) is its
//               value at coincident centers (work->pair, pair_zero)
//   S_ab|c(q)   projected bispectrum of fields a, b and source bin c,
//               with the filters of a and b attached and their angles
//               integrated out; q is the magnitude of the open third
//               leg (work->bspec)
//   B_ab|c(r)   S transformed to center separation r with the third
//               filter attached (work->breal)
//   closure     the third side -(q+p) that closes a Fourier triangle
//               with sides q and p (covariance_closure_3pcf gives
//               its magnitude |q+p|)
//
// Field model and its limits:
//
//   - Pure gravitational lensing plus independent Gaussian E/B shape
//     noise. Shape noise is the white (scale-independent) power that
//     the random intrinsic ellipticities of the finitely many source
//     galaxies add to the measured shear; it feeds E and B alike.
//   - The connected four-, five- and six-field cumulants use a Poisson
//     one-halo model.
//   - The long-mode term is the halo-abundance response only. It is not
//     a full super-sample covariance (SSC: the covariance from density
//     modes larger than the survey), which adds growth, dilation and
//     tidal responses.
//   - Finite center windows keep the full filters inside each aperture.
//     A galaxy mask inside a filter, or a finite triangle selection,
//     defines a different estimator with its own covariance.
//
// State and threading:
//
//   - The one lazily built process state is the shared NFW
//     (Navarro-Frenk-White halo profile) transform table, described at
//     its definition below. It depends only on its node count and is
//     built on one thread before any parallel reader starts.
//   - Everything else is call-owned: the call prepares its tables before
//     any parallel reader starts and frees them before returning.
//   - Input arrays are borrowed: the engine reads them for one call
//     without copying, resizing or freeing them.
//   - Each parallel task owns complete rows or upper-triangle cells.
//
// Fourier measure. The planar measure d^2ell/(2*pi)^2 splits into
// ell dell/(2*pi) times dphi/(2*pi), and each split factor below carries
// one 0.5*M_1_PI = 1/(2*pi). Halving M_1_PI, the nearest double to 1/pi,
// is exact and gives the nearest double to 1/(2*pi).


// ============================================================================
// [SECTION] UTILITIES: CHECKS, ALLOCATION AND THE ORDERED SIMD DOT
// ============================================================================

// Multiply two array extents only after checking that their product
// fits the int element count the core allocators calloc1d and
// malloc1d_int take. Every multidimensional extent below passes through
// this helper first, so no allocation can silently truncate its count,
// and the flattened offsets inside the worker loops stay inside their
// allocations.
//
// Returns the product when it fits; otherwise the call stops with log_fatal.
static size_t covariance_product_3pcf(
  size_t first, // first array extent
  size_t second // second array extent; must be positive
)
{
  if (!(second > 0
        && first <= (size_t)INT_MAX/second)) {
    log_fatal("physical 3pcf covariance: workspace dimensions overflow the "
      "core allocator count");
    exit(1);
  }

  return first*second;
}


// Allocation convention of this file: every table allocates zero
// filled, through calloc1d, through malloc1d_int with an explicit
// memset, or through calloc, so the += accumulations below need no
// separate clearing pass.


// Weighted dot product sum_i w_i*(a_i*b_i), evaluated with SIMD on two
// adjacent quadrature nodes at a time. The lanes only evaluate; they do
// not reorder the accumulation: after each two-node step the low lane's
// value joins the running sum first and the high lane's value second,
// exactly the order a scalar loop would use.
//
// Every node, the scalar tail included, forms w*(a*b) with the product
// a*b rounded before the weight multiplies it, so moving a node between
// lanes cannot change a single bit of the result.
//
// Parameters:
//   count   - number of quadrature nodes
//   weights - [count] integration weights
//   first   - [count] first integrand factor
//   second  - [count] second integrand factor
//
// Returns:
//   the weighted dot product, accumulated in node order
static inline double covariance_dot_3pcf(
  int count, // number of quadrature nodes
  const double* weights, // [count] integration weights
  const double* first, // [count] first integrand factor
  const double* second // [count] second integrand factor
)
{
  double sum = 0.0;
  int node = 0;

  // scalar: for every pair of adjacent nodes,
  //   sum += weights[node]*(first[node]*second[node]);
  //   sum += weights[node + 1]*(first[node + 1]*second[node + 1]);
  // The vector step forms both weighted products at once (lane 0 holds
  // node, lane 1 holds node + 1) and then adds them in that same order.
  for (; node + 1 < count; node += 2) {
    // Load weights[node] and weights[node + 1]; loadu reads two valid
    // array elements and needs no aligned address.
    const v2d vWeights = simde_mm_loadu_pd(weights + node);
    // Load the first function at the same two nodes.
    const v2d vFirst = simde_mm_loadu_pd(first + node);
    // Load the second function at the same two nodes.
    const v2d vSecond = simde_mm_loadu_pd(second + node);
    // Multiply lane by lane: lane 0 holds first[node]*second[node] and
    // lane 1 holds first[node + 1]*second[node + 1], each rounded once.
    const v2d vProduct = simde_mm_mul_pd(vFirst, vSecond);
    // Apply each node's integration weight to its own lane.
    const v2d weighted = simde_mm_mul_pd(vWeights, vProduct);
    double value[2];
    // Copy both lanes into a two-element buffer on the stack.
    simde_mm_storeu_pd(value, weighted);
    // Add the low lane (node) before the high lane (node + 1): the
    // scalar accumulation order.
    sum += value[0];
    sum += value[1];
  }

  if (node < count) {
    // The last node of an odd count runs in scalar code. The strict
    // compile flags still allow fused multiply-add contraction, which
    // would skip the separate rounding of the weighted product that each
    // SIMD lane performs. Volatile forces that rounding before the final
    // addition (see the SIMD note above).
    volatile double weighted = weights[node]*(first[node]*second[node]);
    sum += weighted;
  }

  return sum;
}


// U_R(ell): the compensated aperture filter in Fourier space,
//
//   U_R(ell) = (ell*R)^2/2 * exp(-(ell*R)^2/2),
//
// the Crittenden-type filter (Crittenden et al.,
// arXiv:astro-ph/0012336) that the aperture-mass covariances of
// Linke et al. (2023), arXiv:2212.04485, use. Compensated means the
// real-space filter integrates to zero, so U_R(0) = 0 and a uniform
// mass sheet drops out of every aperture statistic.
//
// The convention R = 0 returns 1: an xi shear leg carries no aperture
// filter, and evaluating U with R = 0 lets the same kernel tables serve
// filtered and unfiltered legs alike.
//
// Parameters:
//   ell    - angular multipole
//   radius - aperture radius R in radians; 0 marks an unfiltered leg
static inline double covariance_filter_3pcf(
  double ell, // angular multipole
  double radius // aperture radius R in radians; 0: unfiltered leg
)
{
  if (0.0 == radius) {
    return 1.0;
  }
  const double filter_argument = ell*radius;
  const double square = filter_argument*filter_argument;
  return 0.5*square*exp(-0.5*square);
}



// ============================================================================
// [SECTION] HALO INGREDIENTS AND THE SHARED HALO TABLES
// ============================================================================

// Spherical top-hat window W(x) with x = kR, and its logarithmic
// derivative dW/dln R. Because x = kR at fixed wavenumber k, the
// derivative with respect to ln R equals the derivative with respect to
// ln x, which is what the second output evaluates:
//
//   W(x) = 3 (sin x - x cos x)/x^3,   dW/dln x = 3 sin(x)/x - 3 W(x).
//
// Accuracy of the small-x branch: near x = 0 the closed form subtracts
// two almost equal sine terms and loses precision. Below |x| = 0.01 a
// Taylor series takes over; its first omitted terms are of order x^8,
// about 1e-16 at the threshold, so the switch sits below double
// rounding and both outputs stay smooth across it.
//
// Parameters:
//   filter_argument - dimensionless argument kR
//   window     - out: W(x)
//   derivative - out: dW/dln x = dW/dln R at fixed k
static inline void covariance_tophat_3pcf(
  double filter_argument, // dimensionless argument kR
  double* window, // out: W(x)
  double* derivative // out: dW/dln x = dW/dln R at fixed k
)
{
  const double square = filter_argument*filter_argument;
  if (fabs(filter_argument) < 0.01) {
    *window = 1.0 - square/10.0 + square*square/280.0
      - square*square*square/15120.0;
    *derivative = -square/5.0 + square*square/70.0
      - square*square*square/2520.0;
  } else {
    *window = 3.0*(sin(filter_argument) - filter_argument
      *cos(filter_argument))/(filter_argument*square);
    *derivative = 3.0*sin(filter_argument)/filter_argument - 3.0*(*window);
  }
}


// The shared NFW transform table of this module: one nfw_profile
// descriptor (halo_profile.h owns the machinery) that
// covariance_nfw_3pcf below reads. The three-point covariance holds
// its own instance, separate from the ordinary halo code's, so a
// resolution choice here can never resize the table that halo.c and
// its intrinsic-alignment readers hold.
//
// Resolution: 524288 ln t nodes, four times the ordinary halo default.
// The module's radial-integral test compares u(k) against an
// independent 256-node Gauss-Legendre integral of the real density at
// relative tolerance 3e-10:
//
//   - the 131072-node default misses it (largest relative error 3.5e-9);
//   - this resolution passes (2e-10).
//
// The table depends on nothing but the node count (no cosmology, mass
// or redshift), so the descriptor's key slot stays 0 and the one
// rebuild condition is the node count itself.
//
// Thread safety: covariance_nfw_table_3pcf must finish on one thread
// before any parallel region reads the table (halo_profile.h). The
// serial entries of covariance_halos_3pcf and
// covariance_halo_terms_3pcf call it before their loops; once built,
// later calls only compare the node count.
static const int COVARIANCE_NFW_NODES_3PCF = 524288;

// No reset clears this table, on purpose: it depends only on the
// compile-time node count, never on cosmology, mass or redshift, so no
// setter can leave it describing an old state.
static nfw_profile covariance_nfw_profile_3pcf = {0};

// Prepare the NFW transform once, before a team starts reading it.
//
// The named critical section makes the test and the build one step, so
// two threads never build the table together. A build requested inside
// a parallel region stops the process: the first build must happen on
// one thread, before the team starts (see Thread safety above).
static void covariance_nfw_table_3pcf(void)
{
  #ifdef _OPENMP
  #pragma omp critical(covariance_nfw_table_3pcf)
  #endif
  {
    if (NULL == covariance_nfw_profile_3pcf.tab
        || COVARIANCE_NFW_NODES_3PCF != covariance_nfw_profile_3pcf.n_nodes) {
      #ifdef _OPENMP
      if (omp_in_parallel()) {
        log_fatal("3pcf NFW table must be prepared before parallel work");
        exit(1);
      }
      #endif
      nfw_profile_prepare(&covariance_nfw_profile_3pcf,
        COVARIANCE_NFW_NODES_3PCF, 0);
    }
  }
}


// Python callers build the same table while they hold the GIL (global
// interpreter lock: only the thread holding it runs Python), before the
// parallel C work starts. The production binding keeps the lock during
// that work; the notebook wrappers release it.
void covariance_nfw_warmup_3pcf(void)
{
  covariance_nfw_table_3pcf();
}


// Fourier transform u(k) of an NFW halo density profile truncated at
// the comoving radius r200. The NFW profile falls as
// 1/[(r/r_s)(1 + r/r_s)^2], where the scale radius r_s = r200/c marks
// the turnover between the inner 1/r and outer 1/r^3 slopes and c is
// the concentration. The transform divides by the enclosed mass, so
// u(0) = 1 exactly. In the scaled variable y = r/r_s the transform is
//
//   u(k) = int_0^c dy y/(1+y)^2 sinc(k r_s y) / [ln(1+c) - c/(1+c)],
//
// and the dimensionless reader nfw_u in halo_profile.h evaluates it.
// That shared reader owns the exact zero limit, the small-q radial
// expansion and the f/G table expression. Here k*r200 supplies its
// dimensionless q; the covariance retains its own radius, concentration
// prescription and table descriptor.
//
// covariance_nfw_table_3pcf must have run (the build is not
// thread-safe; this read is).
//
// Parameters:
//   k             - comoving wavenumber, h/Mpc
//   r200          - comoving truncation radius, Mpc/h
//   concentration - NFW concentration c = r200/r_s
static inline double covariance_nfw_3pcf(
  double k, // comoving wavenumber, h/Mpc
  double r200, // comoving truncation radius, Mpc/h
  double concentration // NFW concentration c = r200/r_s
)
{
  return nfw_u(&covariance_nfw_profile_3pcf, concentration, k*r200);
}


// Check a supplied variance snapshot before any quadrature or parallel
// read. Keeping its coordinates alongside its values makes a changed
// mass or line-of-sight (LOS) grid an explicit mismatch, rather than a
// table that silently describes another grid.
static void covariance_variance_check_3pcf(
  const covariance_input_3pcf* input, // grids and optional variance snapshot
  const int nz, // redshift count of the actual halo request
  const double* redshifts, // redshift nodes of that request [nz]
  const double rho // density defining the current halo smoothing radii
)
{
  if (0 == input->nhalo_z
      && NULL == input->halo_z
      && NULL == input->halo_mass
      && NULL == input->halo_sigma2
      && NULL == input->halo_dlnsigma_dlnm
      && 0.0 == input->halo_reference_rho) {
    return;
  }
  if (nz != input->nhalo_z
      || NULL == input->halo_z
      || NULL == input->halo_mass
      || NULL == input->halo_sigma2
      || NULL == input->halo_dlnsigma_dlnm
      || rho != input->halo_reference_rho) {
    log_fatal(
      "physical 3pcf covariance: variance snapshot needs all arrays, the "
      "requested redshift count and the current halo reference density");
    exit(1);
  }
  for (int iz=0; iz<nz; iz++) {
    if (redshifts[iz] != input->halo_z[iz]) {
      log_fatal(
        "physical 3pcf covariance: variance redshifts differ from the "
        "halo request; prepare a matching snapshot");
      exit(1);
    }
  }
  for (int im=0; im<input->nmass; im++) {
    if (input->mass[im] != input->halo_mass[im]) {
      log_fatal(
        "physical 3pcf covariance: variance masses differ from the "
        "halo request; prepare a matching snapshot");
      exit(1);
    }
  }
  const size_t count = covariance_product_3pcf(nz, input->nmass);
  for (size_t index=0; index<count; index++) {
    if (!isfinite(input->halo_sigma2[index])
        || 0.0 >= input->halo_sigma2[index]
        || !isfinite(input->halo_dlnsigma_dlnm[index])
        || 0.0 <= input->halo_dlnsigma_dlnm[index]) {
      log_fatal(
        "physical 3pcf covariance: snapshot variance must be positive "
        "and its logarithmic mass slope negative");
      exit(1);
    }
  }
}

// ---------------------------------------------------------------------------
// covariance_halos_3pcf: tabulate, for every requested (redshift, mass)
// node, the halo ingredients that the connected covariance terms read:
//
//   - the variance sigma^2(M,z) of the smoothed linear density field;
//   - the halo mass function dn/dM;
//   - the linear halo bias b_1;
//   - the NFW concentration c;
//   - when nk_profile > 0, the normalized NFW transform u(k) at the
//     requested profile wavenumbers.
//
// Power input. The model's linear provider supplies P_linear(k, z=0)
// times the squared growth factor D(z)^2. That is one scale-independent
// growth law; it does not supply the separate cold matter+baryon
// spectrum that a massive-neutrino halo prescription would need.
//
// Variance. The smoothing radius R follows from M = (4 pi/3) rho_m R^3,
// and the top-hat variance is
//
//   sigma^2(M,z) = int k^2 dk P(k,z) W^2(kR) / (2 pi^2).
//
// Because R is proportional to M^(1/3), the ln M derivative of sigma^2
// is the ln R derivative times 1/3, which the quadrature evaluates with
// the factor 2/3 on W dW/dln R (the 2 from differentiating W^2).
//
// Mass function and bias. The Sheth-Tormen multiplicity f(nu) of Sheth
// and Tormen (1999), arXiv:astro-ph/9901122, with peak height
// nu = delta_c/sigma, converts the variance slope into the abundance
//
//   dn/dM = -(rho_m/M^2) f(nu) (d ln sigma^2 / d ln M)/2,
//
// and the peak-background split of the same multiplicity gives the
// linear bias b_1(nu): the response of halo abundance to a long
// background density mode.
//
// Concentration. The default follows the full-sample mean-density fit
// of Duffy et al. (2008), arXiv:0804.2486, Table 1, calibrated at
// z = 0..2 for M200m halos:
//
//   c = 10.14 (M / 2e12 Msun/h)^-0.081 (1+z)^-1.01.
//
// Its coefficients and pivot are explicit inputs, because extrapolating
// the fit or substituting another one is a physical assumption the
// caller must own. r200 is comoving and uses today's mean density.
//
// Parameters and units: see the declaration in covariance_3pcf.h.
// ---------------------------------------------------------------------------
void covariance_halos_3pcf(
  const physics_model_3pcf* model, // linear power and cosmology
  const covariance_input_3pcf* input, // k/dk, M/dM and the halo prescription
  int nz, // redshift count
  const double* redshifts, // redshifts [nz]
  int nk_profile, // profile wavenumber count
  const double* k_profile, // [nk_profile], nonnegative h/Mpc
  double* sigma2, // variance [nz,nmass]
  double* dndm, // abundance [(Mpc/h)^-3 (Msun/h)^-1]
  double* bias, // dimensionless linear halo bias
  double* concentration, // M200m concentration [nz,nmass]
  double* profile // normalized u [nz,nmass,nk_profile]
)
{
  // 2.77536627e11 is today's critical density rho_crit = 3H_0^2/(8 pi G)
  // expressed in (Msun/h)/(Mpc/h)^3; in these h-scaled units its value
  // carries no leftover factor of h. Multiplied by Omega_m it is today's
  // comoving mean matter density, the rho_m of the M200m halo definition
  // (the mass inside the radius that encloses 200 rho_m).
  if (!(model && input && input->mass && input->k && input->dk
        && redshifts && sigma2 && dndm && bias && concentration
        && (0 == nk_profile || (k_profile && profile)))) {
    log_fatal("physical 3pcf covariance: missing halo-table input or output");
    exit(1);
  }
  const double rho = critical_density_3pcf*physics_omega_m_3pcf(model);
  const int nmass = input->nmass;

  if (!(nz > 0
        && nmass > 0
        && input->nk > 0
        && nk_profile >= 0)) {
    log_fatal("physical 3pcf covariance: invalid halo-table dimensions");
    exit(1);

  }
  covariance_variance_check_3pcf(input, nz, redshifts, rho);
  const size_t halo_count = covariance_product_3pcf(nz, nmass);
  if (nk_profile > 0) {
    covariance_product_3pcf(halo_count, nk_profile);
    // Serial first build of the shared NFW table (see its definition
    // above): the profile fills of the parallel loop below only read it.
    covariance_nfw_table_3pcf();
  }
  double* power = NULL;
  if (0 == input->nhalo_z) {
    const size_t power_count = covariance_product_3pcf(nz, input->nk);
    power = calloc1d((int)power_count);

    // The quadrature path shares one linear-power row among all masses
    // at a redshift. A supplied variance snapshot skips these reads.
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int iz=0; iz<nz; iz++) {
      for (int ik=0; ik<input->nk; ik++) {
        power[(size_t)iz*input->nk + ik] =
          physics_power_3pcf(model, input->k[ik], redshifts[iz], 0);
      }
    }
  }

  // Each (redshift, mass) pair owns its variance, abundance and profile
  // row, so the collapsed loop parallelizes with no shared writes.
  //
  // PHYSICAL DERIVATION & LOGIC FLOW
  // 1. Smoothing radius from the mass: R = (3M/(4 pi rho_m))^(1/3).
  // 2. Top-hat variance and its logarithmic slope by quadrature:
  //    sigma^2 = int k^2 dk P W^2(kR)/(2 pi^2) and
  //    d sigma^2/d ln M = (2/3) int k^2 dk P W (dW/dln R)/(2 pi^2).
  // 3. Squared peak height nu^2 = delta_c^2/sigma^2, with delta_c
  //    optionally rescaled by the Omega_m(z) collapse correction.
  // 4. Sheth-Tormen multiplicity f(nu) and the mass function
  //    dn/dM = -(rho_m/M^2) f(nu) (d ln sigma^2/d ln M)/2.
  // 5. Peak-background-split bias b_1(nu) of the same multiplicity.
  // 6. Duffy concentration c(M,z) and, if requested, the truncated-NFW
  //    transform u(k) at the profile wavenumbers.
  int invalid_variance = 0;
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static) \
    reduction(|:invalid_variance)
  for (int iz=0; iz<nz; iz++) {
    for (int im=0; im<nmass; im++) {
      const size_t index = (size_t)iz*nmass + im;
      const double mass = input->mass[im];
      const double radius = cbrt(3.0*mass/(4.0*M_PI*rho));
      double variance = 0.0;
      double slope = 0.0;

      if (0 < input->nhalo_z) {
        variance = input->halo_sigma2[index];
        // The shared table differentiates ln sigma, whereas the mass
        // function below needs d sigma^2/d ln M. The factor 2*sigma^2
        // converts these definitions without a second mass derivative.
        slope = 2.0*variance*input->halo_dlnsigma_dlnm[index];
      } else {
        for (int ik=0; ik<input->nk; ik++) {
          double window;
          double derivative;
          covariance_tophat_3pcf(input->k[ik]*radius, &window, &derivative);
          const double measure = input->dk[ik]*input->k[ik]*input->k[ik]
            *power[(size_t)iz*input->nk + ik]/(2.0*M_PI*M_PI);
          variance += measure*window*window;
          slope += measure*window*derivative*(2.0/3.0);
        }
      }

      if (!(isfinite(variance)
            && variance > 0.0
            && isfinite(slope)
            && slope < 0.0)) {
        invalid_variance = 1;
        continue;
      }

      // collapse_model = 1 adds the weak Omega_m(z) dependence of the
      // spherical-collapse threshold delta_c; model 0 keeps it constant.
      double collapse = input->delta_c;
      if (1 == input->collapse_model) {
        collapse *= 1.0 + 0.0123*log10(
          physics_omega_m_z_3pcf(model, redshifts[iz]));
      }
      // peak holds the squared peak height nu^2 = delta_c^2/sigma^2, and
      // apeak holds the Sheth-Tormen rescaled a*nu^2; both variables
      // keep their short names because every formula below uses the
      // squared combination.
      const double peak = collapse*collapse/variance;
      const double apeak = input->st_a*peak;
      // Sheth-Tormen multiplicity (arXiv:astro-ph/9901122):
      //   f(nu) = A sqrt(2 a nu^2/pi) [1 + (a nu^2)^-p] exp(-a nu^2/2).
      const double multiplicity = input->st_norm*sqrt(2.0*apeak/M_PI)
        *(1.0 + pow(apeak, -input->st_p))*exp(-0.5*apeak);
      // Duffy concentration c = A (M/M_pivot)^B (1+z)^C with the
      // explicit input coefficients (see the function header).
      const double halo_concentration = input->concentration_a
        *pow(mass/input->concentration_pivot, input->concentration_b)
        *pow(1.0 + redshifts[iz], input->concentration_c);

      sigma2[index] = variance;
      dndm[index] = -rho/(mass*mass)*slope/(2.0*variance)*multiplicity;
      // Peak-background-split bias of the same multiplicity
      // (arXiv:astro-ph/9901122, with a nu^2 written as apeak):
      //   b_1 = 1 + [a nu^2 - 1 + 2p/(1 + (a nu^2)^p)] / delta_c.
      bias[index] = 1.0 + (apeak - 1.0 + 2.0*input->st_p
        /(1.0 + pow(apeak, input->st_p)))/collapse;
      concentration[index] = halo_concentration;

      // radius encloses the mean density once, r200 encloses it 200
      // times: M = (4 pi/3) 200 rho_m r200^3, so r200 = radius/200^(1/3).
      const double r200 = radius/cbrt(200.0);
      for (int ik=0; ik<nk_profile; ik++) {
        profile[index*nk_profile + ik] =
          covariance_nfw_3pcf(k_profile[ik], r200, halo_concentration);
      }
    }
  }

  if (invalid_variance) {
    log_fatal("physical 3pcf covariance: halo variance/slope "
              "is invalid; refine the k interval and rule");
    exit(1);
  }
  free(power);
}



// ============================================================================
// [SECTION] WORKSPACE, GEOMETRY KERNELS AND SHARED PREPARATION
// ============================================================================

// Workspace of one covariance call: the tables covariance_prepare_3pcf
// and covariance_halo_terms_3pcf build before the assemblers read them.
// Pointers an option does not need stay NULL from the initial memset,
// and free(NULL) is harmless in covariance_release_3pcf.
//
// Dimension shorthand in the member comments:
//
//   ns = source bins            nz = redshift nodes
//   nf = in->nfield labels      nl = in->nell Fourier nodes
//   nr = in->nr separations     ng = nl*nl*nphi Fourier triangles
//
// The physical symbols U_R, Q, K_ab, S_ab|c and B_ab|c are the ones the
// physical-covariance section head defines.
typedef struct {
  const physics_model_3pcf* model;    // borrowed matter and source model
  const covariance_input_3pcf* in;    // borrowed grids and row definitions
  int nsource;                        // source bins in the model
  int nz;                             // redshift nodes of the radial grid
  int nt;                             // source triples ns(ns+1)(ns+2)/6
  size_t ngeometry;                   // Fourier triangles ng = nl*nl*nphi
  int has_cubic;                      // 1 when any requested row is Map^3
  int nquadratic;                     // distinct quadratic kernel shapes
  int* quadratic_index;               // [nrow] shape of each row; -1 cubic
  int* quadratic_representative;      // [nrow] row defining each shape
  const double* z;                    // [nz] borrowed redshifts
  const double* chi;                  // [nz] borrowed distances, Mpc/h
  const double* dchi;                 // [nz] borrowed dchi weights, Mpc/h
  double* lens;                       // [ns,nz] weight W = chi*(1+z)*g
  int* triples;                       // [nt,3] nondecreasing source triples
  int* triple_index;                  // [ns,ns,ns] ordered -> triple index
  double* filters;                    // [nf,nl] U_R(ell) of every field
  double* closure_filters;            // [nf,ng] U_R(|q+p|) per triangle
  double* power;                      // [ns,ns,nl] Limber C(ell), no noise
  double* bispectrum;                 // [nt,ng] projected B(q,p,phi)
  double* bspec;                      // [nf,nf,ns,nl] S_ab|c(q)
  double* breal;                      // [nf,nf,nf,nr] B_ab|c(r), finite win.
  double* pair;                       // [nf,nf,nr] K_ab(r), noise included
  double* pair_zero;                  // [nf,nf] K_ab(0), coincident centers
  double* radial_measure;             // [nr] 2*pi*r*dr times pair density
  double* fourier_measure;            // [nl] ell*dell/(2*pi)
  double* window_fourier;             // [nwindow] G(q) = |w~(q)|^2/A^2
  double* geometry_window;            // [ng] G(|q+p|), finite window only
  double* quadratic;                  // [nquadratic,ng] EE part of Q
  double* quadratic_mixed;            // [nquadratic,ng] EB part of Q
  double* pair_window;                // [nf,nf,nl] windowed K * ell measure
  double* j0_radial;                  // [nr,nl] J0(ell*r), ell contiguous
  double* j0_fourier;                 // [nl,nr] J0(ell*r), r contiguous
  double* j0_window;                  // [nwindow,nr] J0(q*r), survey nodes
  double* j2_profile;                 // [nprofile,nl] J2(ell*u) shear kernel
  double* quadratic_zero;             // [nrow,nl] Q at p = q, phi = pi
  double* radial_volume;              // [nr] bare 2*pi*r*dr, no window
  double* sigma2;                     // [nz,nmass] linear variance sigma^2
  double* abundance;                  // [nz,nmass] mass function dn/dM
  double* bias;                       // [nz,nmass] linear halo bias b_1
  double* concentration;              // [nz,nmass] NFW concentration
  double* response_bias;              // [nz,nrow] R_I = int dM dn/dM b_1 H_I
} covariance_work_3pcf;


// Survey-window weight for a pair of estimator centers, normalized by
// the survey area A. The argument value is a center separation r in
// real space (fourier = 0) or a Fourier magnitude q (fourier = 1).
//
// Real space. The covariance averages over positions of two centers a
// distance r apart, both inside the survey, so the weight is the
// density of such center pairs: the area of first-center positions
// that keep both centers inside the survey, divided by A^2.
//
// Circle of radius S = sqrt(A/pi). The pair density is the overlap of
// two circles of radius S whose centers sit r apart. With x = r/(2S),
//
//   overlap area   = 2 S^2 (acos x - x sqrt(1 - x^2)),
//   returned value = (2/pi)(acos x - x sqrt(1 - x^2))/A,
//
// using A^2 = (pi S^2) A. The value vanishes for r >= 2S.
//
// Square of side L = sqrt(A). The pair density factorizes into one
// triangle overlap per axis,
//
//   (1 - |dx|/L)(1 - |dy|/L)/A,
//
// and depends on the direction of the separation. The square branch
// therefore averages the offsets (dx, dy) = (r cos phi, r sin phi) over
// the same relative-angle quadrature phi/dphi that the Fourier
// triangles use.
//
// Fourier space. G(q) = |w~(q)|^2/A^2, with w~ the window transform.
//
//   - Circle: the squared Airy amplitude [2 J1(qS)/(qS)]^2, with J1
//     the Bessel function of order one.
//   - Square: one squared sinc factor per axis, again averaged over the
//     orientation quadrature.
//
// Callers apply the large-area approximation themselves when they want
// it; the long-mode variance always keeps the finite survey shape the
// input declares, through this function.
//
// Parameters:
//   in      - window shape (circle/square), area and phi quadrature
//   value   - center separation r, or Fourier magnitude q
//   fourier - 0 returns the pair density; 1 returns G(q)
static inline double covariance_window_3pcf(
  const covariance_input_3pcf* in, // window shape, area and phi quadrature
  double value, // center separation r, or Fourier magnitude q
  int fourier // 0 returns the pair density; 1 returns G(q)
)
{
  if (1 == in->center_window) {
    const double radius = sqrt(in->area/M_PI);
    if (fourier) {
      const double window_argument_x = value*radius;
      const double amplitude = 0.0 == window_argument_x ? 1.0
        : 2.0*gsl_sf_bessel_J1(window_argument_x)/window_argument_x;
      return amplitude*amplitude;
    }
    const double window_argument_x = value/(2.0*radius);
    if (window_argument_x >= 1.0) {
      return 0.0;
    }
    return (2.0/M_PI)*(acos(window_argument_x) - window_argument_x*sqrt(1.0 -
      window_argument_x*window_argument_x))/in->area;
  }

  const double side = sqrt(in->area);
  double sum = 0.0;
  for (int angle=0; angle<in->nphi; angle++) {
    const double window_argument_x = value*cos(in->phi[angle]);
    const double window_argument_y = value*sin(in->phi[angle]);
    double factor;
    if (fourier) {
      const double half_side_x = 0.5*side*window_argument_x;
      const double half_side_y = 0.5*side*window_argument_y;
      const double sx = 0.0 == half_side_x ? 1.0 : sin(half_side_x)/half_side_x;
      const double sy = 0.0 == half_side_y ? 1.0 : sin(half_side_y)/half_side_y;
      factor = sx*sx*sy*sy;
    } else {
      factor = fmax(0.0, 1.0 - fabs(window_argument_x)/side)
        *fmax(0.0, 1.0 - fabs(window_argument_y)/side)/in->area;
    }
    sum += in->dphi[angle]*(0.5*M_1_PI)*factor;
  }

  return sum;
}


// Flattened index of the Fourier triangle (q, p, phi) in the [nl,nl,nphi]
// geometry tables: the angle runs fastest, then the second magnitude p.
static inline size_t covariance_geometry_3pcf(
  const covariance_input_3pcf* in, // supplies the nell and nphi extents
  int first_multipole, // first Fourier-magnitude node, in [0,nell)
  int second_multipole, // second Fourier-magnitude node, in [0,nell)
  int angle // relative-angle node, in [0,nphi)
)
{
  return ((size_t)first_multipole*in->nell + second_multipole)*in->nphi + angle;
}


// |q+p|: the magnitude of the closure side that completes the Fourier
// triangle built from magnitudes q and p with relative angle phi. In
// floating point sin(pi) is not exactly zero, so the exactly specified
// antiparallel equal-length case (q == p with phi == pi) is recognized
// first and returns an exact zero. Only that one exact input maps to
// zero; no neighborhood of nearly degenerate physical triangles is
// removed.
static inline double covariance_closure_3pcf(
  double first_magnitude, // first Fourier magnitude
  double second_magnitude, // second Fourier magnitude
  double phi // relative angle between the two vectors, radians
)
{
  if (first_magnitude == second_magnitude && M_PI == phi) {
    return 0.0;
  }
  return hypot(first_magnitude + second_magnitude*cos(phi), second_magnitude
    *sin(phi));
}


// Flattened index of S_ab|c(q) in the [nf,nf,ns,nl] bspec table: fields
// a and b carry the attached filters, source is the separated leg c.
static inline size_t covariance_bspec_3pcf(
  const covariance_work_3pcf* work, // supplies the nfield, ns and nell extents
  int first_field, // field label of the first attached filter
  int second_field, // field label of the second attached filter
  int source, // source bin of the separated leg c
  int ell // Fourier-magnitude node q, in [0,nell)
)
{
  const covariance_input_3pcf* in = work->in;
  return (((size_t)first_field*in->nfield + second_field)
    *work->nsource + source)
    *in->nell + ell;
}


// Flattened index of B_ab|c(r) in the [nf,nf,nf,nr] breal table; here
// the separated leg c is a field, because its filter is attached too.
static inline size_t covariance_breal_3pcf(
  const covariance_input_3pcf* in, // supplies the nfield and nr extents
  int first_field, // field label of the first attached filter
  int second_field, // field label of the second attached filter
  int separated_field, // field label of the separated leg
  int radius // center-separation node r, in [0,nr)
)
{
  return (((size_t)first_field*in->nfield + second_field)*in->nfield +
    separated_field)*in->nr + radius;
}


// One source-pair spectrum at Fourier node ell, white shape noise
// included. mode = 0 returns the E-mode spectrum C^ab(ell) + N^ab: the
// lensing signal is pure E, so the E spectrum carries signal plus
// noise. mode = 1 returns the B-mode spectrum, which is the noise N^ab
// alone, because the pure-lensing field model produces no B-mode
// signal.
static inline double covariance_power_value_3pcf(
  const covariance_work_3pcf* work, // prepared Limber spectra and shape noise
  int first_source, // first source bin
  int second_source, // second source bin
  int ell, // Fourier node, in [0,nell)
  int mode // 0 E-mode spectrum plus noise; 1 B-mode (noise)
)
{
  const size_t pair = (size_t)first_source*work->nsource + second_source;
  const double noise = work->in->noise[pair];
  return 0 == mode ? work->power[pair*work->in->nell + ell] + noise : noise;
}


// Q(p,q,phi) of one quadratic row: the weight its estimator gives a
// pair of shear Fourier modes with magnitudes p and q and relative
// angle phi (the code calls it angle below).
//
// A Map^2 row multiplies its two aperture filters, U_R1(p) U_R2(q),
// and mixes no E and B. An xi row averages the product of two shears
// measured at x - theta/2 and x + theta/2 around the center x; in
// Fourier space the two modes then meet at half their difference
// vector, and integrating the estimator over orientations turns that
// offset into J0(|p-q| theta/2) for xi+ and J4 for xi-, averaged over
// the row's separation bin with the row's own weights.
//
// E/B outputs. A pure E-mode Fourier shear carries the phase
// exp(2i phi_k) of its wavevector, and a B-mode shear carries an extra
// factor i. The real part of the product of the two shear phases gives
// a cosine factor when both modes have the same parity and a sine
// factor when one is E and one is B:
//
//   - *ee multiplies two E spectra (or two B spectra) in the Gaussian
//     assembler;
//   - *eb multiplies one E with one B spectrum.
//
// At antiparallel vectors q = -p the sine factor vanishes, the mixed
// kernel is zero, and *ee reduces to the usual binned J0/J4 kernel.
//
// Parameters:
//   in    - row definitions, field radii and separation bins
//   row   - the quadratic row (Map^2 or xi)
//   first_magnitude, second_magnitude - Fourier magnitudes of the legs
//   angle - relative angle phi between the two Fourier vectors
//   ee    - out: kernel for equal-parity (EE or BB) spectra
//   eb    - out: kernel for mixed E*B spectra
static inline void covariance_quadratic_3pcf(
  const covariance_input_3pcf* in, // rows, field radii and separation bins
  int row, // the quadratic row (Map^2 or xi)
  double first_magnitude, // Fourier magnitude of the row's first leg
  double second_magnitude, // Fourier magnitude of the row's second leg
  double angle, // relative angle phi between the two vectors
  double* ee, // out: kernel for equal-parity (EE or BB) spectra
  double* eb // out: kernel for mixed E*B spectra
)
{
  const int kind = in->row_kind[row];
  const int* fields = in->row_fields + (size_t)row*3;

  if (0 == kind) {
    *ee = covariance_filter_3pcf(first_magnitude, in->field_radius[fields[0]])
      *covariance_filter_3pcf(second_magnitude, in->field_radius[fields[1]]);
    *eb = 0.0;
    return;
  }

  const double dx = first_magnitude - second_magnitude*cos(angle);
  const double dy = -second_magnitude*sin(angle);
  const double separation_wave = 0.5*hypot(dx, dy);
  double bessel = 0.0;
  const int order = 2 == kind ? 0 : 4;
  for (int node=0; node<in->ntheta; node++) {
    const size_t index = (size_t)row*in->ntheta + node;
    bessel += in->theta_weight[index]
      *gsl_sf_bessel_Jn(order, separation_wave*in->theta[index]);
  }

  if (2 == kind) {
    *ee = cos(2.0*angle)*bessel;
    *eb = -sin(2.0*angle)*bessel;
  } else {
    const double phase = 2.0*angle - 4.0*atan2(dy, dx);
    *ee = cos(phase)*bessel;
    *eb = -sin(phase)*bessel;
  }
}


// Decide whether two quadratic rows share one kernel shape. The kernel
// is pure Fourier geometry, so source-bin labels play no part. Two xi
// rows share a kernel only when their kind, separation nodes and
// weights agree exactly. Two Map^2 rows compare their radii in leg
// order, because an unequal-radius Q(p,q) changes when its Fourier
// legs are exchanged, even though the full estimator commutes.
// Returns 1 when the rows share one kernel shape, 0 otherwise.
static int covariance_quadratic_equal_3pcf(
  const covariance_input_3pcf* in, // row definitions and field radii
  int first,                     // first quadratic row
  int second                     // candidate representative row
)
{
  if (in->row_kind[first] != in->row_kind[second]) {
    return 0;
  }

  if (0 == in->row_kind[first]) {
    for (int leg=0; leg<2; leg++) {
      const int first_entry = in->row_fields[(size_t)first*3 + leg];
      const int second_entry = in->row_fields[(size_t)second*3 + leg];
      if (in->field_radius[first_entry] != in->field_radius[second_entry]) {
        return 0;
      }
    }
  } else {
    for (int angle_node=0; angle_node<in->ntheta; angle_node++) {
      const size_t first_entry = (size_t)first*in->ntheta + angle_node;
      const size_t second_entry = (size_t)second*in->ntheta + angle_node;
      if (in->theta[first_entry] != in->theta[second_entry]
        || in->theta_weight[first_entry] != in->theta_weight[second_entry]) {
        return 0;
      }
    }
  }

  return 1;
}


// PHYSICAL DERIVATION & LOGIC FLOW
// W_s(chi) = chi(1+z)g_s(chi) weights each source field.
// Shared source triples and Fourier triangles let later projections reuse
// one physical matter spectrum or bispectrum across estimator rows.
static void covariance_prepare_geometry_3pcf(
  covariance_work_3pcf* work, // output geometry and filter tables
  const double* lens         // model lensing efficiency [source, z]
)
{
  const covariance_input_3pcf* in = work->in;
  const int nsource = work->nsource;
  const int nz = work->nz;
  const int nfield = in->nfield;
  const int nmultipole = in->nell;
  const int nradial = in->nr;
  const size_t source_pairs = covariance_product_3pcf(nsource, nsource);
  const size_t field_pairs = covariance_product_3pcf(nfield, nfield);
  const size_t source_triples = covariance_product_3pcf(
    covariance_product_3pcf(nsource, (size_t)nsource + 1), (size_t)nsource +
      2)/6;

  if (!(source_triples <= INT_MAX)) {
    log_fatal("physical 3pcf covariance: source-triplet count exceeds the "
      "integer index range");
    exit(1);
  }

  work->nt = (int)source_triples;
  for (int row=0; row<in->nrow; row++) {
    work->has_cubic = work->has_cubic || 1 == in->row_kind[row];
  }
  if (work->has_cubic || !in->large_area) {
    work->ngeometry = covariance_product_3pcf(
      covariance_product_3pcf(nmultipole, nmultipole), in->nphi);
  }
  const size_t ngeometry = work->ngeometry; // Fourier triangles (q, p, phi)

  work->lens = calloc1d((int)covariance_product_3pcf(nsource, nz));
  work->triples = malloc1d_int((int)covariance_product_3pcf(work->nt, 3));
  memset(work->triples, 0, sizeof(int)*(size_t)work->nt*3);
  work->triple_index = malloc1d_int(
    (int)covariance_product_3pcf(source_pairs, nsource));
  memset(work->triple_index, 0, sizeof(int)*source_pairs*nsource);
  work->filters = calloc1d((int)covariance_product_3pcf(nfield, nmultipole));
  work->power = calloc1d((int)covariance_product_3pcf(source_pairs,
    nmultipole));

  // A purely quadratic request involves no bispectrum, no S table and
  // no three-field correlation. Such a request keeps its Gaussian and
  // connected halo terms but skips every matter-triangle and
  // aperture-partition table, which would otherwise dominate memory.
  if (work->has_cubic) {
    work->closure_filters = calloc1d((int)covariance_product_3pcf(nfield,
      ngeometry));
    work->bispectrum = calloc1d((int)covariance_product_3pcf(work->nt,
      ngeometry));
    work->bspec = calloc1d((int)covariance_product_3pcf(field_pairs,
      covariance_product_3pcf(nsource, nmultipole)));
    if (!in->large_area) {
      work->breal = calloc1d((int)covariance_product_3pcf(field_pairs,
        covariance_product_3pcf(nfield, nradial)));
    }
    work->pair = calloc1d((int)covariance_product_3pcf(field_pairs, nradial));
    work->pair_zero = calloc1d((int)field_pairs);
    work->pair_window = calloc1d((int)covariance_product_3pcf(field_pairs,
      nmultipole));
  }
  work->radial_measure = calloc1d(nradial);
  work->fourier_measure = calloc1d(nmultipole);
  work->window_fourier = calloc1d(in->nwindow);

  // The large-area limit needs the quadratic kernel only at opposite
  // equal Fourier vectors, so the small [nrow, nl] quadratic_zero table
  // below suffices for it. The full [shape, ng] kernel tables here are
  // built only for a finite window, where every triangle contributes.
  work->quadratic_index = malloc1d_int(in->nrow);
  memset(work->quadratic_index, 0, sizeof(int)*(size_t)in->nrow);
  work->quadratic_representative = malloc1d_int(in->nrow);
  memset(work->quadratic_representative, 0, sizeof(int)*(size_t)in->nrow);
  for (int row=0; row<in->nrow; row++) {
    work->quadratic_index[row] = -1;
    if (1 == in->row_kind[row]) {
      continue;
    }
    int shape = 0;
    while (shape < work->nquadratic
      && !covariance_quadratic_equal_3pcf(in, row,
        work->quadratic_representative[shape])) {
      shape++;
    }
    if (shape == work->nquadratic) {
      work->quadratic_representative[work->nquadratic++] = row;
    }
    work->quadratic_index[row] = shape;
  }
  if (!in->large_area) {
    work->geometry_window = calloc1d((int)ngeometry);
    if (work->nquadratic > 0) {
      const size_t quadratic_count = covariance_product_3pcf(
        work->nquadratic, ngeometry);
      work->quadratic = calloc1d((int)quadratic_count);
      work->quadratic_mixed = calloc1d((int)quadratic_count);
    }
  }

  const size_t radial_fourier = covariance_product_3pcf(nradial, nmultipole);
  if (work->has_cubic || !in->large_area) {
    work->j0_radial = calloc1d((int)radial_fourier);
    work->j0_fourier = calloc1d((int)radial_fourier);
  }
  if (!in->large_area) {
    work->j0_window = calloc1d((int)covariance_product_3pcf(in->nwindow,
      nradial));
    work->j2_profile = calloc1d((int)covariance_product_3pcf(in->nprofile,
      nmultipole));
  }
  work->quadratic_zero = calloc1d((int)covariance_product_3pcf(in->nrow,
    nmultipole));
  work->radial_volume = calloc1d(nradial);

  // The Bessel factors depend on geometry alone, not on halo mass or
  // cosmology, so one pass tabulates them for the whole call. J0 is
  // stored in both index orders so every later transform reads
  // contiguous nodes; duplicating this small matrix is cheaper than a
  // strided read in either direction.
  for (int radial_node=0; radial_node<nradial; radial_node++) {
    work->radial_volume[radial_node] = 2.0*M_PI*in->radius[radial_node]
      *in->dr[radial_node];
    if (work->has_cubic || !in->large_area) {
      for (int multipole=0; multipole<nmultipole; multipole++) {
        const double value = gsl_sf_bessel_J0(in->ell[multipole]
          *in->radius[radial_node]);
        work->j0_radial[(size_t)radial_node*nmultipole + multipole] = value;
        work->j0_fourier[(size_t)multipole*nradial + radial_node] = value;
      }
    }
    if (!in->large_area) {
      for (int quadrature_node=0; quadrature_node<in->nwindow;
        quadrature_node++) {
        work->j0_window[(size_t)quadrature_node*nradial + radial_node] =
          gsl_sf_bessel_J0(in->window_ell[quadrature_node]
            *in->radius[radial_node]);
      }
    }
  }
  if (!in->large_area) {
    for (int radial_node=0; radial_node<in->nprofile; radial_node++) {
      for (int multipole=0; multipole<nmultipole; multipole++) {
        work->j2_profile[(size_t)radial_node*nmultipole + multipole] =
          gsl_sf_bessel_Jn(2, in->ell[multipole]
            *in->profile_radius[radial_node]);
      }
    }
  }

  // Quadratic kernels at antiparallel equal vectors: the large-area
  // limit and the zero-mode halo response only ever need Q(l, l, pi),
  // where the mixed E/B kernel vanishes identically.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int shape=0; shape<work->nquadratic; shape++) {
    const int row = work->quadratic_representative[shape];
    for (int multipole=0; multipole<nmultipole; multipole++) {
      double unused;
      covariance_quadratic_3pcf(in, row, in->ell[multipole],
        in->ell[multipole], M_PI,
        work->quadratic_zero + (size_t)row*nmultipole + multipole, &unused);
    }
  }
  // Rows of the same shape differ only in their source bins.
  for (int row=0; row<in->nrow; row++) {
    if (1 == in->row_kind[row]) {
      continue;
    }
    const int shared = work->quadratic_representative[
      work->quadratic_index[row]];
    if (shared != row) {
      memcpy(work->quadratic_zero + (size_t)row*nmultipole,
        work->quadratic_zero + (size_t)shared*nmultipole,
        sizeof(double)*nmultipole);
    }
  }

  // The model's g already contains the lensing prefactor, so the full
  // physical convergence weight is W = chi*(1 + z)*g, in h/Mpc.
  for (int source=0; source<nsource; source++) {
    for (int iz=0; iz<nz; iz++) {
      work->lens[(size_t)source*nz + iz] = work->chi[iz]
        *(1.0 + work->z[iz])*lens[(size_t)source*nz + iz];
    }
  }

  int count = 0;
  for (int first_source=0; first_source<nsource; first_source++) {
    for (int second_source=first_source;
      second_source<nsource; second_source++) {
      for (int third_source=second_source;
        third_source<nsource; third_source++) {
        work->triples[(size_t)3*count] = first_source;
        work->triples[(size_t)3*count + 1] = second_source;
        work->triples[(size_t)3*count + 2] = third_source;
        count++;
      }
    }
  }

  // The scalar matter projection depends only on the multiset of source
  // labels, not on their order. This map stores all six orderings of
  // each triple, so an ordered lookup lands on the shared unordered
  // entry; field radii are not involved here.
  for (int index=0; index<work->nt; index++) {
    const int* sources = work->triples + (size_t)3*index;
    const int orders[6][3] = {{0,1,2},{0,2,1},{1,0,2},
      {1,2,0},{2,0,1},{2,1,0}};
    for (int order=0; order<6; order++) {
      work->triple_index[((size_t)sources[orders[order][0]]*nsource
        + sources[orders[order][1]])*nsource + sources[orders[order][2]]] =
          index;
    }
  }

  for (int field=0; field<nfield; field++) {
    if (!(in->field_source[field] >= 0
          && in->field_source[field] < nsource)) {
      log_fatal("physical 3pcf covariance: field source index out of range");
      exit(1);
    }
    for (int multipole=0; multipole<nmultipole; multipole++) {
      work->filters[(size_t)field*nmultipole + multipole] =
        covariance_filter_3pcf(in->ell[multipole], in->field_radius[field]);
    }
  }

  for (int radial_node=0; radial_node<nradial; radial_node++) {
    const double window = in->large_area ? 1.0/in->area
      : covariance_window_3pcf(in, in->radius[radial_node], 0);
    work->radial_measure[radial_node] = 2.0*M_PI*in->radius[radial_node]
      *in->dr[radial_node]*window;
  }

  for (int multipole=0; multipole<nmultipole; multipole++) {
    work->fourier_measure[multipole] = in->ell[multipole]*in->dell[multipole]
      *(0.5*M_1_PI);
  }

  for (int quadrature_node=0; quadrature_node<in->nwindow; quadrature_node++) {
    work->window_fourier[quadrature_node] =
      covariance_window_3pcf(in, in->window_ell[quadrature_node], 1);
  }

  // Fill the per-triangle tables: each geometry node fixes the closure
  // side |q+p|, and one worker owns one node, filling every field's
  // closure filter and, for a finite window, the window value and the
  // kernel of every quadratic shape there.
  //
  // The zero-closure node (the antiparallel equal-length triangle) is
  // harmless here and handled downstream:
  //
  //   - the bispectrum loop skips it through its closure > 0 guard;
  //   - a compensated aperture filter stores U(0) = 0 at it;
  //   - an unfiltered leg (radius 0) stores 1.
  if (work->has_cubic || !in->large_area) {
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (size_t geometry_index=0; geometry_index<ngeometry; geometry_index++) {
      const int angle = geometry_index%in->nphi;
      const int second_multipole = (geometry_index/in->nphi)%nmultipole;
      const int first_multipole = geometry_index/((size_t)in->nphi*nmultipole);
      const double closure = covariance_closure_3pcf(in->ell[first_multipole],
        in->ell[second_multipole],
        in->phi[angle]);
      if (work->has_cubic) {
        for (int field=0; field<nfield; field++) {
          work->closure_filters[(size_t)field*ngeometry + geometry_index] =
            covariance_filter_3pcf(closure, in->field_radius[field]);
        }
      }
      if (!in->large_area) {
        work->geometry_window[geometry_index] = covariance_window_3pcf(in,
          closure, 1);
        for (int shape=0; shape<work->nquadratic; shape++) {
          const int row = work->quadratic_representative[shape];
          covariance_quadratic_3pcf(in, row, in->ell[first_multipole],
            in->ell[second_multipole],
            in->phi[angle], work->quadratic + (size_t)shape*ngeometry +
              geometry_index,
            work->quadratic_mixed + (size_t)shape*ngeometry + geometry_index);
        }
      }
    }
  }
}


// PHYSICAL DERIVATION & LOGIC FLOW
// C_ab(ell) integrates W_a W_b P(ell/chi,z)/chi^2 along one line of sight.
// Cache P by (z, ell), then attach each ordered source pair in quadrature
// order; each C is a complete integral before any covariance product.
static void covariance_prepare_power_3pcf(
  covariance_work_3pcf* work // output projected power [source,source,ell]
)
{
  const covariance_input_3pcf* in = work->in;
  const int nsource = work->nsource;
  const int nz = work->nz;
  const int nmultipole = in->nell;
  // Limber projection of the convergence spectra: at multipole ell the
  // line-of-sight integral collapses to
  //   C^ab(ell) = int dchi W_a(chi) W_b(chi) P(ell/chi, z) / chi^2.
  // The power factor does not depend on the source bins, so the first
  // loop tabulates it once per (z, ell) node; mode 2 asks the provider
  // for the nonlinear matter power at redshift z, the spectrum the
  // lensing two-point signal physically measures.
  double* power_z = calloc1d((int)covariance_product_3pcf(nz, nmultipole));

  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int iz=0; iz<nz; iz++) {
    for (int multipole=0; multipole<nmultipole; multipole++) {
      if (work->chi[iz] > 0.0) {
        power_z[(size_t)iz*nmultipole + multipole] =
          physics_power_3pcf(work->model,
          in->ell[multipole]/work->chi[iz], work->z[iz], 2);
      }
    }
  }

  // Contract the shared power column with each ordered pair of lensing
  // kernels. One worker owns one (a, b) pair at one multipole, and the
  // inner redshift sum keeps the quadrature's input order.
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int first_source=0; first_source<nsource; first_source++) {
    for (int second_source=0; second_source<nsource; second_source++) {
      for (int multipole=0; multipole<nmultipole; multipole++) {
        double value = 0.0;
        for (int iz=0; iz<nz; iz++) {
          if (work->chi[iz] > 0.0) {
            value += work->dchi[iz]*work->lens[(size_t)first_source*nz + iz]
              *work->lens[(size_t)second_source*nz + iz]
              *power_z[(size_t)iz*nmultipole + multipole]
              /(work->chi[iz]*work->chi[iz]);
          }
        }
        work->power[((size_t)first_source*nsource + second_source)*nmultipole
          + multipole] = value;
      }
    }
  }
  free(power_z);
}


// PHYSICAL DERIVATION & LOGIC FLOW
// B_abc(q,p,phi) integrates W_a W_b W_c B_m/chi^4 for each source triple.
// The matter factor is shared at each (z, triangle); separate source
// weights are then contracted without changing the radial sum order.
static void covariance_prepare_bispectrum_3pcf(
  covariance_work_3pcf* work // output projected B [triple,geometry]
)
{
  const covariance_input_3pcf* in = work->in;
  const int nz = work->nz;
  const int nmultipole = in->nell;
  const size_t ngeometry = work->ngeometry;
  int nworker = 1;
  #ifdef _OPENMP
  nworker = omp_get_max_threads();
  #endif

  // Give each worker its own slice of scratch for the dchi column, with
  // a cache-line-sized gap between slices: two workers then never write
  // the same cache line, even when calloc's base address is not
  // cache-line aligned. Workers never allocate scratch of their own.
  const size_t bstride = ((size_t)nz + 7)/8*8 + 8;
  double* local_b = calloc1d((int)covariance_product_3pcf(nworker, bstride));

  // Project the matter bispectrum to the convergence bispectrum
  //   B^abc(q,p,phi) = int dchi W_a W_b W_c B_m(q/chi, p/chi, |q+p|/chi)
  //                    / chi^4
  // for every source triple. The matter bispectrum is the expensive
  // factor and does not depend on the sources, so each worker owns one
  // triangle geometry, evaluates the dchi column of B_m once, and then
  // contracts that cached column with every triple's three lensing
  // kernels.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (size_t geometry_index=0; geometry_index<ngeometry; geometry_index++) {
    int worker = 0;
    #ifdef _OPENMP
    worker = omp_get_thread_num();
    #endif
    double* bz = local_b + (size_t)worker*bstride;
    const int angle = geometry_index%in->nphi;
    const int second_multipole = (geometry_index/in->nphi)%nmultipole;
    const int first_multipole = geometry_index/((size_t)in->nphi*nmultipole);
    const double closure = covariance_closure_3pcf(in->ell[first_multipole],
      in->ell[second_multipole],
      in->phi[angle]);

    for (int iz=0; iz<nz; iz++) {
      bz[iz] = 0.0;
      if (work->chi[iz] > 0.0 && closure > 0.0) {
        const double chi = work->chi[iz];
        bz[iz] = work->dchi[iz]/(chi*chi*chi*chi)
          *physics_matter_3pcf(work->model, in->ell[first_multipole]/chi,
            in->ell[second_multipole]/chi, closure/chi, work->z[iz], 0,
            in->baryon_strength);
      }
    }

    for (int triple_index=0; triple_index<work->nt; triple_index++) {
      const int* sources = work->triples + (size_t)3*triple_index;
      double value = 0.0;
      for (int iz=0; iz<nz; iz++) {
        value += bz[iz]*work->lens[(size_t)sources[0]*nz + iz]
          *work->lens[(size_t)sources[1]*nz + iz]
          *work->lens[(size_t)sources[2]*nz + iz];
      }
      work->bispectrum[(size_t)triple_index*ngeometry + geometry_index] = value;
    }
  }

  free(local_b);
}


// Build every geometric and spectral table the assemblers read: the
// source projection weights, the aperture filters and quadratic
// kernels, the Limber spectra, and, when a cubic row is requested, the
// shared bispectrum tables.
//
// The physical matter bispectrum is evaluated once per (z, q, p, phi)
// node, before any source weight is attached. Each projected spectrum
// and bispectrum gets its own full Limber integral: the product terms
// never share a line-of-sight distance between their two factors.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Prepare one geometric basis, project P and B separately through
// Limber integrals, then form the spatial tables shared by covariance
// partitions. A quadratic-only request stops after the P projection.
static void covariance_prepare_3pcf(
  covariance_work_3pcf* work // holds the input; receives every table
)
{
  const covariance_input_3pcf* in = work->in;
  const double* lens;
  const double* shape;
  physics_radial_3pcf(work->model, &work->nsource, &work->nz, &work->z,
    &work->chi, &work->dchi, &lens, &shape);
  covariance_variance_check_3pcf(in, work->nz, work->z,
    critical_density_3pcf*physics_omega_m_3pcf(work->model));

  const int nsource = work->nsource;   // source bins
  const int nfield = in->nfield; // field labels
  const int nmultipole = in->nell;   // Fourier nodes
  const int nradial = in->nr;     // center-separation nodes

  covariance_prepare_geometry_3pcf(work, lens);
  const size_t field_pairs = covariance_product_3pcf(nfield, nfield);
  const size_t ngeometry = work->ngeometry;

  covariance_prepare_power_3pcf(work);


  if (!work->has_cubic) {
    return;
  }

  // Mark the ordered field pairs (a, b) that the S_ab|c table must
  // hold. S_ab|c is read only when a and b are the two unpaired legs of
  // a requested cubic row: the row's mean, its BB covariance and its
  // P*B covariance all draw on these same three leg choices, in their
  // exact ordered form. The separated source c still spans every source
  // bin, because the quadratic rows of a joint covariance can bring in
  // bins that no cubic row carries.
  int* bspec_pair_needed = malloc1d_int((int)field_pairs);
  memset(bspec_pair_needed, 0, sizeof(int)*field_pairs);

  for (int row=0; row<in->nrow; row++) {
    if (1 != in->row_kind[row]) {
      continue;
    }
    const int* fields = in->row_fields + (size_t)row*3;
    for (int leg_choice=0; leg_choice<3; leg_choice++) {
      const int first_label = fields[(leg_choice + 1)%3];
      const int second_label = fields[(leg_choice + 2)%3];
      bspec_pair_needed[(size_t)first_label*nfield + second_label] = 1;
    }
  }

  covariance_prepare_bispectrum_3pcf(work);

  // Contract the bispectrum into S_ab|c(q). S carries the two
  // coincident aperture filters and the bispectrum, but not the
  // separated leg's filter; its measure is p dp dphi/(2*pi)^2.
  // Averaging the (a, b) and (b, a) orders restores, at finite
  // quadrature spacing, the exact commutation of two fields measured at
  // the same center.
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int first_label=0; first_label<nfield; first_label++) {
    for (int second_label=0; second_label<nfield; second_label++) {
      if (!bspec_pair_needed[(size_t)first_label*nfield + second_label]) {
        continue;
      }
      const int sa = in->field_source[first_label];
      const int sb = in->field_source[second_label];
      for (int third_label=0; third_label<nsource; third_label++) {
        const int triple_index = work->triple_index[((size_t)sa*nsource + sb)
          *nsource + third_label];
        for (int first_multipole=0; first_multipole<nmultipole;
          first_multipole++) {
          double value = 0.0;
          for (int leg_choice=0; leg_choice<nmultipole; leg_choice++) {
            const size_t geometry_index = covariance_geometry_3pcf(in,
              first_multipole, leg_choice, 0);
            const double* bvalues = work->bispectrum + (size_t)triple_index
              *ngeometry + geometry_index;
            const double ab = work->filters[(size_t)first_label*nmultipole +
              leg_choice]
              *covariance_dot_3pcf(in->nphi, in->dphi, bvalues,
                work->closure_filters + (size_t)second_label*ngeometry +
                  geometry_index);
            const double ba = work->filters[(size_t)second_label*nmultipole +
              leg_choice]
              *covariance_dot_3pcf(in->nphi, in->dphi, bvalues,
                work->closure_filters + (size_t)first_label*ngeometry +
                  geometry_index);
            value += 0.5*(ab + ba)*in->ell[leg_choice]*in->dell[leg_choice]
              *(0.5*M_1_PI)*(0.5*M_1_PI);
          }
          work->bspec[covariance_bspec_3pcf(work, first_label, second_label,
            third_label, first_multipole)] = value;
        }
      }
    }
  }

  // Build the real-space tables K_ab(r), K_ab(0), the windowed K
  // transform, and B_ab|c(r): the building blocks that the positional
  // partitions of the assemblers reuse. One worker owns one ordered
  // field pair, so the collapsed loop has no shared writes.
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int first_label=0; first_label<nfield; first_label++) {
    for (int second_label=0; second_label<nfield; second_label++) {
      const size_t pair = (size_t)first_label*nfield + second_label;
      const int sa = in->field_source[first_label];
      const int sb = in->field_source[second_label];

      double zero = 0.0;
      for (int multipole=0; multipole<nmultipole; multipole++) {
        zero += work->fourier_measure[multipole]
          *work->filters[(size_t)first_label*nmultipole + multipole]
          *work->filters[(size_t)second_label*nmultipole + multipole]
          *covariance_power_value_3pcf(work, sa, sb, multipole, 0);
      }
      work->pair_zero[pair] = zero;

      for (int radial_node=0; radial_node<nradial; radial_node++) {
        double value = 0.0;
        for (int multipole=0; multipole<nmultipole; multipole++) {
          value += work->fourier_measure[multipole]
            *work->filters[(size_t)first_label*nmultipole + multipole]
            *work->filters[(size_t)second_label*nmultipole + multipole]
            *covariance_power_value_3pcf(work, sa, sb, multipole, 0)
            *work->j0_radial[(size_t)radial_node*nmultipole + multipole];
        }
        work->pair[pair*nradial + radial_node] = value;
      }

      // Windowed K transform for the P*T partitions: a finite window
      // transforms K_ab(r) back to Fourier space with the center-pair
      // density attached, while the large-area limit reduces the same
      // object to the filtered spectrum divided by the area. The ell
      // measure is folded in here so the P*T contraction later is a
      // plain dot product.
      for (int multipole=0; multipole<nmultipole; multipole++) {
        double value = 0.0;
        if (in->large_area) {
          value = work->filters[(size_t)first_label*nmultipole + multipole]
            *work->filters[(size_t)second_label*nmultipole + multipole]
            *covariance_power_value_3pcf(work, sa, sb, multipole, 0)/in->area;
        } else {
          for (int radial_node=0; radial_node<nradial; radial_node++) {
            value += work->radial_measure[radial_node]*work->pair[pair
              *nradial + radial_node]
              *work->j0_radial[(size_t)radial_node*nmultipole + multipole];
          }
        }
        work->pair_window[pair*nmultipole + multipole] = value
          *work->fourier_measure[multipole];
      }

      // Only the finite-window BB term reads B_ab|c(r); the large-area
      // BB expression contracts S_ab|c(ell) directly, so no real-space
      // B table enters that branch. The first two fields of B use the
      // same ordered cubic-pair list as S. The K tables above stay
      // available to every Gaussian and P*T pair.
      if (!in->large_area && bspec_pair_needed[pair]) {
        for (int third_label=0; third_label<nfield; third_label++) {
          const int sc = in->field_source[third_label];
          for (int radial_node=0; radial_node<nradial; radial_node++) {
            double value = 0.0;
            for (int multipole=0; multipole<nmultipole; multipole++) {
              value += work->fourier_measure[multipole]
                *work->filters[(size_t)third_label*nmultipole + multipole]
                *work->bspec[covariance_bspec_3pcf(work, first_label,
                  second_label, sc, multipole)]
                *work->j0_radial[(size_t)radial_node*nmultipole + multipole];
            }
            work->breal[covariance_breal_3pcf(in, first_label, second_label,
              third_label, radial_node)] = value;
          }
        }
      }
    }
  }

  free(bspec_pair_needed);
}



// ============================================================================
// [SECTION] HALO SHEAR-PROFILE INTERPOLATION PLAN
// ============================================================================

// Index of an unordered pair of aperture radii in an upper triangle.
// A halo's projected shape depends on the aperture radius, the halo
// mass and the distance; the source bin enters only through the
// multiplicative lensing weight W, which stays outside the halo
// transforms. Profile products therefore depend on radius pairs alone,
// and the unordered pair (a, b) is stored once. This identity holds for
// the scalar lensing halo model implemented here.
static inline size_t covariance_radius_pair_3pcf(
  int nradius, // number of aperture radii
  int first_radius, // first radius index, in [0,nradius)
  int second_radius // second radius index, in [0,nradius); order is irrelevant
)
{
  const int low = first_radius < second_radius ? first_radius : second_radius;
  const int high = first_radius < second_radius ? second_radius : first_radius;
  // Rows 0..low-1 of the triangle hold n, n-1, ... entries, which sum
  // to low*(2n - low + 1)/2; high - low is the offset inside row `low`.
  return (size_t)low*(2*(size_t)nradius - low + 1)/2 + high - low;
}


// Geometry of the halo shear lookup, owned by one covariance call. A
// natural cubic spline of the shear profile is prepared on the
// coordinate x = log(1 + r/r_scale), which includes r = 0, and then
// sampled onto a uniform grid in x.
//
// Every displaced xi endpoint stores its fine-grid cell and fractional
// position before the halo loop starts, so the repeated per-halo reads
// need neither a binary search nor a logarithm. This follows the
// preparation / linear-read separation used in cosmo2D.c; the input
// quadrature may be nonuniform.
//
// The Thomas solver members hold the factored tridiagonal system of
// the spline (the Thomas algorithm is Gaussian elimination specialized
// to tridiagonal matrices; see the preparation below).
typedef struct {
  int coarse;              // input profile nodes nc = in->nprofile
  int fine;                // uniform fine nodes (nc-1)*upsample + 1
  int per_radius;          // xi endpoint samples per radius: ntheta*nphi
  double* x;               // [coarse] spline coordinate log(1+r/r_scale)
  double* inverse;         // [coarse] Thomas solver: 1/pivot per row
  double* upper;           // [coarse] Thomas solver: scaled superdiagonal
  double* coefficient;     // [coarse] spline c = (second derivative)/2
  double* forward;         // [coarse] Thomas solver: substituted RHS
  double* values;          // [fine] current halo's shear on the fine grid
  int* cell;               // [fine] coarse interval holding each fine node
  double* delta;           // [fine] x offset inside that coarse interval
  int* minus_cell;         // [nxi,nr,per_radius] fine cell, minus endpoint
  int* plus_cell;          // same shape: fine cell, plus endpoint
  double* minus_fraction;  // same shape: position inside minus_cell
  double* plus_fraction;   // same shape: position inside plus_cell
  double* endpoint_weight; // same shape: bin*angle weight * cos(phase)
} covariance_profile_plan_3pcf;


// Build the plan: the shared spline factorization, the fine-grid cell
// map, and, for every xi shape, each displaced endpoint's cell,
// fractional position and estimator weight. A request without xi rows
// leaves the plan empty.
static void covariance_profile_plan_3pcf_prepare(
  const covariance_input_3pcf* in, // fixed profile and xi-bin geometry
  int nshape,                     // distinct estimator geometries
  const int* representative,     // original row for each shape
  const int* xi_shape,            // xi-only index, -1 for aperture products
  int nxi,                        // number of distinct xi geometries
  covariance_profile_plan_3pcf* plan // output, released after this call
)
{
  memset(plan, 0, sizeof(*plan));
  if (0 == nxi) {
    return;
  }

  const int ncoarse = in->nprofile;
  if (!(ncoarse >= 3
        && in->profile_upsample >= 1
        && ncoarse - 1 <= (INT_MAX - 1)/in->profile_upsample)) {
    log_fatal("physical 3pcf covariance: profile preparation needs >=3 "
      "nodes and a valid upsample factor");
    exit(1);
  }
  if (!(in->ntheta <= INT_MAX/in->nphi)) {
    log_fatal("physical 3pcf covariance: xi endpoint orientation count "
      "exceeds the index range");
    exit(1);
  }

  plan->coarse = ncoarse;
  plan->fine = (ncoarse - 1)*in->profile_upsample + 1;
  plan->per_radius = in->ntheta*in->nphi;
  const int nfine = plan->fine;
  const size_t endpoints = covariance_product_3pcf(
    covariance_product_3pcf(nxi, in->nr), plan->per_radius);

  plan->x = calloc1d(ncoarse);
  plan->inverse = calloc1d(ncoarse);
  plan->upper = calloc1d(ncoarse);
  plan->coefficient = calloc1d(ncoarse);
  plan->forward = calloc1d(ncoarse);
  plan->values = calloc1d(nfine);
  plan->cell = malloc1d_int(nfine);
  memset(plan->cell, 0, sizeof(int)*(size_t)nfine);
  plan->delta = calloc1d(nfine);
  plan->minus_cell = malloc1d_int((int)endpoints);
  memset(plan->minus_cell, 0, sizeof(int)*endpoints);
  plan->plus_cell = malloc1d_int((int)endpoints);
  memset(plan->plus_cell, 0, sizeof(int)*endpoints);
  plan->minus_fraction = calloc1d((int)endpoints);
  plan->plus_fraction = calloc1d((int)endpoints);
  plan->endpoint_weight = calloc1d((int)endpoints);

  const double scale = in->profile_radius[1];
  if (!(0.0 == in->profile_radius[0]
        && scale > 0.0)) {
    log_fatal("physical 3pcf covariance: profile preparation nodes must "
      "start with zero then a positive radius");
    exit(1);
  }

  for (int radial_node=0; radial_node<ncoarse; radial_node++) {
    plan->x[radial_node] = log1p(in->profile_radius[radial_node]/scale);
    if (!(isfinite(plan->x[radial_node])
          && (0 == radial_node || plan->x[radial_node] > plan->x[radial_node
            - 1]))) {
      log_fatal("physical 3pcf covariance: profile coordinates must be "
        "finite and strictly increasing");
      exit(1);
    }
  }

  // The spline's second derivatives solve a tridiagonal linear system
  // whose matrix depends only on the node geometry, not on the shear
  // values. The Thomas algorithm (Gaussian elimination specialized to
  // tridiagonal systems) factors that matrix once here: inverse holds
  // the reciprocal pivots and upper the scaled superdiagonal. Every
  // mass/redshift node later reuses them; only the right-hand side
  // changes per halo.
  for (int radial_node=1; radial_node<ncoarse - 1; radial_node++) {
    const double previous = plan->x[radial_node] - plan->x[radial_node - 1];
    const double next = plan->x[radial_node + 1] - plan->x[radial_node];
    plan->inverse[radial_node] = 1.0/(2.0*(previous + next)
      - previous*plan->upper[radial_node - 1]);
    plan->upper[radial_node] = next*plan->inverse[radial_node];
  }

  // For every uniform fine node, record which coarse interval contains
  // it and the x offset inside, so the per-halo fill evaluates the
  // cubic polynomial directly, without searching. Both grids increase,
  // so one sweep with a running coarse index suffices.
  const double step = plan->x[ncoarse - 1]/(nfine - 1);
  int coarse = 0;
  for (int radial_node=0; radial_node<nfine; radial_node++) {
    const double radial_coordinate = radial_node == nfine - 1 ?
      plan->x[ncoarse - 1] : radial_node*step;
    while (coarse < ncoarse - 2 && radial_coordinate > plan->x[coarse + 1]) {
      coarse++;
    }
    plan->cell[radial_node] = coarse;
    plan->delta[radial_node] = radial_coordinate - plan->x[coarse];
  }

  // For every xi shape, halo-offset node and endpoint orientation,
  // store where the two displaced shear samples land on the fine grid
  // and the weight that multiplies their product. An xi estimator whose
  // center sits at offset u from the halo reads the shear at the two
  // points u -/+ (theta/2)(cos phi, sin phi); precomputing their cells
  // and fractions makes the per-halo read two linear interpolations.
  for (int shape_index=0; shape_index<nshape; shape_index++) {
    if (xi_shape[shape_index] < 0) {
      continue;
    }
    const int row = representative[shape_index];
    for (int radial_node=0; radial_node<in->nr; radial_node++) {
      for (int theta_node=0; theta_node<in->ntheta; theta_node++) {
        const size_t ti = (size_t)row*in->ntheta + theta_node;
        const double half = 0.5*in->theta[ti];
        for (int angle_node=0; angle_node<in->nphi; angle_node++) {
          const size_t index = ((size_t)xi_shape[shape_index]*in->nr +
            radial_node)
            *plan->per_radius + (size_t)theta_node*in->nphi + angle_node;
          // Half-separation displacement along orientation phi. With
          // the estimator center at (radius, 0) relative to the halo,
          // the minus endpoint sits at (radius - dx, -dy) and the plus
          // endpoint at (radius + dx, +dy); rm and rp are their
          // distances from the halo center.
          const double dx = half*cos(in->phi[angle_node]);
          const double dy = half*sin(in->phi[angle_node]);
          const double xm = in->radius[radial_node] - dx;
          const double xp = in->radius[radial_node] + dx;
          const double rm = hypot(xm, dy);
          const double rp = hypot(xp, dy);
          if (!(rm <= in->profile_radius[ncoarse - 1]
                && rp <= in->profile_radius[ncoarse - 1])) {
            log_fatal("physical 3pcf covariance: profile grid does not "
              "enclose displaced xi endpoints");
            exit(1);
          }
          // Fine-grid coordinates of the two endpoints: um and up are
          // continuous positions in units of the fine step; im and ip
          // are the containing cells, clamped so the last node still
          // interpolates inside the final cell; the stored fractions
          // are the positions inside those cells.
          const double um = log1p(rm/scale)/step;
          const double up = log1p(rp/scale)/step;
          const int im = um >= nfine - 1 ? nfine - 2 : (int)um;
          const int ip = up >= nfine - 1 ? nfine - 2 : (int)up;
          plan->minus_cell[index] = im;
          plan->plus_cell[index] = ip;
          plan->minus_fraction[index] = um - im;
          plan->plus_fraction[index] = up - ip;
          // Spin-2 projection phase. The halo's shear at an endpoint is
          // tangential about the halo center, so it carries the phase
          // 2*ph of that endpoint's polar angle ph (phm for the minus
          // endpoint, php for the plus endpoint). Both shears are
          // rotated to the line joining the endpoints, at angle phi:
          //
          //   xi+  one shear times the conjugate of the other; the line
          //        direction cancels: phase = 2(phm - php)
          //   xi-  the two shears without conjugation; the line
          //        direction survives: phase = 2(phm + php) - 4 phi
          //
          // The imaginary parts average to zero over the full
          // orientation quadrature, so only the cosine is stored.
          const double phm = atan2(-dy, xm);
          const double php = atan2(dy, xp);
          const double phase = 2 == in->row_kind[row]
            ? 2.0*(phm - php) : 2.0*(phm + php) - 4.0*in->phi[angle_node];
          plan->endpoint_weight[index] = in->theta_weight[ti]
            *in->dphi[angle_node]*(0.5*M_1_PI)*cos(phase);
        }
      }
    }
  }
}


// Spline one halo's shear profile onto the fine grid. Only the spline
// ordinates change from halo to halo; every geometric factor and
// destination interval was prepared once above.
//
// The coefficients c are one half of the spline's second derivative at
// each node, and the natural boundary condition keeps c = 0 at both
// ends throughout the call. Accuracy is controlled by refining both the
// coarse input nodes and the fine sampling grid.
static void covariance_profile_fill_3pcf(
  covariance_profile_plan_3pcf* plan, // fixed geometry and owned scratch
  const double* shear               // coarse gamma_t [plan->coarse]
)
{
  const int ncoarse = plan->coarse;

  // Forward substitution of the Thomas solve: fold this halo's
  // right-hand side through the prepared elimination factors.
  for (int radial_node=1; radial_node<ncoarse - 1; radial_node++) {
    const double previous = plan->x[radial_node] - plan->x[radial_node - 1];
    const double next = plan->x[radial_node + 1] - plan->x[radial_node];
    const double rhs = 3.0*((shear[radial_node + 1] - shear[radial_node])/next
      - (shear[radial_node] - shear[radial_node - 1])/previous);
    plan->forward[radial_node] = (rhs - previous*plan->forward[radial_node - 1])
      *plan->inverse[radial_node];
  }

  // Back substitution yields the interior c coefficients.
  for (int radial_node=ncoarse - 2; radial_node>=1; radial_node--) {
    plan->coefficient[radial_node] = plan->forward[radial_node]
      - plan->upper[radial_node]*plan->coefficient[radial_node + 1];
  }

  // Evaluate the cubic on every fine node with Horner's scheme: the nested form
  //
  //   a + dx*(b + dx*(c + dx*d))
  //
  // needs three multiplications and three additions and avoids explicit
  // powers of dx. The linear coefficient b and cubic coefficient d
  // follow from the standard cubic-spline interval formulas; dx is the
  // prepared offset inside the interval.
  for (int radial_node=0; radial_node<plan->fine; radial_node++) {
    const int i = plan->cell[radial_node];
    const double width = plan->x[i + 1] - plan->x[i];
    const double curvature_coefficient = plan->coefficient[i];
    const double slope_coefficient = (shear[i + 1] - shear[i])/width
      - width*(2.0*curvature_coefficient + plan->coefficient[i + 1])/3.0;
    const double cubic_coefficient = (plan->coefficient[i + 1] -
      curvature_coefficient)/(3.0*width);
    const double dx = plan->delta[radial_node];
    plan->values[radial_node] = shear[i] + dx*(slope_coefficient + dx
      *(curvature_coefficient + dx*cubic_coefficient));
  }
}


// One halo-offset node's xi response: the weighted sum, over separation
// nodes and orientations, of the product of the two endpoint shear
// values. The endpoint samples were planned above, so each read is a
// linear interpolation on the fine grid. Returns that weighted sum.
//
// Two consecutive endpoint samples share the SIMD lanes; the sum adds
// the low lane before the high lane, keeping one fixed node order for
// any OpenMP thread count. The final odd sample runs in scalar code, so
// no vector load ever extends past the endpoint arrays.
static inline double covariance_profile_response_3pcf(
  const covariance_profile_plan_3pcf* plan, // prepared halo and geometry
  size_t start                            // first endpoint for this radius
)
{
  double sum = 0.0;
  int sample = 0;

  // scalar: for each offset = start + sample, interpolate the endpoint shears:
  //   minus = values[mc] + f_minus*(values[mc+1] - values[mc]);
  //   plus  = values[pc] + f_plus*(values[pc+1] - values[pc]);
  //   sum  += endpoint_weight[offset]*minus*plus.
  // Here mc and pc are the stored endpoint cells, and f_minus and
  // f_plus are their stored positions inside those cells. Two SIMD
  // lanes take consecutive samples; the low lane contributes first.
  for (; sample + 1 < plan->per_radius; sample += 2) {
    const size_t sample_offset = start + sample;
    const int m0 = plan->minus_cell[sample_offset];
    const int m1 = plan->minus_cell[sample_offset + 1];
    const int p0 = plan->plus_cell[sample_offset];
    const int p1 = plan->plus_cell[sample_offset + 1];
    // Gather the shear at the lower edge of each minus cell. set_pd
    // lists the high lane first: lane 1 receives the next sample's
    // values[m1], and lane 0 receives values[m0], matching the
    // lane order of the contiguous loadu reads below.
    const v2d minus_low = simde_mm_set_pd(plan->values[m1], plan->values[m0]);
    // Gather the shear at the upper edge of each minus cell, in the
    // same set_pd lane order: lane 1 from m1 + 1, lane 0 from m0 + 1.
    const v2d minus_high = simde_mm_set_pd(
        plan->values[m1 + 1], plan->values[m0 + 1]);
    // Load the two prepared fractional positions inside those cells.
    const v2d minus_fraction = simde_mm_loadu_pd(plan->minus_fraction +
      sample_offset);
    // Subtract the cell edges to form each lane's interpolation slope.
    const v2d minus_delta = simde_mm_sub_pd(minus_high, minus_low);
    // Multiply each slope by its endpoint's fractional position.
    const v2d minus_step_pair = simde_mm_mul_pd(minus_fraction, minus_delta);
    // Add the lower edge back: the two minus-endpoint shear values.
    const v2d minus = simde_mm_add_pd(minus_low, minus_step_pair);
    // Gather the lower edge of each plus cell; set_pd lane order as
    // above, lane 1 from p1 and lane 0 from p0.
    const v2d plus_low = simde_mm_set_pd(plan->values[p1], plan->values[p0]);
    // Gather the upper edge of each plus cell: lane 1 from p1 + 1,
    // lane 0 from p0 + 1.
    const v2d plus_high = simde_mm_set_pd(
        plan->values[p1 + 1], plan->values[p0 + 1]);
    // Load the prepared plus-endpoint fractional positions.
    const v2d plus_fraction = simde_mm_loadu_pd(plan->plus_fraction +
      sample_offset);
    // Form the two plus-cell interpolation slopes.
    const v2d plus_delta = simde_mm_sub_pd(plus_high, plus_low);
    // Scale the slopes by the fractional positions.
    const v2d plus_step_pair = simde_mm_mul_pd(plus_fraction, plus_delta);
    // Add the lower edge back: the two plus-endpoint shear values.
    const v2d plus = simde_mm_add_pd(plus_low, plus_step_pair);
    // Multiply the shears at the two physical endpoints, one
    // orientation sample per lane.
    const v2d pair = simde_mm_mul_pd(minus, plus);
    // Load the prepared bin/orientation/spin weights of the two samples.
    const v2d weights = simde_mm_loadu_pd(plan->endpoint_weight +
      sample_offset);
    // Weight each lane's shear product.
    const v2d weighted = simde_mm_mul_pd(weights, pair);
    double values[2];
    // Store both lanes to the stack, then add them in the fixed scalar
    // order: low lane (sample) first, high lane (sample + 1) second.
    simde_mm_storeu_pd(values, weighted);
    sum += values[0];
    sum += values[1];
  }

  if (sample < plan->per_radius) {
    const size_t sample_offset = start + sample;
    const int minus_cell = plan->minus_cell[sample_offset];
    const int plus_cell = plan->plus_cell[sample_offset];
    // Each SIMD interpolation above rounds its multiply and its add
    // separately. The volatile temporaries force the same rounding
    // boundaries on this single scalar endpoint and prevent FMA
    // contraction from changing the result bits (see the SIMD note above).
    volatile double minus_step = plan->minus_fraction[sample_offset]
      *(plan->values[minus_cell + 1] - plan->values[minus_cell]);
    volatile double plus_step = plan->plus_fraction[sample_offset]
      *(plan->values[plus_cell + 1] - plan->values[plus_cell]);
    const double minus = plan->values[minus_cell] + minus_step;
    const double plus = plan->values[plus_cell] + plus_step;
    volatile double weighted = plan->endpoint_weight[sample_offset]*(minus
      *plus);
    sum += weighted;
  }

  return sum;
}


// Free every allocation of the plan preparation. A large-area call
// never fills the plan, so its pointers are NULL and free does nothing.
static void covariance_profile_release_3pcf(
  covariance_profile_plan_3pcf* plan // all allocations from preparation
)
{
  free(plan->x);
  free(plan->inverse);
  free(plan->upper);
  free(plan->coefficient);
  free(plan->forward);
  free(plan->values);
  free(plan->cell);
  free(plan->delta);
  free(plan->minus_cell);
  free(plan->plus_cell);
  free(plan->minus_fraction);
  free(plan->plus_fraction);
  free(plan->endpoint_weight);
}



// ============================================================================
// [SECTION] HALO-MODEL TERMS: P*T, CONNECTED ONE-HALO AND THE RESPONSE
// ============================================================================

// PHYSICAL DERIVATION & LOGIC FLOW
// A halo response depends on an unordered set of aperture radii or on
// an xi separation bin. Equal geometries share one profile calculation;
// lensing source weights remain attached to the estimator rows later.
static int covariance_halo_shapes_3pcf(
  const covariance_input_3pcf* in, // estimator geometry
  int nunique_radius,                 // count of distinct aperture radii
  const int* radius_index, // aperture radius for each field
  int* pair_needed,        // required radius pairs for P*T
  int* radius_needed,      // radii required by response profiles
  int* representative,     // first row of each distinct shape
  int* shape_radius,       // three radius indices for each shape
  int* row_shape,          // shape index for each estimator row
  int* xi_shape,           // xi profile index for each shape
  int* xi_count            // output number of distinct xi shapes
)
{
  const int nrow = in->nrow;
  int nshape = 0;
  int nxi = 0;

  // Group the rows into shapes. A shape is exactly the geometry a halo
  // response depends on: an aperture row reduces to its unordered
  // multiset of radii, an xi row to its separation nodes and weights.
  // Rows that share a shape share the response tables below and differ
  // only through their lensing weights.
  for (int row=0; row<nrow; row++) {
    const int kind = in->row_kind[row];
    const int nleg = 1 == kind ? 3 : 2;
    const int* fields = in->row_fields + (size_t)row*3;
    int radius_ids[3] = {-1, -1, -1};
    if (kind <= 1) {
      for (int first_leg=0; first_leg<nleg; first_leg++) {
        radius_ids[first_leg] = radius_index[fields[first_leg]];
        radius_needed[radius_ids[first_leg]] =
          radius_needed[radius_ids[first_leg]]
          || 1 == kind || !in->large_area;
      }
      // Sort the radius indices in place: the halo response depends on
      // the unordered multiset of radii, so putting them in canonical
      // order lets two rows with permuted legs share one shape.
      for (int first_leg=0; first_leg<nleg; first_leg++) {
        for (int second_leg=first_leg + 1; second_leg<nleg; second_leg++) {
          if (radius_ids[second_leg] < radius_ids[first_leg]) {
            const int saved = radius_ids[first_leg];
            radius_ids[first_leg] = radius_ids[second_leg];
            radius_ids[second_leg] = saved;
          }
        }
      }
    }
    if (1 == kind) {
      for (int first_leg=0; first_leg<3; first_leg++) {
        pair_needed[covariance_radius_pair_3pcf(nunique_radius,
          radius_ids[(first_leg + 1)%3], radius_ids[(first_leg + 2)%3])] = 1;
      }
    }
    int shape_index = 0;
    for (; shape_index<nshape; shape_index++) {
      const int representative_row = representative[shape_index];
      if (in->row_kind[representative_row] != kind) {
        continue;
      }
      int same_shape = 1;
      if (kind <= 1) {
        for (int first_leg=0; first_leg<nleg; first_leg++) {
          same_shape = same_shape
            && radius_ids[first_leg] == shape_radius[(size_t)3*shape_index +
              first_leg];
        }
      } else {
        for (int theta_node=0; theta_node<in->ntheta; theta_node++) {
          const size_t here = (size_t)row*in->ntheta + theta_node;
          const size_t there = (size_t)representative_row*in->ntheta +
            theta_node;
          same_shape = same_shape && in->theta[here] == in->theta[there]
            && in->theta_weight[here] == in->theta_weight[there];
        }
      }
      if (same_shape) {
        break;
      }
    }
    if (shape_index == nshape) {
      representative[shape_index] = row;
      for (int first_leg=0; first_leg<3; first_leg++) {
        shape_radius[(size_t)3*shape_index + first_leg] = radius_ids[first_leg];
      }
      xi_shape[shape_index] = kind >= 2 ? nxi++ : -1;
      nshape++;
    }
    row_shape[row] = shape_index;
  }
  *xi_count = nxi;
  return nshape;
}


// A P*T entity identifies its separated field and complementary halo
// radius pair. The ordered contraction map holds only requested pairs.
typedef struct {
  size_t* row_entity;        // [row,leg] entity index
  int* entity_field;         // field of each entity
  size_t* entity_radius_pair; // halo-profile pair of each entity
  size_t* contraction_index; // one-based index for ordered entity pairs
  size_t* contraction_left;  // first entity of each contraction
  size_t* contraction_right; // second entity of each contraction
  double* pt_contraction;    // current halo's contraction values
  size_t nentity;            // number of unique entities
  size_t ncontraction;       // number of requested ordered pairs
} covariance_halo_pt_map_3pcf;


// PHYSICAL DERIVATION & LOGIC FLOW
// In P*T, one field on each cubic row forms P. The other two fields
// form a halo-profile pair in T. Gather each distinct ordered choice
// once; the source weights enter later in the covariance cell sum.
static void covariance_halo_pt_indices_3pcf(
  covariance_work_3pcf* work, // requested estimator rows
  int nunique_radius,                   // unique aperture radius count
  const int* radius_index,   // radius index for each field
  covariance_halo_pt_map_3pcf* map // output ordered contraction map
)
{
  const covariance_input_3pcf* in = work->in;
  const int nrow = in->nrow;
  size_t* row_entity = NULL;
  int* entity_field = NULL;
  size_t* entity_radius_pair = NULL;
  size_t* contraction_index = NULL;
  size_t* contraction_left = NULL;
  size_t* contraction_right = NULL;
  double* pt_contraction = NULL;
  size_t nentity = 0;
  size_t ncontraction = 0;

  if (work->has_cubic) {
    size_t ncubic = 0;
    for (int row=0; row<nrow; row++) {
      ncubic += 1 == in->row_kind[row];
    }

    const size_t capacity = covariance_product_3pcf(ncubic, 3);
    row_entity = calloc1d_generic(
      covariance_product_3pcf(nrow, 3), sizeof(size_t));
    entity_field = malloc1d_int((int)capacity);
    memset(entity_field, 0, sizeof(int)*capacity);
    entity_radius_pair = calloc1d_generic(capacity, sizeof(size_t));

    for (int row=0; row<nrow; row++) {
      if (1 != in->row_kind[row]) {
        continue;
      }
      const int* fields = in->row_fields + (size_t)row*3;
      for (int first_leg=0; first_leg<3; first_leg++) {
        const size_t pair = covariance_radius_pair_3pcf(nunique_radius,
          radius_index[fields[(first_leg + 1)%3]],
          radius_index[fields[(first_leg + 2)%3]]);
        size_t entity_index = 0;
        while (entity_index < nentity && (entity_field[entity_index] !=
          fields[first_leg]
          || entity_radius_pair[entity_index] != pair)) {
          entity_index++;
        }
        if (entity_index == nentity) {
          entity_field[entity_index] = fields[first_leg];
          entity_radius_pair[entity_index] = pair;
          nentity++;
        }
        row_entity[(size_t)row*3 + first_leg] = entity_index;
      }
    }

    contraction_index = calloc1d_generic(
      covariance_product_3pcf(nentity, nentity), sizeof(size_t));
    // Keep entity pairs ordered: the finite-window P table multiplies
    // its fields in a fixed order, and exchanging them could round
    // differently. In contraction_index a zero marks an unused pair,
    // and a used pair stores its compact contraction index plus one.
    for (int i=0; i<nrow; i++) {
      if (1 != in->row_kind[i]) {
        continue;
      }
      for (int j=i; j<nrow; j++) {
        if (1 != in->row_kind[j]) {
          continue;
        }
        for (int first_leg=0; first_leg<3; first_leg++) {
          const size_t left = row_entity[(size_t)i*3 + first_leg];
          for (int second_leg=0; second_leg<3; second_leg++) {
            const size_t right = row_entity[(size_t)j*3 + second_leg];
            const size_t pair = left*nentity + right;
            if (0 == contraction_index[pair]) {
              contraction_index[pair] = 1;
              ncontraction++;
            }
          }
        }
      }
    }

    contraction_left = calloc1d_generic(ncontraction, sizeof(size_t));
    contraction_right = calloc1d_generic(ncontraction, sizeof(size_t));
    pt_contraction = calloc1d((int)ncontraction);

    size_t next = 0;
    for (size_t left=0; left<nentity; left++) {
      for (size_t right=0; right<nentity; right++) {
        const size_t pair = left*nentity + right;
        if (0 != contraction_index[pair]) {
          contraction_left[next] = left;
          contraction_right[next] = right;
          contraction_index[pair] = ++next;
        }
      }
    }
  }

  map->row_entity = row_entity;
  map->entity_field = entity_field;
  map->entity_radius_pair = entity_radius_pair;
  map->contraction_index = contraction_index;
  map->contraction_left = contraction_left;
  map->contraction_right = contraction_right;
  map->pt_contraction = pt_contraction;
  map->nentity = nentity;
  map->ncontraction = ncontraction;
}


// Borrowed buffers for one serial (redshift, mass) traversal. Each stage
// refills its own slices before the next stage reads them; the owner below
// allocates and frees every array and retains the OpenMP loop schedules.
typedef struct {
  covariance_work_3pcf* work;
  const covariance_input_3pcf* in;
  int nfield; // field labels
  int nmultipole; // Fourier nodes
  int nradial; // halo offsets
  int nrow; // covariance rows
  int nwindow; // survey window nodes
  int nunique_radius; // distinct aperture radii
  int nshape;
  int nxi;
  int need_profiles;
  size_t matrix;
  int* radius_index;
  int* radius_needed;
  int* representative;
  int* shape_radius;
  int* row_shape;
  int* xi_shape;
  int* pair_needed;
  covariance_halo_pt_map_3pcf* pt_map;
  covariance_profile_plan_3pcf* profile_plan;
  double* unique_filter;
  double* window_filter;
  double* profile_fourier;
  double* profile_real;
  double* profile_window;
  double* shear;
  double* nfw;
  double* nfw_square;
  double* nfw_window;
  double* field_lens;
  double* row_lens;
  double* product_pair;
  double* product_real;
  double* response_real;
  double* response_fourier;
  double* shape_zero;
  double* response_zero;
  double* window_measure;
  double* terms;
} covariance_halo_stage_3pcf;


// PHYSICAL DERIVATION & LOGIC FLOW
// Phi_ell = (M/rho_m)/chi^2 times the NFW and aperture filters.
// J0 gives the offset convergence profile; J2 gives tangential shear.
static void covariance_halo_node_profiles_3pcf(
  covariance_halo_stage_3pcf* stage, // borrowed per-halo buffers
  size_t node, // redshift-mass table index
  double chi, // comoving distance
  double amplitude, // M/(rho_m chi^2)
  double r200 // halo radius
)
{
  covariance_work_3pcf* work = stage->work;
  const covariance_input_3pcf* in = stage->in;
  int nfield = stage->nfield;
  int nmultipole = stage->nmultipole;
  int nradial = stage->nradial;
  int nwindow = stage->nwindow;
  int nunique_radius = stage->nunique_radius;
  int nxi = stage->nxi;
  int* radius_index = stage->radius_index;
  int* radius_needed = stage->radius_needed;
  covariance_profile_plan_3pcf* profile_plan = stage->profile_plan;
  double* unique_filter = stage->unique_filter;
  double* window_filter = stage->window_filter;
  double* profile_fourier = stage->profile_fourier;
  double* profile_real = stage->profile_real;
  double* profile_window = stage->profile_window;
  double* shear = stage->shear;
  double* nfw = stage->nfw;
  double* nfw_square = stage->nfw_square;
  double* nfw_window = stage->nfw_window;
  double* field_lens = stage->field_lens;

  for (int multipole=0; multipole<nmultipole; multipole++) {
    nfw[multipole] = amplitude*covariance_nfw_3pcf(in->ell[multipole]/chi,
      r200, work->concentration[node]);
    nfw_square[multipole] = nfw[multipole]*nfw[multipole];
  }

  if (!in->large_area) {
    for (int window_node=0; window_node<nwindow; window_node++) {
      nfw_window[window_node] = amplitude*covariance_nfw_3pcf(
        in->window_ell[window_node]/chi, r200, work->concentration[node]);
    }
  }

  // Transform this halo's filtered profile to real space once per
  // unique aperture radius:
  //   profile_real(u) = int ell dell/(2*pi) J0(ell u) u_NFW U_R,
  // the filtered convergence the aperture at offset u sees. The
  // stored u_NFW rows (nfw[multipole]) already carry the halo amplitude
  // (M/rho_m)/chi^2 of the Phi equation above. Every
  // row with that radius reads the same table, and one worker owns
  // one radius.
  #pragma omp parallel for \
    if(stage->need_profiles && !omp_in_parallel()) schedule(static)
  for (int aperture_index=0; aperture_index<nunique_radius; aperture_index++) {
    if (!radius_needed[aperture_index]) {
      continue;
    }
    for (int multipole=0; multipole<nmultipole; multipole++) {
      profile_fourier[(size_t)aperture_index*nmultipole + multipole] =
        nfw[multipole]
        *unique_filter[(size_t)aperture_index*nmultipole + multipole];
    }
    for (int radial_node=0; radial_node<nradial; radial_node++) {
      profile_real[(size_t)aperture_index*nradial + radial_node] =
        covariance_dot_3pcf(nmultipole,
        work->fourier_measure, profile_fourier + (size_t)aperture_index
          *nmultipole,
        work->j0_radial + (size_t)radial_node*nmultipole);
    }
  }

  if (!in->large_area) {
    for (int aperture_index=0; aperture_index<nfield; aperture_index++) {
      for (int window_node=0; window_node<nwindow; window_node++) {
        profile_window[(size_t)aperture_index*nwindow + window_node] =
          field_lens[aperture_index]*nfw_window[window_node]
          *window_filter[(size_t)radius_index[aperture_index]*nwindow +
            window_node];
      }
    }
  }

  // Tangential shear profile of this halo on the wide grid:
  //   shear(u) = int ell dell/(2*pi) J2(ell u) u_NFW,
  // with u_NFW again the amplitude-carrying stored profile nfw[multipole].
  // J2 appears because shear is the spin-2 distortion sourced by
  // the convergence profile. The spline fill then prepares the
  // fine-grid samples that the displaced xi endpoints read.
  if (nxi > 0 && !in->large_area) {
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int radial_node=0; radial_node<in->nprofile; radial_node++) {
      shear[radial_node] = covariance_dot_3pcf(nmultipole,
        work->fourier_measure, nfw,
        work->j2_profile + (size_t)radial_node*nmultipole);
    }
    covariance_profile_fill_3pcf(profile_plan, shear);
  }
}


// PHYSICAL DERIVATION & LOGIC FLOW
// H_i is the product of aperture profiles or displaced xi shears.
// Its zero mode and finite-window transform enter connected covariance.
static void covariance_halo_node_responses_3pcf(
  covariance_halo_stage_3pcf* stage, // borrowed per-halo buffers
  int iz, // redshift index
  size_t node, // redshift-mass table index
  double halo_number // dM times halo abundance
)
{
  covariance_work_3pcf* work = stage->work;
  const covariance_input_3pcf* in = stage->in;
  int nmultipole = stage->nmultipole;
  int nradial = stage->nradial;
  int nrow = stage->nrow;
  int nwindow = stage->nwindow;
  int nshape = stage->nshape;
  int* representative = stage->representative;
  int* shape_radius = stage->shape_radius;
  int* row_shape = stage->row_shape;
  int* xi_shape = stage->xi_shape;
  covariance_profile_plan_3pcf* profile_plan = stage->profile_plan;
  double* profile_real = stage->profile_real;
  double* nfw_square = stage->nfw_square;
  double* row_lens = stage->row_lens;
  double* response_real = stage->response_real;
  double* response_fourier = stage->response_fourier;
  double* shape_zero = stage->shape_zero;
  double* response_zero = stage->response_zero;

  // Response of every shape to this one halo. An aperture shape
  // multiplies its radial profiles at each halo offset; an xi shape
  // sums its displaced endpoint products. The zero mode
  // H = int d^2u f(u) follows from the radial quadrature, and a
  // finite window also stores the response transformed to the
  // survey multipoles. One worker owns one shape.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int shape_index=0; shape_index<nshape; shape_index++) {
    const int row = representative[shape_index];
    const int kind = in->row_kind[row];
    if (in->large_area && 1 != kind) {
      shape_zero[shape_index] = covariance_dot_3pcf(nmultipole,
        work->fourier_measure,
        work->quadratic_zero + (size_t)row*nmultipole, nfw_square);
      continue;
    }
    for (int radial_node=0; radial_node<nradial; radial_node++) {
      double value;
      if (kind <= 1) {
        const int* radius_ids = shape_radius + (size_t)3*shape_index;
        value = profile_real[(size_t)radius_ids[0]*nradial + radial_node]
          *profile_real[(size_t)radius_ids[1]*nradial + radial_node];
        if (1 == kind) {
          value *= profile_real[(size_t)radius_ids[2]*nradial + radial_node];
        }
      } else {
        const size_t start = ((size_t)xi_shape[shape_index]*nradial +
          radial_node)
          *profile_plan->per_radius;
        value = covariance_profile_response_3pcf(profile_plan, start);
      }
      response_real[(size_t)shape_index*nradial + radial_node] = value;
    }
    double zero_mode = 0.0;
    if (1 == kind) {
      for (int radial_node=0; radial_node<nradial; radial_node++) {
        zero_mode += work->radial_volume[radial_node]
          *response_real[(size_t)shape_index*nradial + radial_node];
      }
    }
    // A quadratic shape's zero mode has the direct Fourier expression
    //
    //   sum_l (ell dell/2pi) Q(l,l,pi) u^2(l),
    //
    // with u(l) the amplitude-carrying stored profile nfw at Fourier
    // nodes. It replaces the radial sum here: it avoids truncating the
    // halo-offset quadrature and is the same expression the large-area
    // branch above uses.
    if (1 != kind) {
      zero_mode = covariance_dot_3pcf(nmultipole, work->fourier_measure,
        work->quadratic_zero + (size_t)row*nmultipole, nfw_square);
    }
    shape_zero[shape_index] = zero_mode;
    if (!in->large_area) {
      // Transform of the response over the halo offset, read by the
      // finite-window connected term at the survey multipoles.
      for (int window_node=0; window_node<nwindow; window_node++) {
        response_fourier[(size_t)shape_index*nwindow + window_node] =
          covariance_dot_3pcf(nradial,
          work->radial_volume, response_real + (size_t)shape_index*nradial,
          work->j0_window + (size_t)window_node*nradial);
      }
    }
  }

  for (int row=0; row<nrow; row++) {
    response_zero[row] = row_lens[row]*shape_zero[row_shape[row]];
    work->response_bias[(size_t)iz*nrow + row] +=
      halo_number*work->bias[node]*response_zero[row];
  }
}


// PHYSICAL DERIVATION & LOGIC FLOW
// Profile-pair transforms supply T; each requested P*T partition
// combines one P pair with two complementary halo profile pairs.
// Connected H_i H_j and P*T accumulate into upper-triangle cells.
static void covariance_halo_node_covariance_3pcf(
  covariance_halo_stage_3pcf* stage, // borrowed per-halo buffers
  double halo_measure // chi^2 dchi dM dn/dM
)
{
  covariance_work_3pcf* work = stage->work;
  const covariance_input_3pcf* in = stage->in;
  int nfield = stage->nfield;
  int nmultipole = stage->nmultipole;
  int nradial = stage->nradial;
  int nrow = stage->nrow;
  int nwindow = stage->nwindow;
  int nunique_radius = stage->nunique_radius;
  size_t matrix = stage->matrix;
  int* row_shape = stage->row_shape;
  int* pair_needed = stage->pair_needed;
  covariance_halo_pt_map_3pcf* pt_map = stage->pt_map;
  double* profile_real = stage->profile_real;
  double* profile_window = stage->profile_window;
  double* field_lens = stage->field_lens;
  double* row_lens = stage->row_lens;
  double* product_pair = stage->product_pair;
  double* product_real = stage->product_real;
  double* response_fourier = stage->response_fourier;
  double* response_zero = stage->response_zero;
  double* window_measure = stage->window_measure;
  double* terms = stage->terms;

  // Products of two radial halo profiles: the building block of the
  // connected one-halo four-field function in P*T. One unordered
  // radius pair serves every source pair with those radii, because
  // the lensing weights W are attached later in the cell sum. Pairs
  // absent from the requested cubic rows are skipped.
  #pragma omp parallel for \
    if(work->has_cubic && !omp_in_parallel()) schedule(static)
  for (int first_aperture=0; first_aperture<nunique_radius; first_aperture++) {
    for (int second_aperture=first_aperture; second_aperture<nunique_radius;
      second_aperture++) {
      const size_t pair = covariance_radius_pair_3pcf(nunique_radius,
        first_aperture, second_aperture);
      if (!pair_needed[pair]) {
        continue;
      }
      for (int radial_node=0; radial_node<nradial; radial_node++) {
        product_real[pair*nradial + radial_node] =
          profile_real[(size_t)first_aperture*nradial + radial_node]
          *profile_real[(size_t)second_aperture*nradial + radial_node];
      }
      for (int multipole=0; multipole<nmultipole; multipole++) {
        product_pair[pair*nmultipole + multipole] = covariance_dot_3pcf(nradial,
          work->radial_volume, product_real + pair*nradial,
          work->j0_fourier + (size_t)multipole*nradial);
      }
    }
  }

  // The pair-profile transforms above change with halo mass and
  // distance, so every requested P*T contraction is refilled here
  // before the covariance workers read it. Each entry runs the same
  // ordered quadrature its uncached expression would run, unequal
  // aperture radii included.
  if (work->has_cubic) {
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (size_t contraction=0; contraction<pt_map->ncontraction;
      contraction++) {
      const size_t left = pt_map->contraction_left[contraction];
      const size_t right = pt_map->contraction_right[contraction];
      const int first_aperture = pt_map->entity_field[left];
      const int second_aperture = pt_map->entity_field[right];
      pt_map->pt_contraction[contraction] = covariance_dot_3pcf(nmultipole,
        work->pair_window + ((size_t)first_aperture*nfield + second_aperture)
          *nmultipole,
        product_pair + pt_map->entity_radius_pair[left]*nmultipole,
        product_pair + pt_map->entity_radius_pair[right]*nmultipole);
    }
  }

  // Accumulate this halo's connected and P*T contributions into the
  // upper-triangle cells. Upper-triangle rows shorten as i grows,
  // and the input may group all cubic rows together, so the
  // round-robin schedule(static,1) hands successive rows to
  // successive workers and spreads both costs across the team. Each
  // worker still owns complete rows and visits them in order.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static,1)
  for (int i=0; i<nrow; i++) {
    const int* row_i_fields = in->row_fields + (size_t)i*3;
    for (int j=i; j<nrow; j++) {
      const int* row_j_fields = in->row_fields + (size_t)j*3;
      const size_t cell = (size_t)i*nrow + j;
      // Connected one-halo term: H_i H_j / A in the large-area
      // limit, or the window-weighted overlap of the two response
      // transforms for a finite survey.
      const double connected = in->large_area
        ? response_zero[i]*response_zero[j]/in->area
        : row_lens[i]*row_lens[j]*covariance_dot_3pcf(nwindow, window_measure,
            response_fourier + (size_t)row_shape[i]*nwindow,
            response_fourier + (size_t)row_shape[j]*nwindow);
      terms[4*matrix + cell] += halo_measure*connected;

      if (1 == in->row_kind[i] && 1 == in->row_kind[j]) {
        // P*T partition sum. Nine choices pair the two P fields
        // across the estimators: first_leg picks row i's separated field
        // and second_leg picks row j's; the prepared contraction holds the
        // profile-pair transforms, and the four lensing weights are
        // attached here in their original order.
        double pt_sum = 0.0;
        for (int first_leg=0; first_leg<3; first_leg++) {
          const int a0 = row_i_fields[(first_leg + 1)%3];
          const int a1 = row_i_fields[(first_leg + 2)%3];
          for (int second_leg=0; second_leg<3; second_leg++) {
            const int b0 = row_j_fields[(second_leg + 1)%3];
            const int b1 = row_j_fields[(second_leg + 2)%3];
            const size_t left = pt_map->row_entity[(size_t)i*3 + first_leg];
            const size_t right = pt_map->row_entity[(size_t)j*3 + second_leg];
            const size_t contraction =
              pt_map->contraction_index[left*pt_map->nentity + right] - 1;
            pt_sum += field_lens[a0]*field_lens[a1]
              *field_lens[b0]*field_lens[b1]
                *pt_map->pt_contraction[contraction];
          }
          // Six more choices close P inside one estimator; the
          // compensated filters remove them only in the large-area
          // limit, so a finite window keeps them.
          //
          // The internal pair contributes its coincident K(0), while
          // the estimator's separated field couples to the other row's
          // full response through the survey window: three placements
          // with row i's pair internal (first addition) and three
          // with row j's pair internal (second).
          if (!in->large_area) {
            pt_sum += work->pair_zero[(size_t)a0*nfield + a1]*row_lens[j]
              *covariance_dot_3pcf(nwindow, window_measure,
                profile_window + (size_t)row_i_fields[first_leg]*nwindow,
                response_fourier + (size_t)row_shape[j]*nwindow);
            const int b0 = row_j_fields[(first_leg + 1)%3];
            const int b1 = row_j_fields[(first_leg + 2)%3];
            pt_sum += work->pair_zero[(size_t)b0*nfield + b1]*row_lens[i]
              *covariance_dot_3pcf(nwindow, window_measure,
                profile_window + (size_t)row_j_fields[first_leg]*nwindow,
                response_fourier + (size_t)row_shape[i]*nwindow);
          }
        }
        terms[2*matrix + cell] += halo_measure*pt_sum;
      }
    }
  }
}


// PHYSICAL DERIVATION & LOGIC FLOW
// R_i(chi) = integral dM (dn/dM)b_1 H_i is the abundance response.
// The squeezed covariance integrates R_i R_j times the windowed linear
// long-mode power at fixed chi; its survey window remains explicit.
static void covariance_halo_squeezed_3pcf(
  covariance_work_3pcf* work, // radial abundance responses
  const double* window_measure, // weighted survey power nodes
  double* terms               // adds to slab 5 of [6,row,row]
)
{
  const covariance_input_3pcf* in = work->in;
  const int nrow = in->nrow;
  const int nwindow = in->nwindow;
  const size_t matrix = covariance_product_3pcf(nrow, nrow);
  // This survey-window variance overlaps super-sample covariance (SSC)
  // prescriptions. Mode 0 reads the linear power of the long modes that
  // modulate abundance.
  for (int iz=0; iz<work->nz; iz++) {
    const double chi = work->chi[iz];
    if (chi <= 0.0) {
      continue;
    }

    double variance = 0.0;
    for (int window_node=0; window_node<nwindow; window_node++) {
      variance += window_measure[window_node]*physics_power_3pcf(work->model,
        in->window_ell[window_node]/chi, work->z[iz], 0);
    }

    const double measure = work->dchi[iz]*chi*chi*variance;
    for (int i=0; i<nrow; i++) {
      for (int j=i; j<nrow; j++) {
        terms[5*matrix + (size_t)i*nrow + j] += measure
          *work->response_bias[(size_t)iz*nrow + i]
          *work->response_bias[(size_t)iz*nrow + j];
      }
    }
  }
}


// Fill the three halo-model slabs of the covariance: terms[2] receives
// the P*T cross term between cubic rows, terms[4] the connected
// one-halo term of every row pair, and terms[5] the halo-abundance
// response. The mean is untouched here.
//
// The common object is one halo's estimator response as a function of
// its angular offset u from the estimator center:
//
//   - an aperture row multiplies radial filtered convergence profiles
//     of the halo;
//   - an xi row multiplies two spin-2 shear values at the actual
//     displaced endpoints, averaged with the separation-bin and
//     orientation weights the input carries.
//
// The halo's shear profile is first tabulated on a wider radial grid,
// so those displaced samples are interpolated instead of transformed
// again and again; that interpolation grid is refined independently of
// the quadratures.
//
// Parameters:
//   work  - prepared workspace; the halo tables are allocated here
//   terms - output [6, nrow, nrow]; slabs 2, 4 and 5 are accumulated
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Integrate each halo's weighted row response over mass and distance;
// contract profile pairs for P*T and response pairs for one-halo terms.
static void covariance_halo_terms_3pcf(
  covariance_work_3pcf* work, // prepared workspace; halo tables allocated here
  double* terms // out: covariance terms [6,nrow,nrow]; adds to slabs 2,4,5
)
{
  const covariance_input_3pcf* in = work->in;
  const int nfield = in->nfield;  // field labels
  const int nmultipole = in->nell;    // Fourier nodes
  const int nradial = in->nr;      // halo-offset nodes
  const int nrow = in->nrow;    // covariance rows
  const int nwindow = in->nwindow; // survey-window nodes
  const int nmass = in->nmass;   // halo mass nodes
  const int need_profiles = work->has_cubic || !in->large_area;
  const size_t matrix = covariance_product_3pcf(nrow, nrow);
  const size_t nodes = covariance_product_3pcf(work->nz, nmass);
  // 2.77536627e11 is today's critical density rho_crit in
  // (Msun/h)/(Mpc/h)^3 (no leftover factor of h in these units); times
  // Omega_m it is today's comoving mean matter density, as in the halo
  // tables.
  const double mean_density =
      critical_density_3pcf * physics_omega_m_3pcf(work->model);

  work->sigma2 = calloc1d((int)nodes);
  work->abundance = calloc1d((int)nodes);
  work->bias = calloc1d((int)nodes);
  work->concentration = calloc1d((int)nodes);
  work->response_bias = calloc1d((int)covariance_product_3pcf(work->nz, nrow));

  covariance_halos_3pcf(work->model, in, work->nz, work->z, 0, NULL,
    work->sigma2, work->abundance, work->bias, work->concentration, NULL);

  // Serial first build of the shared NFW table (see its definition
  // above): the halo traversal below reads it at every (redshift, mass)
  // node.
  covariance_nfw_table_3pcf();

  // Deduplicate the aperture radii. Equality means equality of the
  // numerical radii the input carries; no tolerance ever merges two
  // different observables. The source labels stay outside every halo
  // transform, carried by field_lens and row_lens below.
  int* radius_index = malloc1d_int(nfield);
  memset(radius_index, 0, sizeof(int)*(size_t)nfield);
  double* unique_radius = calloc1d(nfield);
  int nunique_radius = 0;

  for (int aperture_index=0; aperture_index<nfield; aperture_index++) {
    int index = 0;
    while (index < nunique_radius && unique_radius[index] !=
      in->field_radius[aperture_index]) {
      index++;
    }
    if (index == nunique_radius) {
      unique_radius[nunique_radius++] = in->field_radius[aperture_index];
    }
    radius_index[aperture_index] = index;
  }
  const size_t npair = covariance_product_3pcf(nunique_radius,
    (size_t)nunique_radius + 1)/2;
  int* pair_needed = malloc1d_int((int)npair);
  memset(pair_needed, 0, sizeof(int)*npair);
  int* radius_needed = malloc1d_int(nunique_radius);
  memset(radius_needed, 0, sizeof(int)*(size_t)nunique_radius);
  int* representative = malloc1d_int(nrow);
  memset(representative, 0, sizeof(int)*(size_t)nrow);
  int* shape_radius = malloc1d_int((int)covariance_product_3pcf(nrow, 3));
  memset(shape_radius, 0, sizeof(int)*(size_t)nrow*3);
  int* row_shape = malloc1d_int(nrow);
  memset(row_shape, 0, sizeof(int)*(size_t)nrow);
  int* xi_shape = malloc1d_int(nrow);
  memset(xi_shape, 0, sizeof(int)*(size_t)nrow);

  int nxi = 0;
  const int nshape = covariance_halo_shapes_3pcf(in, nunique_radius,
    radius_index, pair_needed, radius_needed, representative,
    shape_radius, row_shape, xi_shape, &nxi);

  // Gather ordered P*T partitions before any halo profile is refilled.
  covariance_halo_pt_map_3pcf pt_map;
  covariance_halo_pt_indices_3pcf(work, nunique_radius, radius_index, &pt_map);

  covariance_profile_plan_3pcf profile_plan;
  memset(&profile_plan, 0, sizeof(profile_plan));
  if (!in->large_area) {
    covariance_profile_plan_3pcf_prepare(in, nshape, representative,
      xi_shape, nxi, &profile_plan);
  }

  // In the large-area limit the connected terms use only each
  // estimator's zero-mode response H = int d^2u f(u). Quadratic H has a
  // direct Fourier expression below, so that branch never touches
  // displaced xi profiles or profile interpolation. Cubic H and P*T
  // still need the aperture profiles and their pair products. A finite
  // center window also needs every response transformed to the
  // survey multipoles q.
  const size_t radius_fourier = covariance_product_3pcf(nunique_radius,
    nmultipole);
  double* unique_filter = need_profiles
    ? calloc1d((int)radius_fourier) : NULL;
  double* window_filter = !in->large_area
    ? calloc1d((int)covariance_product_3pcf(nunique_radius, nwindow)) : NULL;

  for (int aperture_index=0; aperture_index<nunique_radius; aperture_index++) {
    if (need_profiles) {
      for (int multipole=0; multipole<nmultipole; multipole++) {
        unique_filter[(size_t)aperture_index*nmultipole + multipole] =
          covariance_filter_3pcf(in->ell[multipole],
            unique_radius[aperture_index]);
      }
    }
    if (!in->large_area) {
      for (int window_node=0; window_node<nwindow; window_node++) {
        window_filter[(size_t)aperture_index*nwindow + window_node] =
          covariance_filter_3pcf(in->window_ell[window_node],
            unique_radius[aperture_index]);
      }
    }
  }

  double* profile_fourier = need_profiles
    ? calloc1d((int)radius_fourier) : NULL;
  double* profile_real = need_profiles
    ? calloc1d((int)covariance_product_3pcf(nunique_radius, nradial)) : NULL;
  double* profile_window = !in->large_area
    ? calloc1d((int)covariance_product_3pcf(nfield, nwindow)) : NULL;
  double* shear = !in->large_area && nxi > 0
    ? calloc1d(in->nprofile) : NULL;
  double* nfw = calloc1d(nmultipole);
  double* nfw_square = calloc1d(nmultipole);
  double* nfw_window = !in->large_area
    ? calloc1d(nwindow) : NULL;
  double* field_lens = calloc1d(nfield);
  double* row_lens = calloc1d(nrow);
  double* product_pair = work->has_cubic
    ? calloc1d((int)covariance_product_3pcf(npair, nmultipole)) : NULL;
  double* product_real = work->has_cubic
    ? calloc1d((int)covariance_product_3pcf(npair, nradial)) : NULL;
  double* response_real = need_profiles
    ? calloc1d((int)covariance_product_3pcf(nshape, nradial)) : NULL;
  double* response_fourier = !in->large_area
    ? calloc1d((int)covariance_product_3pcf(nshape, nwindow)) : NULL;
  double* shape_zero = calloc1d(nshape);
  double* response_zero = calloc1d(nrow);
  double* window_measure = calloc1d(nwindow);

  for (int window_node=0; window_node<nwindow; window_node++) {
    window_measure[window_node] = in->window_ell[window_node]
      *in->window_dell[window_node]*(0.5*M_1_PI)
      *work->window_fourier[window_node];
  }

  covariance_halo_stage_3pcf stage = {
    .work = work,
    .in = in,
    .nfield = nfield,
    .nmultipole = nmultipole,
    .nradial = nradial,
    .nrow = nrow,
    .nwindow = nwindow,
    .nunique_radius = nunique_radius,
    .nshape = nshape,
    .nxi = nxi,
    .need_profiles = need_profiles,
    .matrix = matrix,
    .radius_index = radius_index,
    .radius_needed = radius_needed,
    .representative = representative,
    .shape_radius = shape_radius,
    .row_shape = row_shape,
    .xi_shape = xi_shape,
    .pair_needed = pair_needed,
    .pt_map = &pt_map,
    .profile_plan = &profile_plan,
    .unique_filter = unique_filter,
    .window_filter = window_filter,
    .profile_fourier = profile_fourier,
    .profile_real = profile_real,
    .profile_window = profile_window,
    .shear = shear,
    .nfw = nfw,
    .nfw_square = nfw_square,
    .nfw_window = nfw_window,
    .field_lens = field_lens,
    .row_lens = row_lens,
    .product_pair = product_pair,
    .product_real = product_real,
    .response_real = response_real,
    .response_fourier = response_fourier,
    .shape_zero = shape_zero,
    .response_zero = response_zero,
    .window_measure = window_measure,
    .terms = terms,
  };

  // Main halo traversal. The (redshift, mass) nodes are visited in one
  // fixed serial order; parallel workers appear only inside a node,
  // where each owns an output row or a table slice. One node's field
  // profiles are shared by every covariance cell before the next node
  // overwrites them, so memory stays independent of the number of
  // mass/redshift nodes.
  for (int iz=0; iz<work->nz; iz++) {
    const double chi = work->chi[iz];
    if (chi <= 0.0) {
      continue;
    }

    for (int aperture_index=0; aperture_index<nfield; aperture_index++) {
      field_lens[aperture_index] =
        work->lens[(size_t)in->field_source[aperture_index]*work->nz + iz];
    }

    for (int row=0; row<nrow; row++) {
      const int* fields = in->row_fields + (size_t)row*3;
      row_lens[row] = field_lens[fields[0]]*field_lens[fields[1]];
      if (1 == in->row_kind[row]) {
        row_lens[row] *= field_lens[fields[2]];
      }
    }

    for (int mass_index=0; mass_index<nmass; mass_index++) {
      const size_t node = (size_t)iz*nmass + mass_index;
      const double mass = in->mass[mass_index];
      // Amplitude of the halo's filtered angular profile: in the Phi
      // equation of COVARIANCE.md, Phi = (W/chi^2)(M/rho_m) u U, this
      // factor is (M/rho_m)/chi^2. The lensing weight W is attached per
      // field below, and u and U enter through the nfw/filter tables.
      const double amplitude = mass/(mean_density*chi*chi);
      // M200m radius: M = (4 pi/3)*200*rho_m*r200^3, so the 800 in the
      // denominator is 4*200.
      const double r200 = cbrt(3.0*mass/(800.0*M_PI*mean_density));
      // Expected halo count per steradian: dnu = chi^2 dchi dM dn/dM.
      // halo_number carries dM dn/dM; halo_measure adds chi^2 dchi.
      const double halo_number = in->dmass[mass_index]*work->abundance[node];
      const double halo_measure = work->dchi[iz]*chi*chi*halo_number;

      covariance_halo_node_profiles_3pcf(
        &stage, node, chi, amplitude, r200);

      covariance_halo_node_responses_3pcf(
        &stage, iz, node, halo_number);

      covariance_halo_node_covariance_3pcf(&stage, halo_measure);
    }
  }

  covariance_halo_squeezed_3pcf(work, window_measure, terms);

  free(profile_fourier);
  free(profile_real);
  free(profile_window);
  free(shear);
  free(nfw);
  free(nfw_square);
  free(nfw_window);
  free(field_lens);
  free(row_lens);
  free(product_pair);
  free(product_real);
  free(pt_map.row_entity);
  free(pt_map.entity_field);
  free(pt_map.entity_radius_pair);
  free(pt_map.contraction_index);
  free(pt_map.contraction_left);
  free(pt_map.contraction_right);
  free(pt_map.pt_contraction);
  free(response_real);
  free(response_fourier);
  free(response_zero);
  free(shape_zero);
  free(window_measure);
  free(radius_index);
  free(unique_radius);
  free(pair_needed);
  free(radius_needed);
  free(representative);
  free(shape_radius);
  free(row_shape);
  free(xi_shape);
  free(unique_filter);
  free(window_filter);
  covariance_profile_release_3pcf(&profile_plan);
}



// ============================================================================
// [SECTION] GAUSSIAN, BB AND P*B ASSEMBLERS
// ============================================================================

// Gaussian covariance of two quadratic rows i and j. Wick's theorem
// splits the four-field cumulant into two pairings, and each pairing
// joins one field of row i to one field of row j, so the covariance
// integrates the two kernels Q_i and Q_j against products of two
// spectra.
//
//   - Large-area limit: both pairings collapse onto one ell integral.
//   - Finite window: the two Fourier magnitudes stay independent, and
//     the window G at the closure vector ties them together. The second
//     Wick pairing reverses which of row j's legs receives which
//     vector; an unequal-radius Map^2 kernel changes under that
//     exchange, so the loop forms its swapped filter product.
//
// Parity. E and B spectra are diagonal in parity space. Shape noise
// supplies equal E and B spectra, and treating that noise as E-mode
// alone would bias every xi variance, so the B rows of each pairing are
// kept throughout.
//
// noise_mode = 1. For the sources a, b of row i and c, d of row j, the
// spectral products split by content, with C the lensing E spectrum
// and N the white shape-noise spectrum of a source pair:
//
//   CC  signal x signal   C_ac C_bd + C_ad C_bc
//   CN  signal x noise    C_ac N_bd + N_ac C_bd + C_ad N_bc + N_ad C_bc
//   NN  noise x noise     N_ac N_bd + N_ad N_bc
//
// This mode declares continuous xi annuli weighted uniformly by area,
// in the large-area limit; it exists for the accuracy of the dominant
// NN block. Let Jbar_i be row i's Bessel kernel (J0 for xi+, J4 for
// xi-) averaged over its annulus of area Omega_i. The Bessel functions
// form a complete set (completeness of the Hankel transform, the 2D
// Fourier transform of a radially symmetric function), so
//
//   int ell dell/(2*pi) Jbar_i Jbar_j = overlap/(Omega_i Omega_j),
//
// with overlap the area the two annuli share. The NN block then has the
// closed form
//
//   2 (N_ac N_bd + N_ad N_bc) overlap/(A Omega_i Omega_j),
//
// where the factor 2 adds the equal E and B noise pairings. The loop
// forms only CC and CN, and the closed form is added after it:
// evaluating a large finite-band NN inside the loop and subtracting it
// later would lose the small signal pieces to rounding.
//
// Between opposite xi parities the noise cancels, so only equal-kind
// cells receive the closed form. Every other Gaussian block keeps its
// finite-band filters.
//
// Parameters:
//   work - prepared kernels, spectra and window tables
//   i, j - the two quadratic rows (j >= i in the caller's triangle)
//
// Returns:
//   the Gaussian covariance of the cell (i, j)
static double covariance_gaussian_two_3pcf(
  const covariance_work_3pcf* work, // prepared kernels, spectra and windows
  int i, // first quadratic row
  int j // second quadratic row, j >= i
)
{
  const covariance_input_3pcf* in = work->in;
  const int nmultipole = in->nell;           // Fourier nodes
  const size_t ngeometry = work->ngeometry; // Fourier triangles
  const int* ai = in->row_fields + (size_t)i*3;
  const int* aj = in->row_fields + (size_t)j*3;
  const int source_a = in->field_source[ai[0]];
  const int source_b = in->field_source[ai[1]];
  const int source_c = in->field_source[aj[0]];
  const int source_d = in->field_source[aj[1]];
  const int both_shear = in->row_kind[i] >= 2 && in->row_kind[j] >= 2;
  const double bb_sign_i = 3 == in->row_kind[i] ? -1.0 : 1.0;
  const double bb_sign_j = 3 == in->row_kind[j] ? -1.0 : 1.0;

  double value = 0.0;
  for (int first_multipole=0; first_multipole<nmultipole; first_multipole++) {
    // Large-area limit: the window collapses the pairing onto opposite
    // equal Fourier vectors, both Wick pairings coincide, and a single
    // ell integral with the kernels at (q, q, pi) remains; dividing by
    // the area replaces the window G.
    if (in->large_area) {
      const double qi = work->quadratic_zero[(size_t)i*nmultipole +
        first_multipole];
      const double qj = work->quadratic_zero[(size_t)j*nmultipole +
        first_multipole];
      double spectra;
      // noise_mode = 1 forms CC and CN only; the closed-form NN of the
      // header is added once after this loop.
      if (both_shear && 1 == in->noise_mode) {
        const size_t ac = (size_t)source_a*work->nsource + source_c;
        const size_t bd = (size_t)source_b*work->nsource + source_d;
        const size_t ad = (size_t)source_a*work->nsource + source_d;
        const size_t bc = (size_t)source_b*work->nsource + source_c;
        const double cac = work->power[ac*nmultipole + first_multipole];
        const double cbd = work->power[bd*nmultipole + first_multipole];
        const double cad = work->power[ad*nmultipole + first_multipole];
        const double cbc = work->power[bc*nmultipole + first_multipole];
        spectra = cac*cbd + cad*cbc
          + cac*in->noise[bd] + in->noise[ac]*cbd
          + cad*in->noise[bc] + in->noise[ad]*cbc;
      } else {
        spectra = covariance_power_value_3pcf(work, source_a, source_c,
          first_multipole, 0)
            *covariance_power_value_3pcf(work, source_b, source_d,
              first_multipole, 0)
          + covariance_power_value_3pcf(work, source_a, source_d,
            first_multipole, 0)
            *covariance_power_value_3pcf(work, source_b, source_c,
              first_multipole, 0);
        if (both_shear) {
          spectra += bb_sign_i*bb_sign_j
            *(in->noise[(size_t)source_a*work->nsource + source_c]
                *in->noise[(size_t)source_b*work->nsource + source_d]
              + in->noise[(size_t)source_a*work->nsource + source_d]
                *in->noise[(size_t)source_b*work->nsource + source_c]);
        }
      }

      value += work->fourier_measure[first_multipole]*qi*qj*spectra/in->area;
      continue;
    }
    // Finite window: both Wick pairings keep their own spectra.
    // efirst joins (a,c) at vector q with (b,d) at vector p; esecond
    // joins (a,d) at q with (b,c) at p. The E spectra carry signal
    // plus noise (mode 0).
    for (int second_multipole=0; second_multipole<nmultipole;
      second_multipole++) {
      const double efirst = covariance_power_value_3pcf(work, source_a,
        source_c, first_multipole, 0)
        *covariance_power_value_3pcf(work, source_b, source_d,
          second_multipole, 0);
      const double esecond = covariance_power_value_3pcf(work, source_a,
        source_d, first_multipole, 0)
        *covariance_power_value_3pcf(work, source_b, source_c,
          second_multipole, 0);

      double bbspectra = 0.0;
      double mixedspectra = 0.0;
      if (both_shear) {
        // Pure-B rows of the two pairings: B spectra are noise alone
        // (mode 1). bb_sign flips xi- rows, whose kernel enters the B
        // sector with the opposite sign to E.
        bbspectra = bb_sign_i*bb_sign_j
          *(covariance_power_value_3pcf(work, source_a, source_c,
            first_multipole, 1)
              *covariance_power_value_3pcf(work, source_b, source_d,
                second_multipole, 1)
            + covariance_power_value_3pcf(work, source_a, source_d,
              first_multipole, 1)
              *covariance_power_value_3pcf(work, source_b, source_c,
                second_multipole, 1));
        // Mixed rows pair one E spectrum with one B spectrum, in both
        // orders. mixed_sign is the parity each row's EB kernel
        // acquires when the E and B legs swap between its two Fourier
        // arguments: odd for xi+ (its sine is of the relative angle
        // alone), even for xi-.
        const double mixed_sign_i = 2 == in->row_kind[i] ? -1.0 : 1.0;
        const double mixed_sign_j = 2 == in->row_kind[j] ? -1.0 : 1.0;
        mixedspectra = covariance_power_value_3pcf(work, source_a, source_c,
          first_multipole, 0)
            *covariance_power_value_3pcf(work, source_b, source_d,
              second_multipole, 1)
          + covariance_power_value_3pcf(work, source_a, source_d,
            first_multipole, 0)
            *covariance_power_value_3pcf(work, source_b, source_c,
              second_multipole, 1)
          + mixed_sign_i*mixed_sign_j
            *(covariance_power_value_3pcf(work, source_a, source_c,
              first_multipole, 1)
                *covariance_power_value_3pcf(work, source_b, source_d,
                  second_multipole, 0)
              + covariance_power_value_3pcf(work, source_a, source_d,
                first_multipole, 1)
                *covariance_power_value_3pcf(work, source_b, source_c,
                  second_multipole, 0));
      }

      // Angular sum at fixed (q, p): the window G at the closure side
      // ties the two magnitudes together.
      double angle_sum = 0.0;
      for (int angle=0; angle<in->nphi; angle++) {
        const size_t geometry_index = covariance_geometry_3pcf(in,
          first_multipole, second_multipole, angle);
        const size_t ii = (size_t)work->quadratic_index[i]*ngeometry +
          geometry_index;
        const size_t jj = (size_t)work->quadratic_index[j]*ngeometry +
          geometry_index;
        const double qi = work->quadratic[ii];
        const double qj = work->quadratic[jj];
        // The second pairing hands row j's legs the vectors in the
        // opposite order. An xi kernel and an equal-radius Map^2 kernel
        // are symmetric under that exchange (the estimator weighs its
        // two legs identically, and the kernel depends on the two
        // vectors only through exchange-symmetric combinations), so qj
        // already serves both pairings. Only an unequal-radius Map^2
        // kernel changes: its swapped filter product is formed here.
        const double swapped = 0 == in->row_kind[j]
          ? work->filters[(size_t)aj[0]*nmultipole + second_multipole]
              *work->filters[(size_t)aj[1]*nmultipole + first_multipole] : qj;
        const double mixed = work->quadratic_mixed[ii]
          *work->quadratic_mixed[jj];
        angle_sum += in->dphi[angle]*work->geometry_window[geometry_index]
          *(qi*(qj*(efirst + bbspectra) + swapped*esecond)
            + mixed*mixedspectra);
      }

      value += work->fourier_measure[first_multipole]
        *work->fourier_measure[second_multipole]
        *(0.5*M_1_PI)*angle_sum;
    }
  }

  // Closed-form NN block of noise_mode = 1 (see the function header).
  // Omega = pi (hi^2 - lo^2) is each row's annulus area and the overlap
  // is the area of the annulus intersection. Only equal xi kinds
  // receive it: between xi+ and xi- the E and B noise cancel.
  if (both_shear && 1 == in->noise_mode
    && in->row_kind[i] == in->row_kind[j]) {
    const double lo_i = in->theta_edges[(size_t)i*2];
    const double hi_i = in->theta_edges[(size_t)i*2 + 1];
    const double lo_j = in->theta_edges[(size_t)j*2];
    const double hi_j = in->theta_edges[(size_t)j*2 + 1];
    const double low = fmax(lo_i, lo_j);
    const double high = fmin(hi_i, hi_j);
    if (high > low) {
      const double area_i = M_PI*(hi_i - lo_i)*(hi_i + lo_i);
      const double area_j = M_PI*(hi_j - lo_j)*(hi_j + lo_j);
      const double overlap = M_PI*(high - low)*(high + low);
      const double noise = in->noise[(size_t)source_a*work->nsource + source_c]
          *in->noise[(size_t)source_b*work->nsource + source_d]
        + in->noise[(size_t)source_a*work->nsource + source_d]
          *in->noise[(size_t)source_b*work->nsource + source_c];
      value += 2.0*noise*overlap/(in->area*area_i*area_j);
    }
  }

  return value;
}


// P*B cross-covariance of one quadratic row with one cubic row. After
// mean subtraction the five-field cumulant leaves nine positional
// choices:
//
//   - Six cross choices connect one leg of the quadratic estimator to
//     one leg of the cubic estimator through the two-point function P.
//     The cubic estimator's remaining two legs are already integrated
//     into S, which leaves two Fourier vectors and their relative
//     angle.
//   - Three internal choices close one pair of the cubic estimator's
//     legs into its coincident K(0), while the two quadratic fields and
//     the remaining cubic field span the full bispectrum triangle.
//
// The compensated filters remove the internal choices only in the
// large-area limit, so a finite window keeps them.
//
// Parameters:
//   work      - prepared kernels, spectra, S and bispectrum tables
//   quadratic - the Map^2 or xi row
//   cubic     - the Map^3 row
//
// Returns:
//   the P*B covariance of the (quadratic, cubic) cell
static double covariance_pb_3pcf(
  const covariance_work_3pcf* work, // prepared kernels, spectra, S and B tables
  int quadratic, // the Map^2 or xi row
  int cubic // the Map^3 row
)
{
  const covariance_input_3pcf* in = work->in;
  const int nfield = in->nfield;         // field labels
  const int nmultipole = in->nell;           // Fourier nodes
  const int nsource = work->nsource;           // source bins
  const size_t ngeometry = work->ngeometry; // Fourier triangles
  const int* quadratic_fields = in->row_fields + (size_t)quadratic*3;
  const int* cubic_fields = in->row_fields + (size_t)cubic*3;

  double value = 0.0;
  for (int first_multipole=0; first_multipole<nmultipole; first_multipole++) {
    // Large-area limit: compensation leaves only the six cross
    // choices, the kernel collapses to (q, q, pi), and every factor
    // sits at the same magnitude q. left picks the quadratic leg that
    // P joins (the other leg's source becomes S's separated leg), and
    // right picks the cubic leg, which keeps its filter at q.
    if (in->large_area) {
      const double qe = work->quadratic_zero[(size_t)quadratic*nmultipole +
        first_multipole];
      double partitions = 0.0;
      for (int left=0; left<2; left++) {
        const int source = in->field_source[quadratic_fields[1 - left]];
        for (int right=0; right<3; right++) {
          const int b0 = cubic_fields[(right + 1)%3];
          const int b1 = cubic_fields[(right + 2)%3];
          partitions += work->filters[(size_t)cubic_fields[right]*nmultipole
            + first_multipole]
            *covariance_power_value_3pcf(work,
              in->field_source[quadratic_fields[left]],
                in->field_source[cubic_fields[right]], first_multipole, 0)
            *work->bspec[covariance_bspec_3pcf(work, b0, b1, source,
              first_multipole)];
        }
      }
      value += work->fourier_measure[first_multipole]*qe*partitions/in->area;
      continue;
    }

    for (int second_multipole=0; second_multipole<nmultipole;
      second_multipole++) {
      double angle_sum = 0.0;
      for (int angle=0; angle<in->nphi; angle++) {
        const size_t geometry_index = covariance_geometry_3pcf(in,
          first_multipole, second_multipole, angle);
        const double qe = work->quadratic[
          (size_t)work->quadratic_index[quadratic]*ngeometry + geometry_index];
        // The choice that joins the quadratic row's second leg uses the
        // kernel with its legs exchanged. As in the Gaussian assembler,
        // an xi kernel and an equal-radius Map^2 kernel are symmetric
        // under that exchange, so qe serves both; only an
        // unequal-radius Map^2 forms a swapped filter product.
        const double swapped = 0 == in->row_kind[quadratic]
          ? work->filters[(size_t)quadratic_fields[0]*nmultipole +
            second_multipole]
              *work->filters[(size_t)quadratic_fields[1]*nmultipole +
                first_multipole] : qe;
        // Six cross choices: P joins quadratic_fields[left] to
        // cubic_fields[right] at the first vector q, where the cubic leg
        // keeps its filter; the cubic row's other two fields enter S at
        // the second vector p, with the remaining quadratic source as
        // the separated leg.
        double partitions = 0.0;
        for (int left=0; left<2; left++) {
          const int source = in->field_source[quadratic_fields[1 - left]];
          const double kernel = 0 == left ? qe : swapped;
          for (int right=0; right<3; right++) {
            const int b0 = cubic_fields[(right + 1)%3];
            const int b1 = cubic_fields[(right + 2)%3];
            partitions += kernel*work->filters[(size_t)cubic_fields[right]
              *nmultipole + first_multipole]
              *covariance_power_value_3pcf(work,
                in->field_source[quadratic_fields[left]],
                  in->field_source[cubic_fields[right]], first_multipole, 0)
              *work->bspec[covariance_bspec_3pcf(work, b0, b1, source,
                second_multipole)];
          }
        }

        // Three internal choices: one pair of the cubic row closes into
        // its coincident K(0); the two quadratic fields and the
        // remaining cubic field form the bispectrum triangle, with that
        // field's filter on the closure side.
        for (int remaining=0; remaining<3; remaining++) {
          const int b0 = cubic_fields[(remaining + 1)%3];
          const int b1 = cubic_fields[(remaining + 2)%3];
          const int sa = in->field_source[quadratic_fields[0]];
          const int sb = in->field_source[quadratic_fields[1]];
          const int sc = in->field_source[cubic_fields[remaining]];
          const int triple_index = work->triple_index[((size_t)sa*nsource +
            sb)*nsource + sc];
          partitions += qe*work->pair_zero[(size_t)b0*nfield + b1]
            *work->closure_filters[(size_t)cubic_fields[remaining]*ngeometry
              + geometry_index]
            *work->bispectrum[(size_t)triple_index*ngeometry + geometry_index];
        }
        angle_sum += in->dphi[angle]*work->geometry_window[geometry_index]
          *partitions;
      }

      value += work->fourier_measure[first_multipole]
        *work->fourier_measure[second_multipole]
        *(0.5*M_1_PI)*angle_sum;
    }
  }
  return value;
}


// Gaussian and BB covariance of two cubic rows, evaluated in real space.
//
// Derivation. Both estimators average over their center positions
// inside the survey. For statistically stationary fields, the
// correlation of a field at one center with a field at the other
// depends only on the offset r between the centers, and is exactly the
// transformed two-point function K(r) of the section head.
//
// The survey window supplies the density of center pairs at each
// offset (covariance_window_3pcf), so every disconnected term becomes
// one radial integral of products of K factors against that pair
// density:
//
//   - Gaussian: Wick pairing of the six fields with no pair inside a
//     single estimator gives six all-cross choices, a product of three
//     cross K(r) factors for each way of matching the legs. A finite
//     window keeps nine more one-cross choices: each estimator closes
//     one internal pair, contributing its coincident K(0), and a single
//     cross K(r) connects the remaining legs.
//   - BB: after the product of the two estimator means is removed, nine
//     splits into two field triples remain, each the product of two
//     B_ab|c factors.
//
// All positional choices are kept even when field labels repeat.
//
// Parameters:
//   work     - prepared K and B tables
//   i, j     - the two cubic rows (j >= i in the caller's triangle)
//   gaussian - out: Gaussian term of the cell
//   bb       - out: BB term of the cell
static void covariance_cubic_disconnected_3pcf(
  const covariance_work_3pcf* work, // prepared K and B tables
  int i, // first cubic row
  int j, // second cubic row, j >= i
  double* gaussian, // out: Gaussian term of the cell
  double* bb // out: BB term of the cell
)
{
  const covariance_input_3pcf* in = work->in;
  const int nfield = in->nfield; // field labels
  const int nradial = in->nr;     // center-separation nodes
  const int nmultipole = in->nell;   // Fourier nodes
  const int* first_fields = in->row_fields + (size_t)i*3;
  const int* second_fields = in->row_fields + (size_t)j*3;
  const int permutations[6][3] = {{0,1,2},{0,2,1},{1,0,2},
    {1,2,0},{2,0,1},{2,1,0}};

  *gaussian = 0.0;
  *bb = 0.0;

  // Gaussian term: quadrature over the center offset r. radial_measure
  // already contains 2*pi*r*dr times the center-pair density.
  for (int radial_node=0; radial_node<nradial; radial_node++) {
    double density = 0.0;
    // Each of the six permutations pairs all three legs of row i
    // with distinct legs of row j. Multiply one K(r) per pair.
    for (int first_choice=0; first_choice<6; first_choice++) {
      double product = 1.0;
      for (int leg=0; leg<3; leg++) {
        product *= work->pair[((size_t)first_fields[leg]*nfield
          + second_fields[permutations[first_choice][leg]])*nradial +
            radial_node];
      }
      density += product;
    }

    // Nine one-cross choices survive only under a finite window; the
    // compensated filters remove them in the large-area limit. Each
    // estimator closes one internal pair at K(0), and one cross K(r)
    // joins the two remaining legs.
    if (!in->large_area) {
      for (int first_choice=0; first_choice<3; first_choice++) {
        const double left = work->pair_zero[
          (size_t)first_fields[(first_choice + 1)%3]*nfield
          + first_fields[(first_choice + 2)%3]];
        for (int second_choice=0; second_choice<3; second_choice++) {
          density += left*work->pair[((size_t)first_fields[first_choice]
            *nfield + second_fields[second_choice])*nradial + radial_node]
            *work->pair_zero[(size_t)second_fields[(second_choice + 1)%3]
              *nfield + second_fields[(second_choice + 2)%3]];
        }
      }
    }

    *gaussian += work->radial_measure[radial_node]*density;
  }

  // BB term: pair the two B factors over the nine leg splits into
  // field triples. The large-area branch contracts the S tables
  // directly in Fourier space; the finite window contracts the
  // real-space B tables over the center offset.
  for (int first_choice=0; first_choice<3; first_choice++) {
    const int a0 = first_fields[(first_choice + 1)%3];
    const int a1 = first_fields[(first_choice + 2)%3];
    for (int second_choice=0; second_choice<3; second_choice++) {
      const int b0 = second_fields[(second_choice + 1)%3];
      const int b1 = second_fields[(second_choice + 2)%3];
      if (in->large_area) {
        for (int multipole=0; multipole<nmultipole; multipole++) {
          *bb += work->fourier_measure[multipole]/in->area
            *work->filters[(size_t)first_fields[first_choice]*nmultipole +
              multipole]
            *work->filters[(size_t)second_fields[second_choice]*nmultipole +
              multipole]
            *work->bspec[covariance_bspec_3pcf(work, a0, a1,
              in->field_source[second_fields[second_choice]], multipole)]
            *work->bspec[covariance_bspec_3pcf(work, b0, b1,
              in->field_source[first_fields[first_choice]], multipole)];
        }
      } else {
        *bb += covariance_dot_3pcf(nradial, work->radial_measure,
          work->breal + covariance_breal_3pcf(in, a0, a1,
            second_fields[second_choice], 0),
          work->breal + covariance_breal_3pcf(in, b0, b1,
            first_fields[first_choice], 0));
      }
    }
  }
}



// ============================================================================
// [SECTION] DRIVER: VALIDATION, DISPATCH AND SYMMETRIZATION
// ============================================================================

// Free every workspace table. Pointers an option never allocated are
// still NULL from the initial memset, and free(NULL) does nothing.
static void covariance_release_3pcf(
  covariance_work_3pcf* work // workspace whose tables are freed
)
{
  free(work->lens);
  free(work->triples);
  free(work->triple_index);
  free(work->filters);
  free(work->closure_filters);
  free(work->power);
  free(work->bispectrum);
  free(work->bspec);
  free(work->breal);
  free(work->pair);
  free(work->pair_zero);
  free(work->radial_measure);
  free(work->fourier_measure);
  free(work->window_fourier);
  free(work->geometry_window);
  free(work->quadratic);
  free(work->quadratic_mixed);
  free(work->quadratic_index);
  free(work->quadratic_representative);
  free(work->pair_window);
  free(work->j0_radial);
  free(work->j0_fourier);
  free(work->j0_window);
  free(work->j2_profile);
  free(work->quadratic_zero);
  free(work->radial_volume);
  free(work->sigma2);
  free(work->abundance);
  free(work->bias);
  free(work->concentration);
  free(work->response_bias);
}


// Public driver: validate the request, prepare the workspace, fill the
// mean and the six covariance term slabs, and symmetrize. The refusal
// checks below name the estimators this implementation does not cover,
// so a caller learns which physical assumption failed rather than
// receiving a silently wrong matrix.
void covariance_physical_3pcf(
  const physics_model_3pcf* model, // immutable matter/source model
  const covariance_input_3pcf* input, // physical and numerical definitions
  double* mean, // out: model mean of each data row [nrow]
  double* terms // out: the six covariance terms [6,nrow,nrow]
)
{
  if (!(model && input && mean && terms)) {
    log_fatal("physical 3pcf covariance: missing model, input or output");
    exit(1);
  }
  int pixel_count;
  physics_window_samples_3pcf(model, &pixel_count);
  if (!(0 == pixel_count)) {
    log_fatal("physical 3pcf covariance: pixel-smoothed means require a "
      "separately matched covariance");
    exit(1);
  }
  // The engine reads the estimator selector only here. Only
  // estimator = 0 is implemented: the full-filter aperture estimator,
  // whose map statistics apply the complete compensated filter around
  // every center. A finite side-angle-side triangle selection
  // (finite-SAS) defines a different estimator whose covariance is not
  // implemented here.
  if (!(0 == input->estimator)) {
    log_fatal("physical 3pcf covariance: finite-triangle or catalogue-mask "
      "covariance is not this estimator");
    exit(1);
  }
  if (!(0 == input->ia_model)) {
    log_fatal("physical 3pcf covariance: nonlinear IA connected covariance "
      "requires additional cumulants");
    exit(1);
  }
  if (!(0 == input->noise_mode
        || 1 == input->noise_mode)) {
    log_fatal("physical 3pcf covariance: noise_mode must select finite-band "
      "(0) or uniform-area xi noise (1)");
    exit(1);
  }
  if (!(0 == input->noise_mode
        || (1 == input->large_area && NULL != input->theta_edges))) {
    log_fatal("physical 3pcf covariance: analytic xi noise requires "
      "large_area=1 and exact theta_edges");
    exit(1);
  }
  if (!(1 == input->center_window
        || 2 == input->center_window)) {
    log_fatal("physical 3pcf covariance: choose a circle or square center "
      "window");
    exit(1);
  }
  if (!(input->nell > 0
        && input->nwindow > 0
        && input->nphi > 0
        && input->nr > 0
        && input->nprofile >= 3
        && input->nk > 0
        && input->nmass > 0
        && input->nfield > 0
        && input->nrow > 0
        && input->ntheta > 0
        && isfinite(input->area) && input->area > 0.0)) {
    log_fatal("physical 3pcf covariance: invalid covariance dimensions or "
      "area");
    exit(1);
  }

  if (!(input->ell && input->dell && input->window_ell
        && input->window_dell && input->phi && input->dphi
        && input->radius && input->dr && input->profile_radius
        && input->k && input->dk && input->mass && input->dmass
        && input->field_source && input->field_radius && input->row_kind
        && input->row_fields && input->theta && input->theta_weight
        && input->noise)) {
    log_fatal("physical 3pcf covariance: missing required input array");
    exit(1);
  }
  const int nrow = input->nrow; // covariance rows
  const int nmultipole = input->nell; // Fourier nodes
  const size_t matrix = covariance_product_3pcf(nrow, nrow);
  const size_t term_count = covariance_product_3pcf(6, matrix);
  memset(terms, 0, sizeof(double)*term_count);

  // Check every row's field roles before any field offset is built: an
  // xi leg must be unfiltered (R = 0), and an aperture leg needs a
  // positive filter radius.
  for (int row=0; row<nrow; row++) {
    const int kind = input->row_kind[row];
    if (!(kind >= 0
          && kind <= 3)) {
      log_fatal("physical 3pcf covariance: invalid row kind");
      exit(1);
    }
    const int nleg = 1 == kind ? 3 : 2;
    for (int leg=0; leg<nleg; leg++) {
      const int field = input->row_fields[(size_t)row*3 + leg];
      if (!(field >= 0
            && field < input->nfield)) {
        log_fatal("physical 3pcf covariance: row field index out of range");
        exit(1);
      }
      if (!(kind >= 2 ? 0.0 == input->field_radius[field]
            : input->field_radius[field] > 0.0)) {
        log_fatal("physical 3pcf covariance: xi legs require R=0; aperture "
          "legs require positive R");
        exit(1);
      }
    }
    if (kind >= 2) {
      if (1 == input->noise_mode) {
        const double lower = input->theta_edges[(size_t)row*2];
        const double upper = input->theta_edges[(size_t)row*2 + 1];
        if (!(isfinite(lower)
              && isfinite(upper)
              && lower > 0.0
              && upper > lower)) {
          log_fatal("physical 3pcf covariance: analytic xi noise requires "
            "positive ordered bin edges");
          exit(1);
        }
        for (int angle_node=0; angle_node<input->ntheta; angle_node++) {
          const double theta = input->theta[(size_t)row*input->ntheta +
            angle_node];
          if (!(theta >= lower
                && theta <= upper)) {
            log_fatal("physical 3pcf covariance: xi quadrature node lies "
              "outside declared analytic-noise bin");
            exit(1);
          }
        }
      }
      double weight = 0.0;
      for (int angle_node=0; angle_node<input->ntheta; angle_node++) {
        const size_t index = (size_t)row*input->ntheta + angle_node;
        if (!(input->theta[index] > 0.0
              && input->theta_weight[index] >= 0.0)) {
          log_fatal("physical 3pcf covariance: xi separations must be "
            "positive and bin weights nonnegative");
          exit(1);
        }
        if (!(input->profile_radius[input->nprofile - 1]
              >= input->radius[input->nr - 1] + 0.5*input->theta[index])) {
          log_fatal("physical 3pcf covariance: profile_radius must cover "
            "radius_max + theta_max/2");
          exit(1);
        }
        weight += input->theta_weight[index];
      }
      if (!(fabs(weight - 1.0) < 1.0e-10)) {
        log_fatal("physical 3pcf covariance: xi bin weights must sum to one");
        exit(1);
      }
    }
  }

  covariance_work_3pcf work;
  memset(&work, 0, sizeof(work));
  work.model = model;
  work.in = input;
  covariance_prepare_3pcf(&work);

  // Fill the mean of every row; one worker owns a row. The means omit
  // the known additive Gaussian-noise bias of the quadratic rows:
  // subtracting a deterministic constant leaves every covariance term
  // unchanged.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int row=0; row<nrow; row++) {
    const int* fields = input->row_fields + (size_t)row*3;
    double value = 0.0;
    if (1 == input->row_kind[row]) {
      // A cubic estimator is symmetric under permuting its three legs.
      // Averaging the three choices of separated leg keeps that
      // symmetry exact under a finite numerical quadrature.
      for (int leg_choice=0; leg_choice<3; leg_choice++) {
        const int first_label = fields[(leg_choice + 1)%3];
        const int second_label = fields[(leg_choice + 2)%3];
        const int third_label = fields[leg_choice];
        for (int multipole=0; multipole<nmultipole; multipole++) {
          value += work.fourier_measure[multipole]
            *work.filters[(size_t)third_label*nmultipole + multipole]
            *work.bspec[covariance_bspec_3pcf(&work, first_label, second_label,
              input->field_source[third_label], multipole)]/3.0;
        }
      }
    } else {
      const int first_label = input->field_source[fields[0]];
      const int second_label = input->field_source[fields[1]];
      for (int multipole=0; multipole<nmultipole; multipole++) {
        value += work.fourier_measure[multipole]
          *work.quadratic_zero[(size_t)row*nmultipole + multipole]
          *work.power[((size_t)first_label*work.nsource + second_label)
            *nmultipole + multipole];
      }
    }
    mean[row] = value;
  }

  // Dispatch the disconnected terms; one worker owns an upper-triangle
  // row. Two cubic rows fill the Gaussian and BB slabs; two quadratic
  // rows fill the Gaussian slab; a mixed cell fills only P*B, because
  // the three-field cumulant of zero-mean Gaussian fields vanishes
  // identically, so a quadratic and a cubic estimator have no Gaussian
  // covariance.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int i=0; i<nrow; i++) {
    for (int j=i; j<nrow; j++) {
      const size_t cell = (size_t)i*nrow + j;
      if (1 == input->row_kind[i] && 1 == input->row_kind[j]) {
        covariance_cubic_disconnected_3pcf(&work, i, j,
          terms + cell, terms + matrix + cell);
      } else if (1 != input->row_kind[i] && 1 != input->row_kind[j]) {
        terms[cell] = covariance_gaussian_two_3pcf(&work, i, j);
      } else {
        const int quadratic = 1 == input->row_kind[i] ? j : i;
        const int cubic = 1 == input->row_kind[i] ? i : j;
        terms[3*matrix + cell] = covariance_pb_3pcf(&work, quadratic, cubic);
      }
    }
  }

  covariance_halo_terms_3pcf(&work, terms);

  // Every term was filled on the upper triangle only. Check that each
  // cell is finite (one invalid physical table would otherwise
  // propagate silently) and mirror it, so each slab returns as a full
  // symmetric matrix.
  for (int term=0; term<6; term++) {
    for (int i=0; i<nrow; i++) {
      for (int j=i; j<nrow; j++) {
        const double value = terms[(size_t)term*matrix + (size_t)i*nrow + j];
        if (!(isfinite(value))) {
          log_fatal("physical 3pcf covariance: nonfinite covariance term; "
            "inspect physical inputs and grids");
          exit(1);
        }
        terms[(size_t)term*matrix + (size_t)j*nrow + i] = value;
      }
    }
  }

  covariance_release_3pcf(&work);
}
