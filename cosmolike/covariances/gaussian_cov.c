#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stddef.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include "gaussian_cov.h"
#include "log.c/src/log.h"
#include "simde/x86/sse2.h"
#include "simde/x86/fma.h"
#include "cosmolike/basics.h"


// SIMD (single instruction, multiple data) applies one arithmetic
// operation to several numbers at once. Each number occupies a vector
// position called a lane. v2d is a 128-bit vector of two doubles, lane 0
// and lane 1. This note serves every SIMD loop of the file; each loop's
// own comment says what its lanes hold. The AVX2 path also uses v4d for
// four independent columns or four angular recurrence nodes.
//
// simde_mm_ names 128-bit operations and simde_mm256_ names 256-bit ones;
// "pd" means packed doubles. SIMDe translates each call into
// the matching x86 SSE2/FMA instruction, the NEON instruction on 64-bit
// ARM (Apple silicon), or portable C when neither is available.
// set_pd(high, low) takes lane 1 first; set1_pd copies one value into
// both lanes; setzero_pd gives [0, 0].
//
// The lanes usually hold two separate outputs (two covariance columns,
// two multipoles, two radial shells or two angular bins) and are never
// added. One exception: realspace_operator_cov splits one bin integral
// into even and odd quadrature nodes and adds the two lane subtotals
// once, in a fixed order, after the node loop.
//
// A fused multiply-add evaluates a*b + c exactly and rounds once; a
// separate multiply and add rounds twice, so the last bit can differ.
// The two-lane fused calls round as follows:
//
//   fmadd_pd(a, b, c) = a*b + c: one rounding with native x86 FMA and on
//     arm64 (vfmaq_f64); an x86 build without FMA rounds a*b, then the sum.
//   fmsub_pd(a, b, c) = a*b - c: one rounding only with native x86 FMA.
//     Elsewhere, arm64 included, SIMDe evaluates sub_pd(mul_pd(a, b), c):
//     the product is rounded, then the difference.
//
// The last bits can therefore differ between x86 and arm64. On one
// machine they do not depend on the number of threads.
// The native AVX2 branch uses the shared four-lane cosmo_fmadd4 and
// cosmo_fmsub4 helpers. ARM64 uses the two-lane branch with NEON.
//
// loadu/storeu (u for unaligned) accept the address of any double. The
// two-lane calls access two doubles; four-lane calls access four.



// ============================================================================
// GAUSSIAN COVARIANCE AT INTEGER MULTIPOLES
// ============================================================================

// ---------------------------------------------------------------------------
// Covariance of two angular power spectra C_AB and C_CD at the same ell.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Wick's theorem (Isserlis' theorem): a Gaussian four-point expectation
// separates into products of two-point expectations. Subtracting
// <C_AB><C_CD> leaves two pairings: AC with BD, and AD with BC. For one
// integer ell, their covariance is
//
//   G_AB,CD(ell) = [(C_AC + N_AC)(C_BD + N_BD)
//                + (C_AD + N_AD)(C_BC + N_BC)] / [(2 ell + 1) fsky].
//
// There are 2 ell + 1 spherical-harmonic modes on the full sky. The
// fsky approximation (fsky = survey area / 4 pi, the observed fraction
// of the sky) reduces their number in proportion to survey area; it does
// not describe general mask-induced coupling between multipoles.
// This is Krause & Eifler (2017), arXiv:1601.05779, Appendix A, with
// integer multipoles (Delta ell = 1; Eq. 28 in the arXiv v1 text).
//
// C is signal only, with any shear transfer factors already applied.
// N is white noise in the observed field: 1/n for number density and
// sigma_component^2/n for shear, where n is per steradian. Noise has no
// extra shear transfer factor. For independent catalogs N_AC vanishes
// unless A and C denote the same field. All four signal spectra are
// required, even if some pairs are excluded from the data vector.
//
// A real-space calculation requests only CC + CN + NC here and adds
// pure noise from pair counts. Summing white-noise NN to a finite ell
// cutoff poorly represents its sharply localized angular covariance.
// Expand the products explicitly: subtracting NN from (C+N)(C+N) loses
// small signal terms through rounding when noise dominates.
//
// Code map, at ell = ell_min + node:
//   signal                    = C_AC C_BD + C_AD C_BC              (CC)
//   mixed_ac_bd + mixed_ad_bc = C_AC N_BD + N_AC C_BD
//                             + C_AD N_BC + N_AD C_BC         (CN + NC)
//   pure_noise                = N_AC N_BD + N_AD N_BC                (NN)
//                               (zero when include_noise_noise = 0)
//   mode_count                = (2 ell + 1) fsky
//
// Parameters:
//   ell_min, nell - the multipoles ell = ell_min, ..., ell_min + nell - 1;
//                   array index node holds ell = ell_min + node
//   fsky          - survey area / (4 pi), in (0, 1]
//   cross_spectra - rows AC, BD, AD, BC, each [nell] on that ell grid.
//                   Signed cross-spectra are allowed.
//   cross_noise   - [4] white-noise powers N_AC, N_BD, N_AD, N_BC in the
//                   normalization of C (1/n or sigma_component^2/n)
//   include_noise_noise - 0 omits NN (real-space split); 1 includes NN
//                   for harmonic band powers
//   gaussian      - output [nell], overwritten, distinct from all inputs,
//                   in the squared units of the input spectra
//
// Cache invalidation:
// No cache or allocation. The caller supplies current spectra and noise.
//
// Thread safety:
// No global state and no lazy table reads, so no serial warm-up is needed.
// A standalone call distributes multipoles among workers.
//
// Inside an active parallel region (a team of more than one thread, where
// omp_in_parallel() is true), the calling worker computes this entire
// block into its own output and starts no nested team; other workers can
// compute different observable blocks. An inactive enclosing region (for
// example one whose if clause is false) still lets this call start its
// own team.
// ---------------------------------------------------------------------------
void gaussian_wick_cov(
    const int ell_min,                  // first integer multipole
    const int nell,                     // number of consecutive multipoles
    const double fsky,                  // survey area / (4 pi)
    const double* const* cross_spectra, // rows AC, BD, AD, BC
    const double* cross_noise,          // white noise in the same order
    const int include_noise_noise,      // 0 omits NN, 1 includes NN
    double* gaussian                    // output harmonic covariance
  )
{
  if (ell_min < 0
      || nell < 1
      || !isfinite(fsky)
      || fsky <= 0.0
      || fsky > 1.0
      || (0 != include_noise_noise
          && 1 != include_noise_noise)) {
    log_fatal("gaussian_wick_cov needs ell_min >= 0, nell > 0, "
              "finite 0 < fsky <= 1, and include_noise_noise = 0 or 1");
    exit(1);
  }

  // --- 1. NAME THE FOUR SPECTRA USED BY THE TWO WICK PAIRINGS ---

  // The order is AC, BD, AD, BC; these can include cross-bin spectra
  // absent from the data vector. Each row spans the same ell grid.
  const double* restrict cl_ac = cross_spectra[0];
  const double* restrict cl_bd = cross_spectra[1];
  const double* restrict cl_ad = cross_spectra[2];
  const double* restrict cl_bc = cross_spectra[3];

  // White noise is independent of ell and vanishes for distinct catalogs.
  const double noise_ac = cross_noise[0];
  const double noise_bd = cross_noise[1];
  const double noise_ad = cross_noise[2];
  const double noise_bc = cross_noise[3];

  // Fourier covariance retains NN; real-space covariance adds its exact
  // pair-count contribution later instead of summing a truncated NN tail.
  double pure_noise = 0.0;
  if (include_noise_noise) {
    pure_noise = noise_ac*noise_bd + noise_ad*noise_bc;
  }

  // --- 2. COMBINE SIGNAL AND NOISE AT EACH MULTIPOLE ---

  // Gaussian fluctuations connect the two measured spectra through AC*BD
  // and AD*BC. Noise contributes to those same pairings when fields coincide.
  // Averaging more independent modes reduces the covariance, which explains
  // the division by fsky*(2*ell+1).
  //
  // In this approximation different ell values do not couple, so one worker
  // can compute each ell independently. One iteration handles
  // ell = ell_min + node and writes only gaussian[node]; nothing is summed
  // across iterations. The four input rows may coincide for auto spectra;
  // the output is separate. The if clause opens a team only when no active
  // parallel region encloses this call.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int node=0; node<nell; node++) {
    // Keep CC and the two CN+NC contributions explicit. This avoids
    // recovering small signal terms by subtracting a large NN afterward.
    const double signal = cl_ac[node]*cl_bd[node] + cl_ad[node]*cl_bc[node];
    const double mixed_ac_bd = cl_ac[node]*noise_bd + noise_ac*cl_bd[node];
    const double mixed_ad_bc = cl_ad[node]*noise_bc + noise_ad*cl_bc[node];

    // The survey samples approximately fsky*(2 ell+1) independent modes.
    const double mode_count = (2.0*(ell_min + (double) node) + 1.0)*fsky;

    gaussian[node] = (signal + mixed_ac_bd + mixed_ad_bc + pure_noise)
                    /mode_count;
  }
}


// ============================================================================
// PROJECTION INTO ANGULAR BINS OR MULTIPOLE BANDS
// ============================================================================

// ---------------------------------------------------------------------------
// Apply a left and a right linear binning operator to diagonal G(ell).
//
// PHYSICAL DERIVATION & LOGIC FLOW
// If measured rows are x_i = sum_ell K_left[i][ell] C(ell) and
// y_j = sum_ell' K_right[j][ell'] C'(ell'), linearity gives
//
//   Cov(x_i, y_j) = sum_ell sum_ell' K_left[i][ell]
//                   Cov(C(ell), C'(ell')) K_right[j][ell'].
//
// gaussian_wick_cov supplies Cov(C(ell), C'(ell')) = G(ell) delta_ell,ell'
// (different multipoles are uncorrelated), so the Kronecker delta removes
// the sum over ell':
//
//   Cov(x_i, y_j) = sum_ell K_left[i][ell] G(ell) K_right[j][ell].
//
// For real-space correlations K contains the bin-averaged spherical
// kernel and its (2 ell + 1)/(4 pi) normalization. For Fourier bands K
// contains normalized band weights. No extra weights or ell spacing are
// inserted here. In particular this is a sum over integers, not an
// integral on a logarithmic ell grid. The spherical real-space operators
// are described by Friedrich et al. (2021), arXiv:2012.08568, Section 4.
//
// First form weighted_left[i][ell] = K_left[i][ell] G(ell). This product
// is shared by every right-hand bin and need only be computed once.
// Then each matrix element is one dot product of two contiguous rows.
//
// The contraction needs only a shared index and a diagonal weight, so it
// serves other terms too. connected_matrix_cov (later in this file) passes
// radial shells in place of ell, catalog pair windows as the operators,
// and as the weight the projected matter trispectrum (the connected
// four-point function of the density in Fourier space) times its radial
// measure. "ell" and "multipole" below then mean that shared node index.
//
// Parameters:
//   nleft, nright, nell - strictly positive array dimensions
//   kernel_left, kernel_right - row pointers; physical rows have nell values
//   gaussian - harmonic covariance [nell], including whichever noise terms
//              the caller requested from gaussian_wick_cov
//   weighted_left - scratch [nleft][min(nell,
//     GAUSSIAN_PROJECT_ELL_TILE_COV)], reused by the caller
//   covariance - output [nleft][nright], overwritten, in the units of G
//                times those of both operators (the real-space and band
//                operators are dimensionless)
//
// All rows must use the same multipole grid, including its first ell.
// Scratch and output must not overlap each other or any input. Their rows
// must also be disjoint: different workers can write different rows.
// Read-only input rows may coincide. Row pointers allow padded rows
// (unused memory between consecutive rows).
//
// Cache invalidation:
// No static cache. Geometry owners retain kernels and scratch across calls.
//
// Thread safety:
// No global state and no lazy table reads, so no serial warm-up is needed.
// A standalone call distributes output tiles among workers. Inside an
// active parallel region that distributes observable blocks, each worker
// instead handles all tiles of its own block with private scratch, and no
// nested team is started.
//
// In a standalone call, each tile's weighting team ends before its
// projection team reads the scratch. Nested calls run both stages on the
// caller's worker. Each output resumes in increasing ell order.
// ---------------------------------------------------------------------------
void gaussian_project_cov(
    const int nleft,                    // left bin count
    const int nright,                   // right bin count
    const int nell,                     // multipole count
    const double* const* kernel_left,   // left projection rows
    const double* const* kernel_right,  // right projection rows
    const double* gaussian,             // harmonic covariance
    double* const* weighted_left,       // caller-owned weighted rows
    double* const* covariance           // out: binned covariance block
  )
{
  if (nleft < 1
      || nright < 1
      || nell < 1) {
    log_fatal("gaussian_project_cov needs positive nleft, nright and nell");
    exit(1);
  }

  // A tile bounds the caller's weighted scratch independently of nell.
  enum { ell_tile = GAUSSIAN_PROJECT_ELL_TILE_COV };
  for (int ell_start=0; ell_start<nell;) {
    const int ell_end = nell-ell_start < ell_tile ? nell : ell_start+ell_tile;
    const int ell_count = ell_end-ell_start;

    // --- 1. WEIGHT EACH LEFT OPERATOR ONCE ---

    // Each covariance entry sums K_left*G*K_right over ell. The product
    // K_left*G is identical for all right bins, so compute it once per left
    // row and reuse it. Workers write separate scratch rows; G is shared.
    // One iteration fills this tile of a weighted row with independent
    // products; nothing is summed in this stage.
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int left=0; left<nleft; left++) {
      const double* restrict kernel = kernel_left[left];
      double* restrict weighted = weighted_left[left];

      for (int node=0; node<ell_count; node++) {
        weighted[node] = kernel[ell_start+node]*gaussian[ell_start+node];
      }
    }

    // --- 2. PROJECT GROUPS OF FOUR LEFT AND FOUR RIGHT BINS ---

    // A four-by-four group shares kernel reads among sixteen outputs. Each
    // vector holds distinct right-bin results, not pieces of one ell sum.
    // Thus every result still adds its terms in increasing node order,
    // node = 0, 1, 2, ..., starting at the grid's first multipole, exactly
    // as the scalar loop does. There is no sum across vector lanes and no
    // reduction across OpenMP workers.
    enum { tile_rows = 4 }; // rows per group; four independent columns

    // Transforming both observables requires every left/right bin pairing.
    // Group four bins on each side so a loaded kernel value can contribute to
    // several entries before moving to the next ell. One worker owns all
    // sixteen sums in that group.
    //
    // Each SIMD lane accumulates one covariance entry; adding lanes would
    // mix different measured angular bins.
    // collapse(2) merges the left-group and right-group loops into one list
    // of (left group, right group) tiles; schedule(static) hands each worker
    // a contiguous share of that list.
    // scalar: for each valid left bin i and right bin j, start at zero
    // for the first ell tile or resume C[i][j], then add the left weight
    // times right kernel at each ell in increasing order. A SIMD lane
    // owns one column; repeated edge columns are never stored.
    #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
    for (int left=0; left<nleft; left+=tile_rows) {
      // Pair this group of left bins with every group of right bins. The
      // SIMD lanes produce distinct covariance columns, never a combined sum.
      for (int right=0; right<nright; right+=4) {
        // The last group can have fewer than four columns. Repeating its
        // final valid kernel keeps every read in bounds; unused results are
        // discarded below. The same rule covers a partial group of rows.
        const int right1 = right+1 < nright ? right+1 : nright-1;
        const int right2 = right+2 < nright ? right+2 : nright-1;
        const int right3 = right+3 < nright ? right+3 : nright-1;
        const double* restrict kernel0 = kernel_right[right];
        const double* restrict kernel1 = kernel_right[right1];
        const double* restrict kernel2 = kernel_right[right2];
        const double* restrict kernel3 = kernel_right[right3];

        // Scalar equivalent for every valid output (i,j): start at zero
        // for the first ell tile, otherwise resume covariance[i][j]; then
        // add weighted_left[i][node-ell_start]*kernel_right[j][node] for
        // each increasing node. Each SIMD lane owns one such sum, and the
        // repeated edge rows and columns are discarded after the tile.
#if defined(SIMDE_X86_AVX2_NATIVE)
        // Four columns occupy four independent lanes; the ell sums keep
        // their original order. Repeated edge rows and columns are dropped.
        const double* weighted_rows[tile_rows];
        v4d vtotals[tile_rows];
        for (int row=0; row<tile_rows; row++) {
          const int index = left+row < nleft ? left+row : nleft-1;
          weighted_rows[row] = weighted_left[index];
          if (0 == ell_start) {
            // Start all four independent column sums at zero.
            vtotals[row] = simde_mm256_setzero_pd();
          } else {
            // Resume those columns in lane order after the prior ell tile.
            vtotals[row] = simde_mm256_set_pd(
                covariance[index][right3], covariance[index][right2],
                covariance[index][right1], covariance[index][right]);
          }
        }
        // scalar: each valid (left row, right column) adds its own
        // weighted_left*kernel_right term at this increasing ell node.
        for (int node=ell_start; node<ell_end; node++) {
          // Load four right-bin kernels at this multipole into columns 0..3.
          const v4d vkernels = simde_mm256_set_pd(kernel3[node],
              kernel2[node], kernel1[node], kernel0[node]);
          for (int row=0; row<tile_rows; row++) {
            // Copy this left-bin weight to its four right-column lanes.
            const v4d vweight = simde_mm256_set1_pd(
                weighted_rows[row][node-ell_start]);
            // Add this multipole to each column's separate running sum.
            vtotals[row] = cosmo_fmadd4(vweight, vkernels, vtotals[row]);
          }
        }
#else
        // One left weight multiplies all four right kernels at this ell.
        // Each row therefore needs two independent two-column accumulators.
        const double* weighted_rows[tile_rows]; // weighted left rows of group
        v2d vtotals_low[tile_rows];  // per row: sums of columns 0 and 1
        v2d vtotals_high[tile_rows]; // per row: sums of columns 2 and 3

        // Scalar equivalent for one valid output entry (i,j) in this block,
        // with i = left+row and j = right+column (row, column = 0..3):
        //   total = 0 == ell_start ? 0.0 : covariance[i][j];
        //   for (int node=ell_start; node<ell_end; node++) {
        //     total = fma(weighted_left[i][node-ell_start],
        //                 kernel_right[j][node], total);
        //   }
        //   covariance[i][j] = total;
        // The left weight already contains the harmonic covariance, so this
        // sum also transforms the other measurement into its bin.
        //
        // The SIMD block evaluates sixteen such entries together, one sum per
        // lane, in the same multipole order: vtotals_low[row] holds columns 0
        // and 1 in lanes 0 and 1, and vtotals_high[row] columns 2 and 3.

        // Start each sum at zero. Later tiles resume the previous sum
        // after the implicit barrier, including at partial edge groups.
        for (int row=0; row<tile_rows; row++) {
          // Row left+row, or the last valid row when the group is partial;
          // a repeated row is computed but never stored.
          const int index = left+row < nleft ? left+row : nleft-1;
          weighted_rows[row] = weighted_left[index];

          if (0 == ell_start) {
            // Start columns 0 and 1 of this row at zero.
            vtotals_low[row] = simde_mm_setzero_pd();
            // Start columns 2 and 3 at zero as well.
            vtotals_high[row] = simde_mm_setzero_pd();
          } else {
            // set_pd(high, low): restore columns 1/0 and 3/2 to their
            // original lanes before continuing the ell sum in this tile.
            vtotals_low[row] = simde_mm_set_pd(
              covariance[index][right1], covariance[index][right]);
            // Resume columns 2 and 3 in the matching high lanes.
            vtotals_high[row] = simde_mm_set_pd(
              covariance[index][right3], covariance[index][right2]);
          }
        }

        // Walk the multipoles once for this block. Read its four right
        // kernels, then update all left rows; each SIMD lane accumulates
        // weighted_left*kernel_right for its own covariance column.
        // scalar: at each node, for row = 0..3 and column = 0..3,
        //   total[row][column] = fma(weighted_rows[row][node-ell_start],
        //                            kernel_right[right+column][node],
        //                            total[row][column]);
        for (int node=ell_start; node<ell_end; node++) {
          // scalar: k[column] = kernel_right[right+column][node], column 0..3
          // (an edge group repeats its last valid row).
          // set_pd(high, low), lane 1 first: lane 0 = kernel0[node] and lane
          // 1 = kernel1[node], the right-bin operators of columns 0 and 1 at
          // this multipole. Two 128-bit vectors (columns 0/1 and 2/3) avoid
          // splitting a 256-bit value on machines with 128-bit registers.
          const v2d vkernels_low = simde_mm_set_pd(
            kernel1[node], kernel0[node]);

          // set_pd again, lane 1 first: lane 0 = kernel2[node] and lane 1 =
          // kernel3[node], the right-bin operators of columns 2 and 3.
          const v2d vkernels_high = simde_mm_set_pd(
            kernel3[node], kernel2[node]);

          // At this ell, one left-bin weight updates four covariance entries.
          // Two SIMD vectors hold columns 0/1 and 2/3, with independent sums.
          for (int row=0; row<tile_rows; row++) {
            const double* restrict weighted = weighted_rows[row];

            // scalar: w = weighted[node-ell_start],
            // the left operator already multiplied by the harmonic
            // covariance. set1_pd copies this one number into both lanes,
            // because both columns of a vector share the same left row.
            const v2d vweight = simde_mm_set1_pd(weighted[node-ell_start]);

            // scalar, for columns 0 and 1 (lanes 0 and 1):
            //   total[row][column] = fma(w, kernel_right[right+column][node],
            //                            total[row][column]);
            // fmadd_pd(x, y, z) = x*y + z lane by lane, one rounding as the
            // scalar fma (rounding rules in the SIMD note at the top of this
            // file). No lane is added to a different lane.
            vtotals_low[row] = simde_mm_fmadd_pd(
              vweight, vkernels_low, vtotals_low[row]);

            // fmadd_pd again, for columns 2 and 3 (lanes 0 and 1 of the
            // second vector), the same scalar update as above; the two column
            // sums stay apart.
            vtotals_high[row] = simde_mm_fmadd_pd(
              vweight, vkernels_high, vtotals_high[row]);
          }
        }
#endif

        // Copy the completed SIMD sums into the valid output rows and
        // columns. Repeated edge inputs contributed only discarded lanes.
        // scalar: covariance[left+row][right+column] = total[row][column]
        // for every tile offset (row, column) with left + row < nleft and
        // right + column < nright; the loop bounds below drop the
        // repeated edge rows and columns.
        for (int row=0;
             row<tile_rows
             && left+row<nleft;
             row++) {
          double results[4]; // the four column totals of this left row

#if defined(SIMDE_X86_AVX2_NATIVE)
          // Copy the four right-column totals into output order.
          simde_mm256_storeu_pd(results, vtotals[row]);
#else
          // storeu_pd writes lane 0 to results[0] and lane 1 to results[1]:
          // the entries (left+row, right) and (left+row, right+1). The
          // unaligned form needs two valid doubles but no 16-byte alignment.
          simde_mm_storeu_pd(results, vtotals_low[row]);

          // storeu_pd writes the second vector to results[2] and results[3]:
          // the entries (left+row, right+2) and (left+row, right+3). The
          // offset address results+2 needs no vector alignment either.
          simde_mm_storeu_pd(results+2, vtotals_high[row]);
#endif

          // Keep only the columns that exist in the output matrix.
          for (int column=0;
               column<4
               && right+column<nright;
               column++) {
            covariance[left+row][right+column] = results[column];
          }
        }
      }
    }
    ell_start = ell_end;
  }
}


// ============================================================================
// PURE NOISE FROM ANGULAR PAIR COUNTS
// ============================================================================

// ---------------------------------------------------------------------------
// Angular area available for ordered pairs in a uniform survey.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Place the first object anywhere in the footprint, of solid angle
// area_sr. Its partners at separations between theta_low and theta_high
// fill a ring of solid angle
//
//   A_ring = 2 pi (cos(theta_low) - cos(theta_high)) = 2 pi Delta_x,
//
// where 2 pi comes from the partner's azimuth around the first object.
//
// Multiplying by survey area gives the pair area A_pair = area_sr A_ring
// in sr^2. With densities n_A and n_B per steradian, n_A n_B A_pair is the
// expected ordered pair count; an auto-catalog pair occurs twice in this
// count. On the full sky (area_sr = 4 pi), A_pair = 8 pi^2 Delta_x;
// mask_pair_area_cov returns the same value for a full-sky mask.
//
// This neglects survey edges, where part of the ring falls outside the
// footprint. A mask or measured random-pair count must replace this area
// at the caller, not be silently normalized here.
//
// The equivalent sine product avoids subtracting two numbers close to one
// for small angular separations, which matters for narrow small-angle bins:
//
//   cos(a) - cos(b) = 2 sin((a+b)/2) sin((b-a)/2).
//
// Code map, with a = theta_low_rad and b = theta_high_rad:
// midpoint = (a+b)/2 and half_width = (b-a)/2, so
//   area_sr*4 pi sin(midpoint) sin(half_width) = area_sr*2 pi*Delta_x.
//
// Parameters:
//   area_sr        - survey solid angle in sr, in (0, 4 pi]
//   theta_low_rad  - lower separation in radians, >= 0
//   theta_high_rad - upper separation in radians, in (theta_low_rad, pi]
//
// Returns: ordered-pair area in sr^2.
//
// Cache invalidation: no cache.
// Thread safety: pure scalar calculation, callable from any thread.
// ---------------------------------------------------------------------------
double annulus_pair_area_cov(
    const double area_sr,               // survey solid angle in sr
    const double theta_low_rad,         // lower separation in radians
    const double theta_high_rad         // upper separation in radians
  )
{
  if (!isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI
      || !isfinite(theta_low_rad)
      || !isfinite(theta_high_rad)
      || theta_low_rad < 0.0
      || theta_high_rad > M_PI
      || theta_high_rad <= theta_low_rad) {
    log_fatal("annulus_pair_area_cov needs finite 0 < area_sr <= 4 pi "
              "and 0 <= theta_low_rad < theta_high_rad <= pi");
    exit(1);
  }

  // Delta_x = 2 sin(midpoint) sin(half_width). The factor 4 pi below is
  // the ring's azimuthal 2 pi times the 2 of this identity.
  const double midpoint = 0.5*(theta_high_rad + theta_low_rad);
  const double half_width = 0.5*(theta_high_rad - theta_low_rad);
  return area_sr*4.0*M_PI*sin(midpoint)*sin(half_width);
}


// ---------------------------------------------------------------------------
// Pure-noise covariance of two correlation estimators in the same theta bin.
//
// Catalogs are independent, though their redshift distributions can overlap.
// fields[] contains catalog IDs in order A,B,C,D. Give each catalog one
// unique ID across both lens and source samples; reuse that ID whenever
// the same catalog appears again. For gamma_t, A and C must be lens
// catalogs and B and D source catalogs.
// N_g = 1/n_g and N_s = sigma_component^2/n_s, with densities per sr.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Without clustering, the estimator of one bin averages over the
// N_pair = n_A n_B A_pair expected ordered pairs, A_pair = pair_area_sr2.
// For w, Poisson statistics give the pair count a variance equal to its
// mean, so the noise variance is 1/N_pair.
//
// For shear, each pair term contains randomly oriented ellipticity
// components, each of variance sigma_component^2, and averaging N_pair
// such terms divides their variance by N_pair. Written with N = 1/n or
// sigma_component^2/n, both cases give, per measured shear component,
//
//   pair_variance = N_A N_B / A_pair.
//
// With the catalog Kronecker deltas direct = delta_AC delta_BD and
// exchanged = delta_AD delta_BC (the two booleans in the code), this gives
//
//   w,       w       : (direct + exchanged) pair_variance
//   gamma_t, gamma_t :  direct              pair_variance
//   xi_+,    xi_+    : 2 (direct + exchanged) pair_variance
//   xi_-,    xi_-    : the same as xi_+, xi_+
//   any other pair   : 0
//
// Why each estimator pair takes the factor in the table above:
//
// - w with w: the direct pairing (A=C, B=D) finds the same pairs in both
//   estimators; the exchanged pairing (A=D, B=C) finds them with the roles
//   reversed. For an auto-correlation both hold: the two orderings of one
//   physical pair are one measurement, and the factor two converts the
//   ordered count into distinct pairs, N_unordered = N_ordered/2.
//
// - gamma_t with gamma_t: one shear component is measured, and only the
//   direct lens-lens/source-source pairing contributes. The exchanged
//   pairing would correlate a position (count) factor with a randomly
//   oriented, zero-mean ellipticity, so it vanishes, even when the lens
//   and source samples are the same catalog.
//
// - xi_+ with xi_+, or xi_- with xi_-: the tangential and cross components
//   each contribute the same variance, so the w expression doubles.
//
// - xi_+ with xi_-: the two component contributions enter with opposite
//   signs and cancel.
//
// - any other mixed pair: one estimator holds a zero-mean ellipticity with
//   no partner in the other, so independent catalogs give zero pure noise.
//
// This is the pair-count form of the sampling terms in Friedrich et al.
// (2021), arXiv:2012.08568, Sections 6.10.1--6.10.3. For auto shear it
// gives 4 sigma_component^4 / N_ordered. A paper that defines the
// dispersion sigma_e^2 = 2 sigma_component^2 as the sum of both component
// variances writes the same number as sigma_e^4 / N_ordered; N_s here
// must always use the per-component value.
//
// Parameters:
//   probe_left, probe_right - one of the four probe_cov enum values
//   fields - [A,B,C,D] catalog IDs, all nonnegative
//   noise_ab - [N_A,N_B], finite and nonnegative: 1/n_g for a lens
//              catalog, sigma_component^2/n_s for a source catalog
//   pair_area_sr2 - positive ordered-pair area in sr^2, from
//                   annulus_pair_area_cov or mask_pair_area_cov; it must
//                   not be halved for unordered pairs
// Returns: dimensionless covariance for the same angular bin. For disjoint
// angular bins the caller inserts zero. Overlapping angular bins need
// their overlap pair counts and are not covered by this diagonal-bin
// convention.
// Cache invalidation: no cache. Thread safety: no shared state.
// ---------------------------------------------------------------------------
double gaussian_noise_pair_cov(
    const enum probe_cov probe_left,    // left estimator
    const enum probe_cov probe_right,   // right estimator
    const int* fields,                  // A, B, C, D catalog IDs
    const double* noise_ab,             // N_A and N_B
    const double pair_area_sr2          // angular ordered-pair area
  )
{
  if (probe_left < XI_PLUS_COV
      || probe_left > W_THETA_COV
      || probe_right < XI_PLUS_COV
      || probe_right > W_THETA_COV
      || !isfinite(pair_area_sr2)
      || pair_area_sr2 <= 0.0
      || !isfinite(noise_ab[0])
      || !isfinite(noise_ab[1])
      || noise_ab[0] < 0.0
      || noise_ab[1] < 0.0
      || fields[0] < 0
      || fields[1] < 0
      || fields[2] < 0
      || fields[3] < 0) {
    log_fatal("gaussian_noise_pair_cov needs supported probes, nonnegative "
              "field IDs, finite nonnegative noise and positive pair area");
    exit(1);
  }

  // Different estimators share no pure noise: xi_+ against xi_- cancels,
  // and every other mixed pair has an unpaired zero-mean ellipticity.
  if (probe_left != probe_right) {
    return 0.0;
  }

  // Noise correlates repeated measurements of the same objects. Each
  // boolean below is a product of two catalog Kronecker deltas: the
  // direct pairing checks A=C and B=D; the exchanged one checks A=D, B=C.
  const int direct = fields[0] == fields[2]
                     && fields[1] == fields[3];
  const int exchanged = fields[0] == fields[3]
                        && fields[1] == fields[2];

  // N_A N_B / A_pair: the variance of one pair term (1 for counts and
  // sigma_component^2 for each ellipticity factor) divided by the expected
  // number of ordered pairs n_A n_B A_pair, per measured shear component.
  const double pair_variance = noise_ab[0]*noise_ab[1]/pair_area_sr2;

  // gamma_t: one shear component and only the direct lens/source pairing.
  if (probe_left == GAMMA_T_COV) {
    return direct*pair_variance;
  }

  // w: both catalog pairings and no shear component.
  if (probe_left == W_THETA_COV) {
    return (direct + exchanged)*pair_variance;
  }

  // xi_+ or xi_-: both pairings, times the two shear components.
  return 2.0*(direct + exchanged)*pair_variance;
}


// ---------------------------------------------------------------------------
// Assemble the Gaussian covariance of every measured pair of catalogs.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// A measured spectrum AB correlates with CD through two Wick contractions:
// C_AC*C_BD + C_AD*C_BC. The internal spectra include every catalog pair,
// even a pair excluded from the measured data vector. Independent catalog
// noise enters a crossed spectrum only when its two field IDs coincide.
// For observables r = AB and s = CD, gaussian_wick_cov returns
//
//   G_rs(ell) = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
//               / [(2 ell+1) fsky],       fsky = area_sr/(4 pi),
//
// diagonal in ell: in this approximation different multipoles do not
// couple. A measured row is linear in its spectrum,
// x_(r,i) = sum_ell K_(p_r,i)(ell) C_AB(ell), with K the bin operator of
// the probe p_r of observable r. The covariance is therefore the
// both-sides contraction (gaussian_project_cov)
//
//   Cov[(r,i),(s,j)] = sum_ell K_(p_r,i)(ell) G_rs(ell) K_(p_s,j)(ell),
//
// which is O_r G_rs O_s^T with a diagonal G_rs.
//
// Each bin operator averages the harmonic covariance into an angular bin
// or a Fourier band. In real space the white-noise tail extends beyond any
// finite ell_max: integrate signal and mixed noise here, then add the exact
// pure-noise pair-count expression on equal bins (gaussian_noise_pair_cov).
// A Fourier band has finite support and includes all three terms in its
// harmonic integral.
//
// For xi+ and xi- the B-mode Wick term is added with sign +1 for equal
// probes and -1 for xi+ with xi-.
//
// WORK OWNERSHIP AND THREADS
// A task owns an observable block (r <= s) and its transpose. One OpenMP
// team shares the flat task list; each worker reuses private scratch.
// Inside that active team the helpers find omp_in_parallel() true and
// start no nested team, so the calling worker computes its whole block.
//
// The C projection keeps its SIMD arithmetic and ordered multipole sums
// whatever the team size. With one observable the if clause leaves the
// region inactive (one thread); omp_in_parallel() is then false and the
// helpers distribute multipoles and bins themselves. No kernel, covariance
// formula or task loop lives in the interfaces.
//
// Inputs use the units and row shapes in gaussian_cov.h. The output has
// observable first, bin second (row r*nbin + i), and is overwritten in
// full. Both triangles receive the same number, without averaging or
// repairing eigenvalues.
// ---------------------------------------------------------------------------
void gaussian_matrix_cov(
    const int nell,                       // consecutive integer multipoles
    const int nfield,                     // lens plus source catalogs
    const int nobs,                       // measured catalog pairs
    const int nbin,                       // angular or Fourier bins
    const int* rows,                      // flat [nobs,3] (probe,A,B)
    const double* const* spectra,         // [nfield*nfield,nell], signal
    const double* const* b_spectra,       // optional BB rows, NULL for E only
    const double* noise,                  // [nfield], white noise powers
    const double* const* kernels,         // [4*nbin,nell], or [nbin,nell]
    const int ell_min,                    // first input multipole
    const double area_sr,                 // common footprint area
    const double* pair_area,              // [nbin] sr^2, NULL for Fourier
    const int realspace,                  // exact real-space pure noise
    double* const* output                 // [nobs*nbin,nobs*nbin]
  )
{
  if (nell < 1
      || nfield < 1
      || nobs < 1
      || nbin < 1
      || ell_min < 0
      || !isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI
      || (realspace != 0 && realspace != 1)
      || NULL == rows || NULL == spectra || NULL == noise
      || NULL == kernels || NULL == output
      || (realspace && NULL == pair_area)
      || (uint64_t) nfield*nfield > INT_MAX
      || (uint64_t) nobs*nbin > INT_MAX
      || nobs > INT_MAX/3
      || nbin > INT_MAX/4) {
    log_fatal("gaussian_matrix_cov needs valid axes, area and input arrays");
    exit(1);
  }
  // Any rejection in the Wick or exact-pair-noise helpers must happen
  // before the outer OpenMP team. The signal and operator values retain
  // their signed inputs and established summation order.
  for (int field=0; field<nfield; field++) {
    if (!isfinite(noise[field]) || noise[field] < 0.0) {
      log_fatal("gaussian_matrix_cov needs finite nonnegative noise");
      exit(1);
    }
  }
  for (int pair=0; pair<nfield*nfield; pair++) {
    if (NULL == spectra[pair]
        || (NULL != b_spectra && NULL == b_spectra[pair])) {
      log_fatal("gaussian_matrix_cov needs populated spectrum rows");
      exit(1);
    }
  }
  const int noperator = realspace ? 4*nbin : nbin;
  for (int row=0; row<noperator; row++) {
    if (NULL == kernels[row]) {
      log_fatal("gaussian_matrix_cov needs populated operator rows");
      exit(1);
    }
  }
  for (int row=0; row<nobs; row++) {
    const int probe = rows[3*row];
    const int first = rows[3*row+1];
    const int second = rows[3*row+2];
    if ((realspace && (probe < XI_PLUS_COV || probe > W_THETA_COV))
        || first < 0 || first >= nfield
        || second < 0 || second >= nfield) {
      log_fatal("gaussian_matrix_cov has an invalid probe or field ID");
      exit(1);
    }
  }
  for (int bin=0; bin<nbin; bin++) {
    if (realspace &&
        (!isfinite(pair_area[bin]) ||
        pair_area[bin] <= 0.0)) {
      log_fatal("gaussian_matrix_cov needs positive finite pair areas");
      exit(1);
    }
  }
  for (int row=0; row<nobs*nbin; row++) {
    if (NULL == output[row]) {
      log_fatal("gaussian_matrix_cov needs populated output rows");
      exit(1);
    }
  }

  // --- 1. ENUMERATE DISTINCT OBSERVABLE BLOCKS ---

  // Cov(AB,CD)=Cov(CD,AB), so only blocks with first <= second are
  // computed. The flat list holds (first, second) in tasks[2*task] and
  // tasks[2*task+1]. A flat triangle gives each worker similar numbers of
  // blocks; a loop over triangular rows would be unbalanced.
  if ((size_t) nobs*((size_t) nobs+1)/2 > INT_MAX/2) {
    log_fatal("Gaussian covariance: observable pair count exceeds int range");
    exit(1);
  }
  const int ntask = (int) ((size_t) nobs*((size_t) nobs+1)/2);
  int* tasks = malloc(2*(size_t) ntask*sizeof(int)); // two row IDs per task
  if (NULL == tasks) {
    log_fatal("Gaussian covariance: cannot allocate observable pairs");
    exit(1);
  }
  int task = 0; // next unfilled task

  for (int first=0; first<nobs; first++) {
    for (int second=first; second<nobs; second++) {
      tasks[2*task] = first;
      tasks[2*task+1] = second;
      task++;
    }
  }

  // --- 2. PROJECT COMPLETE BLOCKS WITH PRIVATE SCRATCH ---

  // Every task reads the same spectra/operators but writes disjoint cells:
  // its block and that block's transpose. Keeping a complete ell sum on one
  // worker makes results independent of thread count. For a single
  // observable the if clause leaves this region inactive, and the C
  // helpers parallelize its bins instead.
  //
  // Each worker's private scratch, reused by all its tasks:
  //   harmonics[0] - the E-mode G(ell), later combined (also named harmonic)
  //   harmonics[1] - the B-mode G(ell)
  //   weighted     - K_left*G of one block
  //   block        - the projected nbin-by-nbin result
  // Allocate the slots before the team so allocation failure has one
  // serial caller. An inactive one-task team needs only slot zero.
  int workers = 1;
#ifdef _OPENMP
  if (nobs > 1) {
    workers = omp_get_max_threads();
  }
#endif
  const int tile = GAUSSIAN_PROJECT_ELL_TILE_COV;
  double*** harmonic_work = (double***) malloc3d(workers, 2, nell);
  double*** weighted_work = (double***) malloc3d(
      workers, nbin, nell < tile ? nell : tile);
  double*** block_work = (double***) malloc3d(workers, nbin, nbin);
  #pragma omp parallel if(nobs > 1)
  {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double** harmonics = harmonic_work[worker]; // E and B Wick power
    double* harmonic = harmonics[0]; // combined angular covariance
    double** weighted = weighted_work[worker];
    double** block = block_work[worker]; // one projected block

    // Shear blocks may need two Wick spectra. Give each block to one worker.
#if defined(SIMDE_X86_AVX2_NATIVE)
    #pragma omp for schedule(guided)
#else
    #pragma omp for schedule(static)
#endif
    for (int index=0; index<ntask; index++) {
      const int first = tasks[2*index]; // left observable
      const int second = tasks[2*index+1]; // right observable
      const int a = rows[3*first+1]; // first field of AB
      const int b = rows[3*first+2]; // second field of AB
      const int c = rows[3*second+1]; // first field of CD
      const int d = rows[3*second+2]; // second field of CD
      const int left_probe = realspace ? rows[3*first] : 0; // operator role
      const int right_probe = realspace ? rows[3*second] : 0; // role for CD
      const int fields[4] = {a, b, c, d}; // pure-noise catalog IDs
      const double noise_ab[2] = {noise[a], noise[b]}; // AB white powers
      const double cross_noise[4] = { // AC,BD,AD,BC in Wick order
        a == c ? noise[a] : 0.0,
        b == d ? noise[b] : 0.0,
        a == d ? noise[a] : 0.0,
        b == c ? noise[b] : 0.0
      };
      const double* cross[4] = { // contiguous ell rows, without copying
        spectra[a*nfield+c],
        spectra[b*nfield+d],
        spectra[a*nfield+d],
        spectra[b*nfield+c]
      };

      // G_rs(ell) of the E modes (or scalar fields) into harmonic, with
      // fsky = area_sr/(4 pi). The flag !realspace keeps the pure-noise
      // product NN only for Fourier bands; real space adds it below from
      // pair counts.
      gaussian_wick_cov(ell_min, nell, area_sr/(4.0*M_PI), cross,
          cross_noise, !realspace, harmonic);
      if (realspace
          && NULL != b_spectra
          && left_probe <= XI_MINUS_COV
          && right_probe <= XI_MINUS_COV) {
        // xi+ measures EE+BB; xi- measures EE-BB. With parity-symmetric
        // fields EB vanishes, so their Gaussian covariances add with the
        // product of these signs: G^EE + sign*G^BB, with sign = +1 for
        // equal probes and -1 for xi+ with xi-.
        //
        // Shape-noise BB*BB is already in the analytic pair term below, so
        // add only BB signal and B-noise: the C^BB C^BB and mixed C^BB N
        // terms (flag 0 omits NN). Shape noise is the same for E and B
        // modes, so cross_noise serves both calls.
        const double* cross_b[4] = {
          b_spectra[a*nfield+c],
          b_spectra[b*nfield+d],
          b_spectra[a*nfield+d],
          b_spectra[b*nfield+c]
        };
        gaussian_wick_cov(ell_min, nell, area_sr/(4.0*M_PI), cross_b,
            cross_noise, 0, harmonics[1]);
        const double sign = left_probe == right_probe ? 1.0 : -1.0;

        // scalar: for (int ell=0; ell<nell; ell++) {
        //           harmonic[ell] += sign*harmonics[1][ell];
        //         }
        // Here ell is a column index: column ell holds multipole
        // ell_min+ell. sign*G^BB is exact (sign is +1 or -1), so the
        // addition is the only rounding and the scalar tail gives the same
        // double as the vector lanes. Lane 0 and lane 1 hold two adjacent
        // multipoles and are never added to each other.

        // vsign = [sign, sign]: set1 copies the xi sign product to both lanes.
        const simde__m128d vsign = simde_mm_set1_pd(sign);

        // Two adjacent columns per step while both exist (ell+1 < nell);
        // an odd nell leaves one column for the scalar remainder below.
        int ell = 0;
        for (; ell+1<nell; ell+=2) {
          // ve = [G^EE at column ell, at column ell+1]: loadu reads
          // harmonic[ell] and harmonic[ell+1] from ordinary storage.
          const simde__m128d ve = simde_mm_loadu_pd(harmonic+ell);

          // vb = [G^BB at column ell, at ell+1]: load harmonics[1][ell] and
          // harmonics[1][ell+1] into matching lanes (loadu).
          const simde__m128d vb = simde_mm_loadu_pd(harmonics[1]+ell);

          // vchange = sign*G^BB: mul applies the xi sign to each B
          // contribution independently; a product with +1 or -1 is exact.
          const simde__m128d vchange = simde_mm_mul_pd(vsign, vb);

          // vtotal = G^EE + sign*G^BB: add combines E and signed B without
          // mixing the two multipoles, one rounding per lane.
          const simde__m128d vtotal = simde_mm_add_pd(ve, vchange);

          // storeu writes lane 0 to harmonic[ell] and lane 1 to
          // harmonic[ell+1], the harmonic projection input; no vector
          // alignment is needed.
          simde_mm_storeu_pd(harmonic+ell, vtotal);
        }

        // scalar remainder: the last column of an odd nell.
        if (ell < nell) {
          harmonic[ell] += sign*harmonics[1][ell];
        }
      }

      // Both-sides contraction of this block (gaussian_project_cov):
      // block[i][j] = sum_ell K_left[i][ell] G(ell) K_right[j][ell], with K
      // the operator rows of each observable's probe (kernels+probe*nbin;
      // probe 0 for Fourier bands). weighted is this worker's K_left*G
      // scratch. Inside the team the helper runs on this worker alone and
      // sums each entry in increasing ell.
      gaussian_project_cov(nbin, nbin, nell, kernels+left_probe*nbin,
          kernels+right_probe*nbin, harmonic, weighted, block);

      if (realspace) {
        // Distinct angular bins do not share pure pair noise. Its diagonal
        // includes the entire white tail, rather than truncating at ell_max.
        // gaussian_noise_pair_cov returns the exact pair-count value, zero
        // unless the probes and catalogs match.
        for (int bin=0; bin<nbin; bin++) {
          block[bin][bin] += gaussian_noise_pair_cov(
              left_probe, right_probe, fields, noise_ab, pair_area[bin]);
        }
      }

      // Copy the block to rows first*nbin+left and columns
      // second*nbin+right, and mirror it into the transpose. Only this task
      // writes these cells.
      //
      // A diagonal observable block needs only its bin triangle: it is
      // symmetric mathematically, but block[left][right] and
      // block[right][left] round their products differently. Choose that
      // triangle explicitly, so reversed products never overwrite it.
      for (int left=0; left<nbin; left++) {
        const int start = first == second ? left : 0; // distinct bin pair
        for (int right=start; right<nbin; right++) {
          const int i = first*nbin+left; // complete matrix row
          const int j = second*nbin+right; // complete matrix column
          output[i][j] = block[left][right];
          output[j][i] = block[left][right];
        }
      }
    }
  }
  free(harmonic_work);
  free(weighted_work);
  free(block_work);
  free(tasks);
}

// ---------------------------------------------------------------------------
// Add catalog windows to the angularly projected matter trispectrum.
//
// Observable r measures fields A,B and carries W_r=W_A*W_B in each radial
// shell; p_r is its probe (statistic). The connected covariance after the
// angular transforms is
//
//   C[(r,i),(s,j)] = sum_node W_r W_s T[p_r*nbin+i,p_s*nbin+j] measure,
//
// with T the matter trispectrum already transformed to the angular bins.
//
// T is common to all catalog pairs with the same probe IDs and angular
// bins. Compute measure*T once for that angular block, then integrate all
// its catalog combinations using the existing SIMD projection. The measure
// contains dchi/(area*f_K^6). No abundance or bias approximation is added;
// the windows carry any linear bias.
//
// For one angular block this is W_p diag(measure*T) W_q^T: the same
// both-sides contraction as the Gaussian case, with radial nodes in place
// of multipoles and catalog windows in place of bin operators.
//
// Only blocks with left probe <= right probe, and left bin <= right bin
// for equal probes, are computed; their transposes fill the rest. The
// projected table is read only in those blocks, so it must be symmetric
// under exchanging its two transform indices, as T(k1,k2) is.
//
// Probe groups preserve input catalog order. Each task owns its block and
// transpose; round-robin static scheduling balances groups of unequal size
// over the OpenMP team. Inside the team the projection helper starts no
// nested team (omp_in_parallel), so every radial sum stays on one worker
// and keeps the C kernel's order. With a single task the region is
// inactive and the helper parallelizes itself.
//
// Signed trispectra remain signed. Inputs are read-only and output is
// fully overwritten, with the row shapes and physical units in
// gaussian_cov.h.
// ---------------------------------------------------------------------------
void connected_matrix_cov(
    const int nobs,                       // measured catalog pairs
    const int nbin,                       // bins for each observable
    const int nnode,                      // radial integration nodes
    const int* probes,                    // [nobs], statistic IDs 0..3
    const double* const* pair_window,     // [nobs,nnode], W_A*W_B
    const double* const* projected,       // [(4*nbin)^2,nnode], matter T
    const double* measure,                // [nnode], dchi/(area*f_K^6)
    double* const* output                 // [nobs*nbin,nobs*nbin]
  )
{
  if (nobs < 1
      || nbin < 1
      || nnode < 1
      || NULL == probes || NULL == pair_window || NULL == projected
      || NULL == measure || NULL == output
      || (uint64_t) nobs*nbin > INT_MAX
      || nobs > INT_MAX/4) {
    log_fatal("connected_matrix_cov needs valid axes and input arrays");
    exit(1);
  }
  for (int row=0; row<nobs; row++) {
    if (NULL == pair_window[row]) {
      log_fatal("connected_matrix_cov needs populated pair windows");
      exit(1);
    }
  }
  for (int row=0; row<nobs*nbin; row++) {
    if (NULL == output[row]) {
      log_fatal("connected_matrix_cov needs populated output rows");
      exit(1);
    }
  }

  // --- 1. GROUP CATALOG PAIRS BY THEIR MEASUREMENT OPERATOR ---

  // The four probes have different spin kernels. Within a probe, all
  // catalogs share one transformed matter function. Store their row IDs
  // and borrow their radial windows; no numerical table is duplicated.
  // Slot probe*nobs+k holds the k-th observable of that probe, in input
  // order: groups[] has its row ID and windows[] its W_A*W_B row.
  int counts[4] = {0}; // number of catalog pairs in each probe
  int* groups = malloc(4*(size_t) nobs*sizeof(int)); // IDs within groups
  const double** windows = malloc(4*(size_t) nobs*sizeof(double*));
  if (NULL == groups || NULL == windows) {
    log_fatal("Connected covariance: cannot allocate probe groups");
    exit(1);
  }
  int largest = 0; // maximum number of catalog pairs in one group

  for (int row=0; row<nobs; row++) {
    const int probe = probes[row]; // statistic assigned to this catalog pair
    if (probe < XI_PLUS_COV
        || probe > W_THETA_COV) {
      log_fatal("connected_matrix_cov: probe %d is outside 0..3", probe);
      exit(1);
    }
    const int slot = probe*nobs+counts[probe]; // next entry in its group
    groups[slot] = row;
    windows[slot] = pair_window[row];
    counts[probe]++;
    if (counts[probe] > largest) {
      largest = counts[probe];
    }
  }

  // --- 2. ENUMERATE DISTINCT PAIRS OF ANGULAR BINS AND PROBES ---

  // Equal probes need only the bin triangle. Different probes need every
  // bin pairing; swapping both observables supplies the transpose later.
  // At most 10 probe pairs times nbin*nbin bin pairs, four ints each,
  // bound the allocation. Probes without catalogs produce no tasks.
  if ((uint64_t) nbin*nbin > INT_MAX/40) {
    log_fatal("Connected covariance: bin pair count exceeds int range");
    exit(1);
  }
  int* tasks = malloc(40*(size_t) nbin*nbin*sizeof(int)); // p,q,i,j per task
  if (NULL == tasks) {
    log_fatal("Connected covariance: cannot allocate bin pairs");
    exit(1);
  }
  int ntask = 0; // filled entries of this upper-bound allocation
  for (int left=0; left<4; left++) {
    if (0 == counts[left]) {
      continue;
    }
    for (int right=left; right<4; right++) {
      if (0 == counts[right]) {
        continue;
      }
      for (int first=0; first<nbin; first++) {
        const int start = left == right ? first : 0; // first distinct bin
        for (int second=start; second<nbin; second++) {
          const int first_index = left*nbin+first;
          const int second_index = right*nbin+second;
          if (NULL == projected[first_index*(4*nbin)+second_index]) {
            log_fatal("connected_matrix_cov needs populated matter rows");
            exit(1);
          }
          tasks[4*ntask] = left;
          tasks[4*ntask+1] = right;
          tasks[4*ntask+2] = first;
          tasks[4*ntask+3] = second;
          ntask++;
        }
      }
    }
  }

  // --- 3. INTEGRATE EACH ANGULAR BLOCK OVER ALL ITS CATALOG PAIRS ---

  // A worker receives whole blocks with private radial weights and matrix
  // scratch: weight holds measure*T at each node, weighted the left
  // windows times weight, and block one catalog block. One team serves all
  // blocks instead of one parallel region per small projection.
  //
  // schedule(static, 1) deals tasks round-robin, task k to worker k modulo
  // the team size, spreading probe groups of very different catalog counts
  // over all workers. SIMD prepares two independent shells; the projection
  // still sums them in the established order and never divides a sum
  // among workers.
  // Reserve one slot per possible worker, or one for the inactive
  // single-task region. Failures occur before the OpenMP team starts.
  int workers = 1;
#ifdef _OPENMP
  if (ntask > 1) {
    workers = omp_get_max_threads();
  }
#endif
  const int tile = GAUSSIAN_PROJECT_ELL_TILE_COV;
  double** weight_work = (double**) malloc2d(workers, nnode);
  double*** weighted_work = (double***) malloc3d(
      workers, largest, nnode < tile ? nnode : tile);
  double*** block_work = (double***) malloc3d(
      workers, largest, largest);
  #pragma omp parallel if(ntask > 1)
  {
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double* weight = weight_work[worker]; // measure*T
    double** weighted = weighted_work[worker];
    double** block = block_work[worker]; // catalog block

    #pragma omp for schedule(static, 1)
    for (int task=0; task<ntask; task++) {
      const int left = tasks[4*task]; // left probe
      const int right = tasks[4*task+1]; // right probe
      const int first = tasks[4*task+2]; // left angular bin
      const int second = tasks[4*task+3]; // right angular bin
      const int i = left*nbin+first; // combined left transform index
      const int j = right*nbin+second; // combined right transform index
      const double* matter = projected[i*(4*nbin)+j]; // T at radial nodes

      // scalar: for (int n=0; n<nnode; n++) {
      //           weight[n] = measure[n]*matter[n];
      //         }
      // weight[n] is the radial integrand shared by every catalog pair of
      // this angular block. SIMD puts shells n and n+1 in the two lanes
      // while both exist; an odd nnode leaves one shell for the scalar
      // remainder. Each product is rounded once, as in the scalar line, and
      // the shells are not added here.
      int node = 0; // first shell not yet weighted
      for (; node+1<nnode; node+=2) {
        // vm = [measure[node], measure[node+1]], the radial measures of the
        // two shells in low/high lanes. loadu accepts an ordinary double
        // address without requiring 16-byte alignment.
        const simde__m128d vm = simde_mm_loadu_pd(measure+node);

        // vt = [matter[node], matter[node+1]]: T of this angular block at
        // the same two shells, preserving lane correspondence (loadu).
        const simde__m128d vt = simde_mm_loadu_pd(matter+node);

        // Multiply within each lane, one rounding per product:
        // vw = [measure[n]*T[n], measure[n+1]*T[n+1]] with n = node.
        const simde__m128d vw = simde_mm_mul_pd(vm, vt);

        // Write lane 0 to weight[node] and lane 1 to weight[node+1], this
        // worker's integrand row. storeu has the same relaxed alignment
        // rule and preserves lane order.
        simde_mm_storeu_pd(weight+node, vw);
      }

      // scalar remainder: the last shell of an odd nnode.
      if (node < nnode) {
        weight[node] = measure[node]*matter[node];
      }

      // Both-sides contraction over catalogs (gaussian_project_cov):
      // block[a][b] = sum_node W_a weight W_b for left catalog pair a of
      // probe left and right pair b of probe right, that is
      // W_p diag(weight) W_q^T. Inside the team the helper runs on this
      // worker alone and sums the nodes in increasing order.
      gaussian_project_cov(counts[left], counts[right], nnode,
          windows+left*nobs, windows+right*nobs, weight, weighted, block);

      // On a diagonal angular block only one catalog triangle is distinct.
      // Other blocks retain all pairings. Mirror rather than averaging:
      // row groups[left*nobs+a]*nbin+first and column
      // groups[right*nobs+b]*nbin+second receive block[a][b], and so does
      // the transposed cell. Each cell belongs to exactly one task.
      const int diagonal = left == right
                           && first == second; // same statistic and bin
      for (int a=0; a<counts[left]; a++) {
        const int start = diagonal ? a : 0; // first distinct catalog partner
        for (int b=start; b<counts[right]; b++) {
          const int row = groups[left*nobs+a]*nbin+first; // matrix row
          const int col = groups[right*nobs+b]*nbin+second; // matrix column
          output[row][col] = block[a][b];
          output[col][row] = block[a][b];
        }
      }
    }
  }
  free(weight_work);
  free(weighted_work);
  free(block_work);
  free(tasks);
  free(groups);
  free(windows);
}


// SIMD in the two operator builders below (conventions in the SIMD note at
// the top of this file): the real-space loop puts two neighboring
// quadrature angles of one bin in the two lanes and adds their subtotals
// once at the end; the band loop puts two neighboring integer multipoles
// in the two lanes, which stay separate.

// ---------------------------------------------------------------------------
// Area-averaged full-sky angular operators for observed scalar/shear fields.
//
// PHYSICS AND NORMALIZATION
// A harmonic spectrum C_ell predicts a two-point correlation through
//
//   X(theta) = sum_ell (2 ell+1)/(4 pi) d_ell(theta) C_ell.
//
// The factor (2 ell+1)/(4 pi) is the number of harmonic modes of degree
// ell, 2 ell+1, per steradian of the full sky. The kernel d_ell is an
// element of Wigner's small rotation matrix d^ell_(m',m)(theta).
//
// Shear has spin two: rotating the local axes by an angle psi multiplies
// gamma_1 + i gamma_2 by exp(2 i psi). A correlation function measures
// shear in the tangential and cross components defined by the line joining
// the two objects, and d^ell_(m',m) rotates spin-m' and spin-m harmonic
// modes into that frame. With both spins zero it is the Legendre
// polynomial P_ell(cos theta). The four rows of this operator are
//
//   xi+     = <gamma_t gamma_t> + <gamma_x gamma_x>:  d^ell_(2,2),  EE+BB
//   xi-     = <gamma_t gamma_t> - <gamma_x gamma_x>:  d^ell_(2,-2), EE-BB
//   gamma_t = <delta_g gamma_t>:                      d^ell_(2,0),  gE
//   w       = <delta_g delta_g>:                      d^ell_(0,0),  gg
//
// Tangential shear has the positive P_ell^2 convention of Friedrich et al.,
// arXiv:2012.08568, Appendices A/B, Eqs. 95 and 98-100; for example
// d^2_(2,0) = sqrt(3/8) sin^2(theta) > 0. These are also the full-sky
// kernels of the Core Cosmology Library (arXiv:1812.05995) for spin-2
// E/B spectra.
//
// Field convention: C_ell here is the spectrum of the observed fields,
// galaxy overdensity and the spin-2 E and B modes of the measured shear,
// normalized so that white shape noise is sigma_component^2/n. Xi+ acts
// on EE+BB and xi- on EE-BB; B-mode bookkeeping belongs to the caller.
//
// The core real-space transformation uses different kernels. With
//
//   R_ell = sqrt[(ell-1)(ell+2) / (ell(ell+1))],
//
// its xi+- kernels are R_ell^2 d^ell_(2,+-2) and its gamma_t kernel is
// R_ell d^ell_(2,0). To reproduce it, multiply each source (shear) leg of
// the core spectrum by R_ell first: R_ell^2 for source-source, R_ell for
// lens-source, 1 for lens-lens. Never rescale the white noise, which
// already describes the measured shear.
//
// The core computes shear spectra in the Limber approximation: a shell
// at transverse comoving distance f_K contributes only k = (ell+1/2)/f_K.
// Those spectra already carry the curved-sky factor
// sqrt[(ell-1) ell (ell+1)(ell+2)] / (ell+1/2)^2 per source leg, which
// contains R_ell once; the conversion applies it a second time, as the
// core kernels do.
//
// Which convention a survey should adopt needs its own validation; these
// operators cannot settle it.
//
// With x = cos(theta), s = sin(theta/2), c = cos(theta/2) and n = ell-2,
// the rotation elements, normalized so that d^ell_(m,m)(0) = 1, are
//
//   d^ell_(2, 2) = c^4 P_n^(0,4)(x),
//   d^ell_(2,-2) = s^4 P_n^(4,0)(x),
//   d^ell_(2, 0) = s^2 c^2 sqrt[(ell+2)(ell+1)/(ell(ell-1))] P_n^(2,2)(x),
//   d^ell_(0, 0) = P_ell^(0,0)(x) = P_ell(x).
//
// P_n^(alpha,beta) is the Jacobi polynomial of degree n: a polynomial in
// x, orthogonal on [-1,1] with weight (1-x)^alpha (1+x)^beta.
//
// The half-angle factors carry the small-angle behavior explicitly. For
// xi-, d^ell_(2,-2) is of order theta^4 at small theta, and s^4 is
// computed from sin(theta/2) directly. Writing s^2 as (1-x)/2 with x near
// one, or subtracting two nearly equal antiderivatives at the bin edges as
// an analytic bin average does, would lose that small signal to
// cancellation.
//
// NUMERICAL STEPS
// A measured bin averages the correlation over the annulus between its
// edges, weighting each separation by its spherical area
// 2 pi sin(theta) dtheta:
//
//   <f>_bin = integral_bin f sin(theta) dtheta / Delta_x,
//   Delta_x = cos(theta_low) - cos(theta_high),
//
// where Delta_x is evaluated as two sines to avoid cancellation.
// Mask-dependent pair-separation weighting is not included.
//
// At large ell the kernel oscillates roughly as cos(ell*theta), so a wide
// bin contains many sign changes, and one low-order rule across the whole
// bin could miss those oscillations.
//
// Each bin is therefore split into equal panels with
// ell_max*panel_width <= 128 radians, and the same precomputed nquad-node
// Gauss-Legendre rule (a weighted sum at nquad fixed nodes, exact for
// polynomials through degree 2 nquad - 1) integrates every panel.
//
// Why 128 radians is enough: across one panel the fastest kernel completes
// at most 128/(2 pi), about 20, oscillations, so even the smallest 64-node
// rule puts about three nodes on each. Equivalently, map a panel to t in
// [-1,1]: its oscillatory phase varies as at most 64*t, whereas a 64-node
// Gaussian rule integrates every polynomial through degree 127 exactly,
// leaving room to resolve the oscillation's polynomial expansion.
//
// This is numerical averaging, not an exact endpoint formula, and the
// margin is not an error bound: refine nquad to test it. The analytic
// scalar-bin integral supplies an independent high-ell check. Panel
// boundaries depend on bin geometry and ell_max, not on nquad, so changing
// integration accuracy tests the same panel integrals.
//
// At every angular node, Jacobi polynomials follow the three-term relation
//
//   P_(n+1) = (A_n x + B_n) P_n - C_n P_(n-1),
//
// starting from P_0 = 1 and P_(-1) = 0. DLMF 18.9.1-2 (the NIST Digital
// Library of Mathematical Functions) gives the coefficients. They depend
// only on degree and on (alpha,beta), so they are constructed once for all
// bins. Each step needs only the two previous degrees: two rolling rows
// over the nodes replace a node-by-multipole work table.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//   1. For each bin and node: x = cos(theta), the area weight
//      w = dtheta sin(theta)/[cos(theta_low)-cos(theta_high)], s^2, c^2.
//   2. For each probe and degree: A_n, B_n, C_n of P_n^(alpha,beta), and
//      norm = (2 ell+1)/(4 pi), times the d^ell_(2,0) square root for
//      gamma_t.
//   3. For each (probe,bin) row and degree n, at ell = n+2 (ell = n for w):
//        kernel[probe*nbin+bin][ell] = norm * sum_node w h P_n(x),
//      with half-angle prefactor h = c^4, s^4, s^2 c^2 or 1 for xi+, xi-,
//      gamma_t, w; then every node advances from P_n to P_(n+1).
//
// OWNERSHIP, MODES AND THREADS
// Output row probe*nbin+bin has ell = 0..ell_max. Spin rows (xi+, xi-,
// gamma_t) are zero at ell = 0, 1, where no spin-2 harmonic exists. The
// scalar w row retains its monopole and dipole; a survey estimator that
// removes them must remove the same modes from its signal/noise treatment
// explicitly. All angles are radians and the operators are dimensionless.
//
// Each OpenMP worker computes complete (probe,bin) rows, one degree after
// another. Inside a row, SIMDe advances two quadrature nodes and their two
// partial sums; the final two-lane addition is fixed, so the result is
// independent of the thread count. Grouped scratch is allocated before
// the parallel region. Output rows must be disjoint. No BLAS (external
// linear-algebra library) call.
//
// Cache invalidation:
// No static cache. Rebuild only when bin edges, ell_max or nquad change;
// the caller can retain these geometry-only operators across cosmologies.
// ---------------------------------------------------------------------------
void realspace_operator_cov(
    const int nbin,            // number of angular bins
    const double* edges_rad,   // [nbin+1], increasing angles in radians
    const int ell_max,         // highest included multipole
    const int nquad,           // precomputed GSL nodes per angular panel
    double* const* kernel      // [4*nbin][ell_max+1], caller-owned rows
  )
{
  if (nbin < 1
      || ell_max < 2) {
    log_fatal("realspace_operator_cov needs nbin>=1 and ell_max>=2");
    exit(1);
  }
  if (64 != nquad
      && 96 != nquad
      && 128 != nquad
      && 256 != nquad
      && 512 != nquad
      && 1024 != nquad
      && 2048 != nquad
      && 4096 != nquad
      && 8192 != nquad) {
    log_fatal("realspace_operator_cov: unsupported GL size %d", nquad);
    exit(1);
  }
  // Validate each angular boundary before allocating tables: bins must
  // have positive width and lie within physical separations from 0 to pi.
  for (int edge=0; edge<=nbin; edge++) {
    if (!isfinite(edges_rad[edge])
        || edges_rad[edge] < 0.0
        || edges_rad[edge] > M_PI) {
      log_fatal("realspace_operator_cov: angle %d is outside [0,pi]", edge);
      exit(1);
    }
    if (edge > 0
        && edges_rad[edge] <= edges_rad[edge-1]) {
      log_fatal("realspace_operator_cov: angular edges must increase");
      exit(1);
    }
  }

  // --- 1. SAMPLE THE GEOMETRY OF EACH ANGULAR BIN ---

  // Count the panels of each bin. ell_max*(theta_high - theta_low) is the
  // phase, in radians, by which the fastest kernel cos(ell_max theta)
  // advances across the bin; ceil(phase/128) equal panels keep the advance
  // within one panel at or below 128 radians, and a narrow bin keeps a
  // single panel.
  //
  // For example, a 200-250 arcmin bin at ell_max = 50000 spans about 727
  // radians and gets 6 panels. More panels resolve more oscillations
  // without constructing a new GSL rule. Store each bin's node count and
  // size the shared scratch for the widest bin.
  int max_nodes = 0; // largest count, setting the padded workspace size
  int* nnode = (int*) malloc1d_int(nbin); // total nodes in each angular bin
  for (int bin=0; bin<nbin; bin++) {
    const double phase = ell_max*(edges_rad[bin+1]-edges_rad[bin]);
    const double panels = fmax(1.0, ceil(phase/128.0));
    if (panels > INT_MAX/nquad) {
      log_fatal("realspace_operator_cov: angular node count exceeds int range");
      exit(1);
    }
    const int npanel = (int) panels;
    nnode[bin] = npanel*nquad;
    if (nnode[bin] > max_nodes) {
      max_nodes = nnode[bin];
    }
  }

  // Allocate all four geometry tables together, indexed
  // [quantity][angular bin][quadrature node]. The quantities are
  //   0: x = cos(theta), the argument of the Jacobi polynomials,
  //   1: the normalized area weight of the node,
  //   2: s^2 = sin^2(theta/2),
  //   3: c^2 = cos^2(theta/2).
  // A bin with fewer than max_nodes nodes leaves the end of its rows unused.
  double*** geometry = (double***) malloc3d(4, nbin, max_nodes);

  // A Gauss-Legendre rule approximates an integral over an interval by a
  // weighted sum of the integrand at nquad special nodes; it is exact for
  // polynomials through degree 2 nquad - 1. GSL tabulates nodes and weights
  // once; every panel of every bin maps them onto its own boundaries.
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(nquad);

  // Build the geometry of one angular annulus per iteration. Its boundaries
  // set the area normalization; Gaussian nodes supply the angles and
  // weights stored for reuse by every probe and multipole.
  for (int bin=0; bin<nbin; bin++) {
    // These are the two angular boundaries of the measured annulus.
    const double lower = edges_rad[bin];
    const double upper = edges_rad[bin+1];

    // The spherical area element is 2 pi sin(theta) dtheta. Dividing an
    // annulus integral by its area cancels 2 pi, leaving the normalization
    // width = integral sin(theta) dtheta = cos(lower)-cos(upper).
    // The identity cos(a)-cos(b) = 2 sin((a+b)/2) sin((b-a)/2) avoids
    // subtracting two cosines near one in a narrow small-angle bin.
    const double width = 2.0*sin((upper+lower)/2.0)*sin((upper-lower)/2.0);

    // A zero-area annulus cannot define an average correlation.
    if (width <= 0.0) {
      log_fatal("realspace_operator_cov: bin %d has zero angular area", bin);
      exit(1);
    }

    // Each panel contributes part of the same measured annulus; its
    // weights use the full annulus area above, not a separate panel area.
    const int npanel = nnode[bin]/nquad; // fixed across integration levels
    const double step = (upper-lower)/npanel; // angular panel width

    // The flat node index visits panels in angle order. Its quotient
    // selects a panel; its remainder selects the precomputed Gaussian
    // node inside that panel. Every later multipole reuses this geometry.
    for (int node=0; node<nnode[bin]; node++) {
      // GSL returns theta and its weight for integral f(theta) dtheta.
      // The spherical sin(theta) factor is added explicitly below.
      double theta;   // angle at this Gaussian node, in radians
      double measure; // integration weight for dtheta

      const int panel = node/nquad; // panel containing this angular node
      const double begin = lower+panel*step; // lower panel boundary
      const double end = lower+(panel+1)*step; // upper panel boundary
      gsl_integration_glfixed_point(begin, end, node % nquad,
                                    &theta, &measure, rule);

      // The spin-two rotation kernels use powers of these half angles.
      // Evaluating them directly retains precision at tiny separations.
      const double sine = sin(theta/2.0);
      const double cosine = cos(theta/2.0);

      // Jacobi polynomials are evaluated at x = cos(theta).
      geometry[0][bin][node] = cos(theta);

      // Convert the dtheta weight to a normalized spherical-area weight,
      // w = measure sin(theta)/width. Summed over the bin's nodes these
      // weights approximate the area average of unity, which is one.
      geometry[1][bin][node] = measure*sin(theta)/width;

      // Cache the squared half angles: every multipole reuses them.
      geometry[2][bin][node] = sine*sine;
      geometry[3][bin][node] = cosine*cosine;
    }
  }

  // All sample angles and weights have been copied into geometry.
  gsl_integration_glfixed_table_free(rule);

  // --- 2. PRECOMPUTE THE POLYNOMIAL RECURRENCE ---

  // Jacobi parameters (alpha, beta) of each probe in enum probe_cov order:
  // xi+ (0,4), xi- (4,0), gamma_t (2,2) and w (0,0), the Legendre case.
  // coefficient[probe][role][degree] holds role 0: A_n, 1: B_n, 2: C_n,
  // and 3: the harmonic normalization (2 ell+1)/(4 pi), which for gamma_t
  // also includes the square root of the d^ell_(2,0) representation.
  const double alpha[4] = {0.0, 4.0, 2.0, 0.0};
  const double beta[4] = {4.0, 0.0, 2.0, 0.0};
  double*** coefficient = (double***) malloc3d(4, 4, ell_max+1);

  // Each probe has its own Jacobi-polynomial parameters. Build its degree
  // coefficients and harmonic normalizations once, shared by all bins.
  for (int probe=0; probe<4; probe++) {
    const double sum = alpha[probe]+beta[probe];
    const double difference = alpha[probe]-beta[probe];
    const int first_ell = probe == W_THETA_COV ? 0 : 2;

    // Store A_n, B_n and C_n for advancing this probe's polynomial by one
    // degree, plus the normalization mapping that degree to physical ell.
    for (int degree=0; degree<=ell_max-first_ell; degree++) {
      const double n = degree;
      const double twice = 2.0*n+sum;
      const double denominator = 2.0*(n+1.0)*(n+sum+1.0);

      // A multiplies x P_n, B multiplies P_n and C multiplies P_(n-1).
      // DLMF 18.9.2 with a = alpha, b = beta and t = twice = 2n+a+b:
      //
      //   A_n = (t+1)(t+2) / [2(n+1)(n+a+b+1)],
      //   B_n = (a^2-b^2)(t+1) / [2(n+1)(n+a+b+1) t],
      //   C_n = (n+a)(n+b)(t+2) / [(n+1)(n+a+b+1) t],
      //
      // with a^2-b^2 = difference*sum; the 2 in the code's C_n numerator
      // cancels the 2 of the shared denominator.
      //
      // At n = 0 the general B_n is 0/0 for w (t = a+b = 0), so every probe
      // uses the special form: P_1 = A_0 x + (a-b)/2 gives B_0 = (a-b)/2,
      // and C_0 multiplies P_(-1) = 0, so it is set to zero.
      coefficient[probe][0][degree] = (twice+1.0)*(twice+2.0)/denominator;
      if (0 == degree) {
        coefficient[probe][1][degree] = difference/2.0;
        coefficient[probe][2][degree] = 0.0;
      } else {
        coefficient[probe][1][degree] = difference*sum*(twice+1.0)
                                         /(denominator*twice);
        coefficient[probe][2][degree] = 2.0*(n+alpha[probe])*(n+beta[probe])
                                         *(twice+2.0)/(denominator*twice);
      }

      // Convert the area-averaged polynomial into the harmonic operator at
      // ell = degree + first_ell. Gamma_t also needs the square root of
      // the d^ell_(2,0) representation; ell >= 2 keeps ell(ell-1) > 0.
      const double ell = degree+first_ell;
      double normalization = (2.0*ell+1.0)/(4.0*M_PI);
      if (probe == GAMMA_T_COV) {
        normalization *= sqrt((ell+2.0)*(ell+1.0)/(ell*(ell-1.0)));
      }
      coefficient[probe][3][degree] = normalization;
    }
  }

  // --- 3. SPIN POLYNOMIALS AND AREA AVERAGES ---

  // Per-worker scratch work[worker][row][node], three rows per worker:
  //   row 0, previous: P_(n-1) at every node of the current bin;
  //   row 1, current:  P_n at every node;
  //   row 2, weight:   the node's area weight times the probe's half-angle
  //                    prefactor, which does not change with degree.
  // Every worker reuses its rows for the next bin; no allocation occurs
  // inside OpenMP.
#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  double*** work = (double***) malloc3d(nthreads, 3, max_nodes);

  // A measured angular bin averages correlations over an annulus, rather
  // than observing the correlation at just its center. For each multipole
  // we therefore integrate the appropriate spin kernel over the sample
  // angles, using the area weights prepared above. The polynomial
  // recurrence obtains the next multipole from the previous two without
  // starting over.
  //
  // One iteration of the collapsed (probe,bin) loop builds one complete
  // output row; rows are independent, so static scheduling hands whole
  // rows to workers and no row is shared. SIMD advances two or four angles
  // together; the even/odd subtotals are added after visiting all angles.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int probe=0; probe<4; probe++) {
    // For this probe, use each bin's own geometry to fill its ell row.
    // Each SIMD group refers only to angles inside that same bin.
    for (int bin=0; bin<nbin; bin++) {
#ifdef _OPENMP
      const int thread = omp_get_thread_num();
#else
      const int thread = 0;
#endif
      const int first_ell = probe == W_THETA_COV ? 0 : 2;

      // Local restrict pointers. The three scratch rows are distinct padded
      // rows of this worker, the output row belongs to this (probe,bin)
      // alone, and the geometry is read-only, so a store through one
      // pointer never changes what another reads. restrict promises the
      // compiler exactly this, so it need not reload values after each
      // store. Writes cannot change another worker's input or output.
      double* restrict previous = work[thread][0];
      double* restrict current = work[thread][1];
      double* restrict weight = work[thread][2];
      double* restrict output = kernel[probe*nbin+bin];
      const double* restrict cosine = geometry[0][bin];

      // Start the recurrence at every node with P_(-1) = 0 in previous and
      // P_0 = 1 in current. Attach the probe's half-angle prefactor h to
      // the area weight: c^4 for xi+, s^4 for xi-, s^2 c^2 for gamma_t and
      // 1 for w. It does not change with degree, so it is applied once.
      for (int node=0; node<nnode[bin]; node++) {
        const double sine2 = geometry[2][bin][node];
        const double cosine2 = geometry[3][bin][node];
        double prefactor = 1.0;

        if (probe == XI_PLUS_COV) {
          prefactor = cosine2*cosine2;
        } else if (probe == XI_MINUS_COV) {
          prefactor = sine2*sine2;
        } else if (probe == GAMMA_T_COV) {
          prefactor = sine2*cosine2;
        }

        previous[node] = 0.0;
        current[node] = 1.0;
        weight[node] = geometry[1][bin][node]*prefactor;
      }

      // d^ell_(2,m) exists only for ell >= 2: a spin-two field has no
      // ell=0 or ell=1 contribution, so the spin rows start with two zeros.
      // The w row has first_ell = 0 and keeps its monopole and dipole.
      for (int ell=0; ell<first_ell; ell++) {
        output[ell] = 0.0;
      }

      // Each degree n produces one harmonic-operator entry, at
      // ell = n + first_ell: sum the current polynomial over angles, then
      // advance its recurrence. SIMD keeps separate even/odd-node sums until
      // their final addition. All allowed rules have a node count divisible
      // by four, so each SIMD load stays inside this bin.
      for (int degree=0; degree<=ell_max-first_ell; degree++) {
        // scalar: one degree, with A = coefficient[probe][0][degree] and B,
        // C in roles 1, 2, visiting the nodes j in increasing order:
        //   double subtotal[2] = {0.0, 0.0};
        //   for (int j=0; j<nnode[bin]; j++) {
        //     subtotal[j%2] = fma(weight[j], current[j], subtotal[j%2]);
        //     const double linear = fma(A, cosine[j], B);
        //     const double next = fma(linear, current[j], -(C*previous[j]));
        //     previous[j] = current[j];
        //     current[j] = next;
        //   }
        //   output[degree+first_ell] = (subtotal[0]+subtotal[1])
        //                              *coefficient[probe][3][degree];
        // The first loop statement integrates P_n over the bin; the other
        // four advance it to P_(n+1). The fma for next is the x86-FMA
        // rounding; on arm64 SIMDe rounds linear*current[j] first (fmsub
        // in the SIMD note at the top of this file). Lane 0 carries
        // subtotal[0] (even nodes) and lane 1 subtotal[1] (odd nodes), each
        // in increasing node order, as in this scalar loop.
        //
        // Rolling rows: on entry to degree n, previous[j] = P_(n-1)(x_j) and
        // current[j] = P_n(x_j) at every node (0 and 1 when n = 0). A step
        // at the current nodes overwrites both rows there with P_n and
        // P_(n+1); later nodes still hold P_(n-1) and P_n. After the node
        // loop the rows hold P_n and P_(n+1), ready for degree n+1. The last
        // degree also computes an unused P_(n+1) beyond ell_max.

#if defined(SIMDE_X86_AVX2_NATIVE)
        // Broadcast the recurrence coefficient A_n to four angle nodes.
        const v4d va = simde_mm256_set1_pd(coefficient[probe][0][degree]);
        // Broadcast the additive coefficient B_n.
        const v4d vb = simde_mm256_set1_pd(coefficient[probe][1][degree]);
        // Broadcast the previous-degree coefficient C_n.
        const v4d vc = simde_mm256_set1_pd(coefficient[probe][2][degree]);
        // Keep even- and odd-node integrals in separate two-lane sums.
        v2d vsum = simde_mm_setzero_pd();

        // scalar: for each angle node j, append weight[j]*P_n[j] to its
        // even/odd subtotal, then set previous[j]=P_n[j] and
        // current[j]=(A_n*x_j+B_n)*P_n[j]-C_n*P_(n-1)[j]. A v4d lane
        // owns one of four consecutive nodes; there is no tail because
        // each permitted quadrature size is a multiple of four.
        // Add the low pair to the even/odd
        // subtotals before the high pair to preserve the old sum order.
        for (int node=0; node<nnode[bin]; node+=4) {
          // Load P_n at four consecutive angle nodes.
          const v4d vcurrent = simde_mm256_loadu_pd(current+node);
          // Load P_(n-1) at those same nodes.
          const v4d vprevious = simde_mm256_loadu_pd(previous+node);
          // Load cos(theta) for the four nodes.
          const v4d vx = simde_mm256_loadu_pd(cosine+node);
          // Load their four quadrature weights.
          const v4d vweight = simde_mm256_loadu_pd(weight+node);
          // Take the first two weights and polynomial values as one pair.
          const v2d weight_low = simde_mm256_castpd256_pd128(vweight);
          // Take the matching first two P_n values.
          const v2d current_low = simde_mm256_castpd256_pd128(vcurrent);
          // Add nodes 0 and 1 to their even/odd running sums.
          vsum = simde_mm_fmadd_pd(weight_low, current_low, vsum);
          // Extract nodes 2 and 3 as the second two-lane pair.
          const v2d weight_high = simde_mm256_extractf128_pd(vweight, 1);
          // Extract the matching high-half P_n values.
          const v2d current_high = simde_mm256_extractf128_pd(vcurrent, 1);
          // Add the high pair after the low pair, preserving node order.
          vsum = simde_mm_fmadd_pd(weight_high, current_high, vsum);
          // Form A_n*cos(theta)+B_n for each angle node.
          const v4d vlinear = cosmo_fmadd4(va, vx, vb);
          // Form C_n*P_(n-1) in the same lanes.
          const v4d vbackward = simde_mm256_mul_pd(vc, vprevious);
          // Advance the recurrence to P_(n+1) for all four nodes.
          const v4d vnext = cosmo_fmsub4(
              vlinear, vcurrent, vbackward);
          // Old P_n becomes the previous-degree row for the next step.
          simde_mm256_storeu_pd(previous+node, vcurrent);
          // New P_(n+1) becomes the current row.
          simde_mm256_storeu_pd(current+node, vnext);
        }
#else
        // set1_pd: A_n in both lanes; the coefficient is the same at the
        // two angles, though the polynomial values differ.
        const v2d va = simde_mm_set1_pd(coefficient[probe][0][degree]);

        // set1_pd: B_n, the additive term of A_n x + B_n, in both lanes.
        const v2d vb = simde_mm_set1_pd(coefficient[probe][1][degree]);

        // set1_pd: C_n, the weight of C_n P_(n-1), in both lanes.
        const v2d vc = simde_mm_set1_pd(coefficient[probe][2][degree]);

        // setzero_pd: [0, 0], the two partial bin integrals of this degree
        // (lane 0 sums nodes 0,2,4,..., lane 1 nodes 1,3,5,...).
        v2d vsum = simde_mm_setzero_pd();

        // Two angles per step: accumulate weight*P_n, advance both
        // polynomials to P_(n+1) and save them for the next degree. Lane 0
        // owns node and lane 1 node+1. node advances by two up to the even
        // nnode[bin], so there is no remainder.
        // scalar: sum weight[j]*P_n[j] into the bin subtotal, then advance
        // P_(n-1),P_n to P_n,P_(n+1) at both angle nodes in order.
        for (int node=0; node<nnode[bin]; node+=2) {
          // Each load takes the two consecutive angle nodes of this bin.
          // current and previous hold P_n and P_(n-1) at those nodes.
          const v2d vcurrent = simde_mm_loadu_pd(current+node);
          // Load the matching P_(n-1) values into the same lane order.
          const v2d vprevious = simde_mm_loadu_pd(previous+node);
          // The same lanes carry cos(theta) and the quadrature weights.
          const v2d vx = simde_mm_loadu_pd(cosine+node);
          // Load the two matching quadrature weights.
          const v2d vweight = simde_mm_loadu_pd(weight+node);

          // fmadd: vsum = fma(weight, P_n, vsum) per lane, one rounding on
          // x86 FMA and arm64; each lane adds its node to its own subtotal.
          vsum = simde_mm_fmadd_pd(vweight, vcurrent, vsum);

          // fmadd: vlinear = fma(A_n, x, B_n) = A_n x + B_n per lane.
          const v2d vlinear = simde_mm_fmadd_pd(va, vx, vb);

          // mul: vbackward = C_n P_(n-1), rounded before the subtraction.
          const v2d vbackward = simde_mm_mul_pd(vc, vprevious);

          // fmsub: vnext = vlinear*P_n - vbackward = P_(n+1) per lane; one
          // rounding only with native x86 FMA, otherwise the product is
          // rounded first.
          const v2d vnext = simde_mm_fmsub_pd(vlinear, vcurrent, vbackward);

          // storeu: previous[node], previous[node+1] = P_n; the degree just
          // summed becomes P_(n-1) of the next degree.
          simde_mm_storeu_pd(previous+node, vcurrent);

          // storeu: current[node], current[node+1] = P_(n+1); later nodes
          // still hold P_(n-1) and P_n until the loop reaches them.
          simde_mm_storeu_pd(current+node, vnext);
        }
#endif

        // The two lane subtotals of this degree, read out of the register.
        double sum[2];

        // storeu: sum[0] = lane 0 (even-node subtotal) and sum[1] = lane 1
        // (odd-node subtotal); no alignment is needed on this stack array.
        simde_mm_storeu_pd(sum, vsum);

        // This is the only addition between lanes. Its order is fixed (even
        // plus odd) and independent of the thread count. The normalization
        // (2 ell+1)/(4 pi), with the d^ell_(2,0) square root for gamma_t,
        // then converts the bin average of h P_n into K_ell at
        // ell = degree + first_ell.
        output[degree+first_ell] = (sum[0]+sum[1])
                                  *coefficient[probe][3][degree];
      }
    }
  }

  free(work);
  free(coefficient);
  free(geometry);
  free(nnode);
}

// ---------------------------------------------------------------------------
// Exact discrete Fourier-band averaging on an integer multipole grid.
//
// Each ell has 2 ell+1 angular modes (m = -ell..ell). A mode-weighted band
// counts each of its modes once:
//   C_band = sum_(ell=first)^last (2 ell+1) C_ell / N_band,
//   N_band = (last+1)^2-first^2 = (last-first+1)(last+first+1).
// The factored form avoids subtracting two close squared integers. A
// spectrum that is constant across the band returns that constant.
//
// Multiplying these operators on both sides of a covariance, O Cov O^T,
// performs the band average. For a Gaussian covariance proportional to
// 1/(2 ell+1), G(ell) = X/[(2 ell+1) fsky], a constant Wick numerator X
// gives exactly its value divided by fsky*N_band:
//
//   sum_ell [(2 ell+1)/N_band]^2 X/[(2 ell+1) fsky] = X/(fsky N_band).
//
// Non-Gaussian covariance gets no extra mode-count division: it has no
// 1/(2 ell+1) of its own, its two band sums already contain both
// normalizations, and a constant matrix stays constant. See Krause &
// Eifler (2017), arXiv:1601.05779, Appendix A. Overlapping bands are
// allowed and correlated.
//
// Parameters: first/last are inclusive absolute multipoles, not column IDs;
// column j of a row is multipole ell_min + j. Every band must fit within
// the supplied integer grid. All rows, including columns outside each
// band, are overwritten. No allocation or static cache.
//
// Thread safety: each worker owns whole band rows; within a row the two
// SIMD lanes fill two adjacent multipoles, separate entries never added.
//
// Cache invalidation:
// No static state. The caller can reuse these weights until the integer
// multipole grid or inclusive band limits change.
// ---------------------------------------------------------------------------
void bandpower_operator_cov(
    const int nband,           // number of Fourier bands
    const int ell_min,         // first integer multipole of output columns
    const int nell,            // number of consecutive multipoles
    const int* first,          // [nband], inclusive lower edges
    const int* last,           // [nband], inclusive upper edges
    double* const* kernel      // [nband][nell], caller-owned rows
  )
{
  if (nband < 1
      || ell_min < 0
      || nell < 1) {
    log_fatal("bandpower_operator_cov: invalid band count or ell grid");
    exit(1);
  }
  for (int band=0; band<nband; band++) {
    if (first[band] < ell_min
        || last[band] < first[band]
        || (double) last[band] >= (double) ell_min+nell) {
      log_fatal("bandpower_operator_cov: band %d outside ell grid", band);
      exit(1);
    }
  }

  // A Fourier band combines many multipoles. An ell with more independent
  // modes should contribute more to this average, hence its weight 2*ell+1.
  // Dividing by the band's total mode count makes the weights sum to one.
  //
  // One iteration fills one band's row, leaving zero outside its limits;
  // rows are independent, so static scheduling hands whole rows to workers.
  // SIMD computes weights for two neighboring ell values; these are separate
  // operator entries, so they are stored separately rather than added here.
  // scalar: for each ell in [first[band],last[band]], set its row entry
  // to (2*ell+1)/N_band; the two lanes hold neighboring ell entries.
  #pragma omp parallel for schedule(static)
  for (int band=0; band<nband; band++) {
    double* restrict row = kernel[band]; // this band owns its writable row
    const double lower = first[band];
    const double upper = last[band];

    // The sum of 2 ell+1 over this inclusive band is the mode count
    // N_band, a product of two integers that is exact in double precision.
    const double modes = (upper-lower+1.0)*(upper+lower+1.0);

    // Both adjacent multipoles use the same band normalization. set1_pd
    // copies 1/N_band into lane 0 and lane 1: [1/N_band, 1/N_band]. The
    // reciprocal is rounded once here and shared by every vector step.
    const v2d vnorm = simde_mm_set1_pd(1.0/modes);

    // Multipoles outside this band must contribute zero to its average.
    for (int node=0; node<nell; node++) {
      row[node] = 0.0;
    }

    // Convert absolute ell limits into indices of the supplied row.
    int node = first[band]-ell_min;
    const int end = last[band]-ell_min;

    // scalar: for each column j from node to end,
    //   const double mode = 2.0*((double) ell_min+j)+1.0;
    //   row[j] = mode*(1.0/modes);
    // The numerator counts full-sky modes at that multipole; the common
    // denominator makes the band's weights sum to one. The vector loop
    // takes j = node (lane 0) and node+1 (lane 1) while both are in the
    // band and stores two separate weights. The scalar remainder below
    // divides directly, which can differ from mode*(1/N_band) in the last
    // bit.
    for (; node+1<=end; node+=2) {
      // mode = 2 ell+1 at ell = ell_min+node, an exact integer in double
      // precision. Increasing ell by one adds two modes:
      // (2(ell+1)+1) = mode+2, also exact.
      const double mode = 2.0*((double) ell_min+node)+1.0;

      // set_pd(high, low) takes lane 1 first. Its second argument becomes
      // lane 0, so the vector is [mode, mode+2] in increasing ell order.
      const v2d vmode = simde_mm_set_pd(mode+2.0, mode);

      // Multiply matching lanes, each product rounded once:
      // [(2 ell+1)/N_band, (2(ell+1)+1)/N_band], the weights of columns
      // node and node+1. The two weights are independent.
      const v2d vband_weight = simde_mm_mul_pd(vmode, vnorm);

      // Write lane 0 to row[node] and lane 1 to row[node+1]. storeu allows
      // an ordinary double-array address without special vector alignment;
      // node+1 <= end keeps both writes inside the band.
      simde_mm_storeu_pd(row+node, vband_weight);
    }

    // An odd number of multipoles leaves one final weight, node == end.
    // Compute it scalarly so no two-value store writes beyond the band
    // boundary. This direct division can differ from the vector lanes'
    // mode*(1/N_band) in the last bit.
    if (node <= end) {
      row[node] = (2.0*((double) ell_min+node)+1.0)/modes;
    }
  }
}


// SIMD in mask_pair_area_cov below (conventions in the SIMD note at the
// top of this file): the two lanes hold the multipole sums of two
// different angular bins and are never added to each other.

// ---------------------------------------------------------------------------
// Ordered-pair angular area from a common survey footprint.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// For an unclustered catalog with density n per steradian, the expected
// number of objects in dOmega is n W(nhat) dOmega. W is the survey mask,
// 1 inside the footprint and 0 outside. Integrating two such positions
// with separation inside a bin gives
//
//   N_pair = n_A n_B A_pair,
//   A_pair = integral dOmega_1 dOmega_2 W_1 W_2 1_bin(theta_12).
//
// Two standard steps turn this into a sum over mask multipoles. First,
// expand the bin indicator in Legendre polynomials of cos(theta_12):
//
//   1_bin(theta_12) = sum_L (2L+1)/2 P_L(cos(theta_12))
//                     integral_bin sin(theta) dtheta P_L(cos(theta)).
//
// Second, the addition theorem for spherical harmonics,
//
//   P_L(cos(theta_12)) = 4 pi/(2L+1) sum_M Y_LM(nhat_1) Y*_LM(nhat_2),
//
// separates the two positions, so each position integral becomes a mask
// harmonic W_LM = integral dOmega W Y*_LM. For a common mask with raw
// power C_L^W = sum_M |W_LM|^2/(2L+1), this gives
//
//   A_pair = 2 pi sum_L (2L+1) C_L^W
//                       integral_bin sin(theta) dtheta P_L(cos(theta)).
//
// See Friedrich et al. (2021), arXiv:2012.08568, Appendix C,
// Eqs. 104-108. The supplied scalar-bin operator is
//
//   K_bin,L = (2L+1)/(4 pi Delta_x) integral_bin sin(theta) dtheta P_L,
//
// so A_pair = 8 pi^2 Delta_x sum_L C_L^W K_bin,L, with
// Delta_x = cos(theta_low)-cos(theta_high) evaluated with two sines.
//
// RAW MASK, NOT SSC NORMALIZATION
// The same raw spectrum can feed super-sample covariance (SSC, the
// response to density modes larger than the survey) and this function.
// Its monopole is C_0^W = |W_00|^2 = area_sr^2/(4 pi), because
// Y_00 = 1/sqrt(4 pi) gives W_00 = area_sr/sqrt(4 pi). Do not divide it by
// C_0, area_sr or f_sky here.
//
// A full-sky mask has C_0 = 4 pi and all other modes zero; with
// K_bin,0 = 1/(4 pi) the result is 4 pi * 2 pi Delta_x = 8 pi^2 Delta_x,
// the uniform ordered-pair area. For a finite mask the angular boundary
// removes pairs relative to area_sr * 2 pi Delta_x, the edge-free value
// of annulus_pair_area_cov, which increases the pure-noise variance.
//
// The input K must keep L=0 and L=1 even if the signal estimator removes
// those modes: these L describe the footprint geometry, not the
// cosmological signal.
//
// The result goes directly into gaussian_noise_pair_cov. That function
// accounts for catalog Kronecker factors and shape variance per component;
// no additional factor of two for unordered pairs belongs here.
//
// This contract assumes a common binary footprint, independent catalogs,
// and uniform noise within it. Different catalog masks and general object
// weights require the corresponding cross/weighted pair counts explicitly.
// The mask band limit must be refined, especially at small separations.
// A nonpositive reconstructed pair area stops; it is never clipped.
//
// OWNERSHIP AND THREADS
// All input arrays are finite and caller-owned. Each scalar-kernel row
// must represent its supplied angular bin and include nmask multipoles.
// Output is overwritten in sr^2. There is no allocation, cache, BLAS call
// or hidden mask renormalization, and no lazy table is read, so no serial
// warm-up is needed.
//
// Each loop iteration owns two adjacent bins; static scheduling gives
// every worker a contiguous run of such iterations. Each SIMD lane keeps
// its complete L sum in the same order for every thread count. The loop
// always starts its own parallel region: unlike gaussian_wick_cov and
// gaussian_project_cov it has no if(!omp_in_parallel()) clause, so it is
// meant to be called from serial code.
//
// Cache invalidation:
// No static state. The caller may retain the result until its mask spectrum,
// area, angular bins or scalar-bin quadrature changes.
// ---------------------------------------------------------------------------
void mask_pair_area_cov(
    const int nbin,                     // number of angular bins
    const int nmask,                    // raw mask modes 0..nmask-1
    const double area_sr,               // integral of the common mask
    const double* edges_rad,            // [nbin+1], increasing radians
    const double* mask_cl,              // [nmask], raw mask C_L
    const double* const* scalar_kernel, // [nbin][nmask], full scalar operator
    double* pair_area                   // [nbin], ordered area in sr^2
  )
{
  // --- 1. CHECK THE RAW MASK AND THE ANGULAR BINS ---

  if (nbin < 1
      || nmask < 1
      || !isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI) {
    log_fatal("mask_pair_area_cov needs positive sizes and area in (0,4pi]");
    exit(1);
  }

  // Validate the raw spectrum before interpreting its monopole as area.
  // A power spectrum is a sum of squared moduli, so it cannot be negative.
  // Here the loop index ell is the mask multipole L.
  for (int ell=0; ell<nmask; ell++) {
    if (!isfinite(mask_cl[ell])
        || mask_cl[ell] < 0.0) {
      log_fatal("mask_pair_area_cov: invalid raw mask power at L=%d", ell);
      exit(1);
    }
  }

  // Raw-mask guard: C_0^W = |W_00|^2 = area_sr^2/(4 pi), as derived in the
  // function header. Dividing a raw spectrum by C_0, area_sr or f_sky
  // changes its monopole (unless that divisor is 1), so a normalized
  // spectrum, or one computed for a different footprint area, is rejected.
  // The comparison allows a 1e-8 relative difference for rounding.
  //
  // The negated form also fails for a NaN ratio, and monopole > 0
  // rejects an area so small that area_sr^2 underflows to zero.
  const double monopole = area_sr*area_sr/(4.0*M_PI);
  if (!(monopole > 0.0 && fabs(mask_cl[0]/monopole-1.0) <= 1.e-8)) {
    log_fatal("mask_pair_area_cov needs raw C0=area^2/(4pi)");
    exit(1);
  }

  // Ordered boundaries are needed for a positive spherical annulus area.
  for (int edge=0; edge<=nbin; edge++) {
    if (!isfinite(edges_rad[edge])
        || edges_rad[edge] < 0.0
        || edges_rad[edge] > M_PI) {
      log_fatal("mask_pair_area_cov: angular edge %d outside [0,pi]", edge);
      exit(1);
    }
    if (edge > 0
        && edges_rad[edge] <= edges_rad[edge-1]) {
      log_fatal("mask_pair_area_cov needs strictly increasing edges");
      exit(1);
    }
  }

  // --- 2. MASK SUM AND PAIR AREA, TWO BINS AT A TIME ---

  // A pair is observable only when both positions lie inside the footprint.
  // The mask spectrum describes how the availability of two positions varies
  // with separation:
  //
  //   A(theta) = sum_L (2L+1) C_L^W P_L(cos(theta))
  //
  // is the footprint area weighted by the fraction of each point's ring of
  // radius theta that also lies inside (area_sr at theta = 0, 4 pi on the
  // full sky).
  //
  // The sum sum_L K_bin,L C_L^W is the average of A(theta)/(4 pi) over the
  // bin's area element sin(theta) dtheta, and the factor 8*pi^2*Delta_x
  // below converts the average to the ordered-pair area. Each iteration
  // computes two bins. SIMD accumulates their separate multipole sums, one
  // per lane, so bins are never mixed; each lane adds L = 0, 1, ...,
  // nmask-1 in increasing order.
  #pragma omp parallel for schedule(static)
  for (int bin=0; bin<nbin; bin+=2) {
    // The last group may duplicate its read-only row. Store that bin once.
    // With an odd nbin the final iteration has next = bin, so lane 1
    // repeats lane 0 and is discarded before any store to pair_area.
    const int next = bin+1 < nbin ? bin+1 : bin;
    const double* restrict kernel0 = scalar_kernel[bin];
    const double* restrict kernel1 = scalar_kernel[next];

    // Scalar equivalent for either angular bin b=bin,next:
    //   sum = 0;
    //   for (int ell=0; ell<nmask; ell++) {
    //     sum = fma(scalar_kernel[b][ell], mask_cl[ell], sum);
    //   }
    // The later area factor converts this mask-correlation average into
    // an ordered-pair area. SIMD accumulates two bin averages separately:
    // lane 0 holds the sum of bin and lane 1 the sum of next.

    // scalar: sum_bin = 0.0; sum_next = 0.0;
    // setzero_pd returns a v2d with 0.0 in both lanes: lane 0 starts the
    // sum of K_bin,L*C_L^W for bin, lane 1 the sum for next.
    v2d vsum = simde_mm_setzero_pd();

    // Add one mask multipole to both bin sums. SIMD reuses C_L^W across
    // lanes, but multiplies it by a different bin kernel in each lane.
    // scalar: sum_bin  = fma(kernel0[ell], mask_cl[ell], sum_bin);
    //         sum_next = fma(kernel1[ell], mask_cl[ell], sum_next);
    for (int ell=0; ell<nmask; ell++) {
      // set_pd(high, low) takes lane 1 first: lane 0 = kernel0[ell] =
      // K_bin,L and lane 1 = kernel1[ell] = K_next,L, the scalar operators
      // of two different angular bins at this mask multipole.
      const v2d vkernel = simde_mm_set_pd(kernel1[ell], kernel0[ell]);

      // set1_pd copies the one mask power C_L^W = mask_cl[ell] into both
      // lanes: both bins see the same footprint.
      const v2d vmask = simde_mm_set1_pd(mask_cl[ell]);

      // fmadd_pd: lane 0 = fma(kernel0[ell], mask_cl[ell], sum_bin) and
      // lane 1 = fma(kernel1[ell], mask_cl[ell], sum_next), one rounding on
      // x86 FMA and arm64. Each bin adds K_bin,L*C_L^W to its own sum.
      vsum = simde_mm_fmadd_pd(vkernel, vmask, vsum);
    }

    double sum[2]; // sum_L K_bin,L C_L^W for bin [0] and next [1]

    // scalar: sum[0] = sum_bin; sum[1] = sum_next;
    // storeu_pd writes lane 0 to sum[0] and lane 1 to sum[1]; the two bin
    // sums are not added to each other. The unaligned form accepts this
    // two-double stack array without 16-byte alignment.
    simde_mm_storeu_pd(sum, vsum);

    // Recover each bin's pair area from its harmonic sum. The row check
    // discards the repeated lane when there is an odd number of bins.
    // scalar: pair_area[row] = 8 pi^2 Delta_x(row) sum[lane] for each
    // real row = bin + lane.
    for (int lane=0; lane<2; lane++) {
      const int row = bin+lane;
      if (row < nbin) {
        const double lower = edges_rad[row];
        const double upper = edges_rad[row+1];

        // width = cos(lower)-cos(upper) is the annulus area divided by
        // 2 pi. The sine identity retains precision for narrow annuli.
        const double width = 2.0*sin((upper+lower)/2.0)
                               *sin((upper-lower)/2.0);

        // 8 pi^2 width = (4 pi width)(2 pi). The first factor undoes the
        // scalar operator's 1/(4 pi width) normalization; the 2 pi comes
        // from integrating the second object's azimuth around the first.
        const double area = 8.0*M_PI*M_PI*width*sum[lane];

        pair_area[row] = area;
      }
    }
  }
  for (int bin=0; bin<nbin; bin++) {
    if (!isfinite(pair_area[bin]) || !(pair_area[bin] > 0.0)) {
      log_fatal("mask_pair_area_cov: bin %d has no positive pair area; "
                "check footprint, bins and mask resolution", bin);
      exit(1);
    }
  }
}
