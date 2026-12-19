#ifndef __CFASTPT_UTILS_CFASTPT_H
#define __CFASTPT_UTILS_CFASTPT_H
#ifdef __cplusplus
extern "C" {
#endif

// J_table: expands each input row {alpha, beta, l1, l2, l} of terms
// into the rows {alpha, beta, J1, J2, Jk} whose coupling coefficient
// coeff_B (a product of Wigner 3-j and 6-j symbols) is nonzero, and
// sets coeff_out[row] = coeff_A[i] * coeff_B. Ncols is 5: columns 0-4
// are read and written. Returns the number of rows written; when no
// row survives it prints a message and exits.
//
// Capacity: this legacy entry point has no capacity argument. New
// callers use J_table_checked, which stops before writing past capacity.
// get_FPT_IA allocates the triangle-inequality bound from Nmax_from_terms.
int J_table(
    int Ncols,                 // columns per FAST-PT term
    int Nterms,                // number of FAST-PT terms
    const int (*terms)[Ncols], // FAST-PT term indices
    const double *coeff_A,     // input term coefficients
    int (*out)[Ncols],         // output array
    double *coeff_out          // output term coefficients
  );
// Same expansion with an explicit output-row capacity. It exits on a bad
// shape, capacity or pointer, and before it would write a row past capacity.
int J_table_checked(
    int Ncols,                 // columns per FAST-PT term
    int Nterms,                // number of FAST-PT terms
    const int (*terms)[Ncols], // FAST-PT term indices
    const double *coeff_A,     // input term coefficients
    int capacity,              // output capacity
    int (*out)[Ncols],         // output array
    double *coeff_out          // output term coefficients
  );

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
