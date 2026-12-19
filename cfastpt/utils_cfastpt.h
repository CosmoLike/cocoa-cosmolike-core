#ifndef __CFASTPT_UTILS_CFASTPT_H
#define __CFASTPT_UTILS_CFASTPT_H
#ifdef __cplusplus
extern "C" {
#endif

int J_table(int Ncols, int Nterms, const int (*terms)[Ncols],
            const double *coeff_A,
                int (*out)[Ncols], double *coeff_out);
int J_table_checked(int Ncols, int Nterms, const int (*terms)[Ncols],
                    const double *coeff_A, int capacity,
                    int (*out)[Ncols], double *coeff_out);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
