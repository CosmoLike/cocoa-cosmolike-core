#ifndef COSMOLIKE_PK_SCRATCH_H
#define COSMOLIKE_PK_SCRATCH_H

#include <stdint.h>
#include <stdlib.h>
#include "cosmolike/basics.h"
#include "log.c/src/log.h"

// One 64-byte-aligned row, in elements. Check its byte size before
// multiplying by the span of a row. malloc1d_generic checks all rows.
static inline size_t pk_scratch_stride(size_t count, size_t element_size)
{
  const size_t align = 64;
  if (!element_size || align % element_size) {
    log_fatal("REPT: element size %zu must divide 64 bytes", element_size);
    exit(EXIT_FAILURE);
  }
  const size_t elements = align / element_size;
  if (count > (SIZE_MAX - align) / element_size) {
    log_fatal("REPT: scratch row size overflow");
    exit(EXIT_FAILURE);
  }
  return ((count + elements - 1) / elements) * elements;
}

// The few pointer assignments for a small matrix require no OpenMP team.
// The caller frees rows[0], the only owning pointer.
static inline void pk_scratch_rows(double** rows, int nrows, int cols)
{
  const size_t stride = pk_scratch_stride((size_t)cols, sizeof(double));
  rows[0] = malloc1d_generic((size_t)nrows, stride * sizeof(double));
  for (int i = 1; i < nrows; i++) {
    rows[i] = rows[0] + (size_t)i * stride;
  }
}

#endif
