
#include <iostream>
#include <complex>
#include <fftw3.h>
#include <cmath>
#include <cilk/cilk.h>
#include "matrix_indexing.hpp"


double kernel1d(double hsq, double i) {
  return pow(1.0 + hsq * i*i, -2);
}

double kernel2d(double hsq, double i, double j) {
  return pow(1.0 + hsq * ( i*i + j*j ), -2);
}

double kernel3d(double hsq, double i, double j, double k) {
  return pow(1.0 + hsq * ( i*i + j*j + k*k ), -2);
}

double const pi = 4 * std::atan(1);

#include "convolution_nopadding_helper.cpp"

void conv1dnopad( double * const PhiGrid,
                  const double * const VGrid,
                  const double h,
                  uint32_t * const nGridDims,
                  const uint32_t nVec,
                  const uint32_t nDim,
                  const uint32_t nProc) {

  // ~~~~~~~~~~~~~~~~~~~~ DEFINE VARIABLES
    fftw_complex *K, *X, *w;
  std::complex<double> *Kc, *Xc, *wc;
  fftw_plan planc_kernel, planc_rhs, planc_inverse;

  // get h^2
  double hsq = h*h;

  // total number of grid points (VGrid's leading dimension)
  uint32_t n1=nGridDims[0];

  // FFTW plan options
  int rank = 1;
  int n[] = {static_cast<int>(n1)};
  int howmany = nVec;
  int idist = n1;
  int odist = n1;
  int istride = 1;
  int ostride = 1;
  int *inembed = NULL, *onembed = NULL;


  // allocate memory for kernel and RHS FFTs
  K = (fftw_complex *) fftw_malloc( n1 * sizeof(fftw_complex) );
  X = (fftw_complex *) fftw_malloc( n1 * nVec * sizeof(fftw_complex) );
  w = (fftw_complex *) fftw_malloc( n1 * sizeof(fftw_complex) );

  Kc = reinterpret_cast<std::complex<double> *> (K);
  Xc = reinterpret_cast<std::complex<double> *> (X);
  wc = reinterpret_cast<std::complex<double> *> (w);
  
  // get twiddle factors
  cilk_for (uint32_t i=0; i<nGridDims[0]; i++)
    wc[i] = std::polar(1.0, -2*pi*i/(2*nGridDims[0]) );

  
  cilk_for (long int i = 0; i < n1; i++)
    Kc[i] = 0.0;
  cilk_for (long int i = 0; i < n1*nVec; i++)
    Xc[i] = 0.0;

  // ~~~~~~~~~~~~~~~~~~~~ SETUP PARALLELISM

#ifndef FFTW_NO_PARALLEL
  fftw_init_threads();
  fftw_plan_with_nthreads(nProc);
#endif
  
  
  // ~~~~~~~~~~~~~~~~~~~~ SETUP FFTW PLANS

  planc_kernel = fftw_plan_dft_1d(n1, K, K, FFTW_FORWARD, FFTW_ESTIMATE);

  planc_rhs = fftw_plan_many_dft(rank, n, howmany, X, inembed,
                                 istride, idist,
                                 X, onembed,
                                 ostride, odist,
                                 FFTW_FORWARD, FFTW_ESTIMATE);

  planc_inverse = fftw_plan_many_dft(rank, n, howmany, X, inembed,
                                     istride, idist,
                                     X, onembed,
                                     ostride, odist,
                                     FFTW_BACKWARD, FFTW_ESTIMATE);
  
  // ============================== EVEN FREQUENCIES
    
  // ~~~~~~~~~~~~~~~~~~~~ SETUP KERNEL
  
  for (uint32_t i=0; i<n1; i++) {
    std::complex<double> tmp( kernel1d( hsq, i ), 0 );
             Kc[i]    += tmp;
    if (i>0) Kc[n1-i] += tmp;
  }

  // ~~~~~~~~~~~~~~~~~~~~ SETUP RHS
  
  for (uint32_t iVec=0; iVec<nVec; iVec++) {
    for (uint32_t i=0; i<n1; i++) {
      Xc[ SUB2IND2D(i, iVec ,n1) ] =
        VGrid[ SUB2IND2D(i, iVec, n1) ];
    }
  }

  // ---------- execute kernel plan
  fftw_execute(planc_kernel);
  
  
  // ---------- execute RHS plan
  fftw_execute(planc_rhs);

  // ~~~~~~~~~~~~~~~~~~~~ HADAMARD PRODUCT
  for (uint32_t jVec=0; jVec<nVec; jVec++) {
    for (uint32_t i=0; i<n1; i++){
      Xc[SUB2IND2D(i,jVec,n1)] = Xc[SUB2IND2D(i,jVec,n1)] *
        Kc[i];
    }
  }

  // ---------- execute inverse plan
  fftw_execute(planc_inverse);

  // ---------- (no conjugate multiplication)
  
  for (uint32_t iVec=0; iVec<nVec; iVec++){
    for (uint32_t i=0; i<n1; i++){
      PhiGrid[ SUB2IND2D(i, iVec, n1) ] =
        Xc[ SUB2IND2D(i, iVec, n1) ].real();
    }
  }

  // ============================== ODD FREQUENCIES

  
  cilk_for (long int i = 0; i < n1; i++)
    Kc[i] = 0.0;
  cilk_for (long int i = 0; i < n1*nVec; i++)
    Xc[i] = 0.0;
  // ~~~~~~~~~~~~~~~~~~~~ SETUP KERNEL
  for (uint32_t i=0; i<n1; i++) {
    std::complex<double> tmp( kernel1d( hsq, i ), 0 );
             Kc[i]    += tmp;
    if (i>0) Kc[n1-i] -= tmp;
  }

  for (uint32_t i=0; i<n1; i++) {
    Kc[i] *= wc[i];
  }

  // ~~~~~~~~~~~~~~~~~~~~ SETUP RHS

  for (uint32_t iVec=0; iVec<nVec; iVec++) {
    for (uint32_t i=0; i<n1; i++) {
      Xc[ SUB2IND2D(i, iVec ,n1) ] =
        VGrid[ SUB2IND2D(i, iVec, n1) ] * wc[i];
    }
  }

  // ---------- execute kernel plan
  fftw_execute(planc_kernel);
  
  // ---------- execute RHS plan
  fftw_execute(planc_rhs);

  // ~~~~~~~~~~~~~~~~~~~~ HADAMARD PRODUCT
  for (uint32_t jVec=0; jVec<nVec; jVec++) {
    for (uint32_t i=0; i<n1; i++){
      Xc[SUB2IND2D(i,jVec,n1)] = Xc[SUB2IND2D(i,jVec,n1)] *
        Kc[i];
    }
  }
  
  // ---------- execute inverse plan
  fftw_execute(planc_inverse);

  
  // ---------- data normalization
  for (uint32_t iVec=0; iVec<nVec; iVec++) {
    for (uint32_t i=0; i<n1; i++) {
      Xc[ SUB2IND2D(i, iVec, n1) ] =
        Xc[ SUB2IND2D(i, iVec, n1) ] *
        std::conj(wc[i]);
    }
  }
  
  for (uint32_t iVec=0; iVec<nVec; iVec++){
    for (uint32_t i=0; i<n1; i++){
      PhiGrid[ SUB2IND2D(i, iVec, n1) ] +=
        Xc[ SUB2IND2D(i, iVec, n1) ].real();
    }
  }

  cilk_for (long int i = 0; i < n1*nVec; i++)
    PhiGrid[i] *= (0.5 / n1);

  // ~~~~~~~~~~~~~~~~~~~~ DESTROY FFTW PLANS
  fftw_destroy_plan( planc_kernel );
  fftw_destroy_plan( planc_rhs );
  fftw_destroy_plan( planc_inverse );
#ifndef FFTW_NO_PARALLEL
  fftw_cleanup_threads();
#endif
  
  // ~~~~~~~~~~~~~~~~~~~~ DE-ALLOCATE MEMORIES
  fftw_free( K );
  fftw_free( X );
  fftw_free( w );
  
}


//! Compute one even/odd quadrant of the 2-D non-periodic convolution.
/*!
  Quadrant \a q isolates one of the four even/odd frequency components by a
  sign pattern on the kernel and twiddle multipliers on the kernel/RHS. Each
  quadrant reads \a VGrid and writes its private contribution into \a PG so
  the four quadrants can run concurrently on disjoint scratch arrays. The
  \a pk / \a pr / \a pi plans are shared read-only FFTW handles; they are
  applied with fftw_execute_dft on this quadrant's arrays (distinct data,
  plan unmodified), which is safe under concurrent execution.
*/
static void conv2d_quadrant( int q,
                             double * const PG,
                             const double * const VGrid,
                             fftw_complex * const X,
                             fftw_complex * const K,
                             const std::complex<double> * const wc,
                             fftw_plan pk, fftw_plan pr, fftw_plan pi,
                             uint32_t n1, uint32_t n2, uint32_t nVec,
                             double hsq ) {

  size_t gsz = (size_t)n1 * n2;
  std::complex<double> *Xc = reinterpret_cast<std::complex<double> *> (X);
  std::complex<double> *Kc = reinterpret_cast<std::complex<double> *> (K);

  // ~~~~~~~~~~~~~~~~~~~~ RESET SCRATCH
  cilk_for (size_t i = 0; i < gsz; i++)
    Kc[i] = 0.0;
  cilk_for (size_t i = 0; i < gsz*nVec; i++)
    Xc[i] = 0.0;

  // ~~~~~~~~~~~~~~~~~~~~ SETUP KERNEL (quadrant-specific sign pattern)
  for (uint32_t j=0; j<n2; j++) {
    for (uint32_t i=0; i<n1; i++) {
      std::complex<double> tmp( kernel2d( hsq, i, j ), 0 );
      if (q == 0) {                       // even-even
        Kc[SUB2IND2D(i,j,n1)]      += tmp;
        if (i>0) Kc[SUB2IND2D(n1-i,j,n1)] += tmp;
        if (j>0) Kc[SUB2IND2D(i,n2-j,n1)] += tmp;
        if (i>0 && j>0) Kc[SUB2IND2D(n1-i,n2-j,n1)] += tmp;
      } else if (q == 1) {                // odd-even
        Kc[SUB2IND2D(i,j,n1)]      += tmp;
        if (i>0) Kc[SUB2IND2D(n1-i,j,n1)] -= tmp;
        if (j>0) Kc[SUB2IND2D(i,n2-j,n1)] += tmp;
        if (i>0 && j>0) Kc[SUB2IND2D(n1-i,n2-j,n1)] -= tmp;
      } else if (q == 2) {                // even-odd
        Kc[SUB2IND2D(i,j,n1)]      += tmp;
        if (i>0) Kc[SUB2IND2D(n1-i,j,n1)] += tmp;
        if (j>0) Kc[SUB2IND2D(i,n2-j,n1)] -= tmp;
        if (i>0 && j>0) Kc[SUB2IND2D(n1-i,n2-j,n1)] -= tmp;
      } else {                            // odd-odd
        Kc[SUB2IND2D(i,j,n1)]      += tmp;
        if (i>0) Kc[SUB2IND2D(n1-i,j,n1)] -= tmp;
        if (j>0) Kc[SUB2IND2D(i,n2-j,n1)] -= tmp;
        if (i>0 && j>0) Kc[SUB2IND2D(n1-i,n2-j,n1)] += tmp;
      }
    }
  }

  // ~~~~~~~~~~~~~~~~~~~~ TWIDDLE MULTIPLICATION ON KERNEL
  if (q == 1 || q == 3)
    for (uint32_t j=0; j<n2; j++)
      for (uint32_t i=0; i<n1; i++)
        Kc[SUB2IND2D(i,j,n1)] *= wc[i];
  if (q == 2 || q == 3)
    for (uint32_t j=0; j<n2; j++)
      for (uint32_t i=0; i<n1; i++)
        Kc[SUB2IND2D(i,j,n1)] *= wc[j];

  // ~~~~~~~~~~~~~~~~~~~~ SETUP RHS (twiddle factors per quadrant)
  if (q == 0) {
    for (uint32_t iVec=0; iVec<nVec; iVec++)
      for (uint32_t j=0; j<n2; j++)
        for (uint32_t i=0; i<n1; i++)
          Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] =
            VGrid[ SUB2IND3D(i, j, iVec, n1, n2) ];
  } else if (q == 1) {
    for (uint32_t iVec=0; iVec<nVec; iVec++)
      for (uint32_t j=0; j<n2; j++)
        for (uint32_t i=0; i<n1; i++)
          Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] =
            VGrid[ SUB2IND3D(i, j, iVec, n1, n2) ] * wc[i];
  } else if (q == 2) {
    for (uint32_t iVec=0; iVec<nVec; iVec++)
      for (uint32_t j=0; j<n2; j++)
        for (uint32_t i=0; i<n1; i++)
          Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] =
            VGrid[ SUB2IND3D(i, j, iVec, n1, n2) ] * wc[j];
  } else {
    for (uint32_t iVec=0; iVec<nVec; iVec++)
      for (uint32_t j=0; j<n2; j++)
        for (uint32_t i=0; i<n1; i++)
          Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] =
            VGrid[ SUB2IND3D(i, j, iVec, n1, n2) ] * wc[j] * wc[i];
  }

  // ---------- execute kernel plan
  fftw_execute_dft(pk, K, K);

  // ---------- execute RHS plan (one transform per vector, in parallel)
  cilk_for (uint32_t v=0; v<nVec; v++)
    fftw_execute_dft(pr, X + (size_t)v*gsz, X + (size_t)v*gsz);

  // ~~~~~~~~~~~~~~~~~~~~ HADAMARD PRODUCT
  for (uint32_t jVec=0; jVec<nVec; jVec++) {
    for (uint32_t j=0; j<n2; j++){
      for (uint32_t i=0; i<n1; i++){
        Xc[SUB2IND3D(i,j,jVec,n1,n2)] = Xc[SUB2IND3D(i,j,jVec,n1,n2)] *
          Kc[SUB2IND2D(i,j,n1)];
      }
    }
  }

  // ---------- execute inverse plan (one transform per vector, in parallel)
  cilk_for (uint32_t v=0; v<nVec; v++)
    fftw_execute_dft(pi, X + (size_t)v*gsz, X + (size_t)v*gsz);

  // ---------- data normalization (conjugate twiddle per quadrant)
  if (q == 0) {
    cilk_for (size_t i = 0; i < gsz*nVec; i++)
      PG[i] = Xc[i].real();
  } else if (q == 1) {
    for (uint32_t iVec=0; iVec<nVec; iVec++) {
      for (uint32_t j=0; j<n2; j++){
        for (uint32_t i=0; i<n1; i++){
          Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] =
            Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] * std::conj(wc[i]);
        }
      }
    }
    cilk_for (size_t i = 0; i < gsz*nVec; i++)
      PG[i] = Xc[i].real();
  } else if (q == 2) {
    for (uint32_t iVec=0; iVec<nVec; iVec++) {
      for (uint32_t j=0; j<n2; j++){
        for (uint32_t i=0; i<n1; i++){
          Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] =
            Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] * std::conj(wc[j]);
        }
      }
    }
    cilk_for (size_t i = 0; i < gsz*nVec; i++)
      PG[i] = Xc[i].real();
  } else {
    for (uint32_t iVec=0; iVec<nVec; iVec++) {
      for (uint32_t j=0; j<n2; j++){
        for (uint32_t i=0; i<n1; i++){
          Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] =
            Xc[ SUB2IND3D(i, j, iVec, n1, n2) ] *
            std::conj(wc[i]) * std::conj(wc[j]);
        }
      }
    }
    cilk_for (size_t i = 0; i < gsz*nVec; i++)
      PG[i] = Xc[i].real();
  }

}


void conv2dnopad( double * const PhiGrid,
                  const double * const VGrid,
                  const double h,
                  uint32_t * const nGridDims,
                  const uint32_t nVec,
                  const uint32_t nDim,
                  const uint32_t nProc ) {

  // ~~~~~~~~~~~~~~~~~~~~ DEFINE VARIABLES
  // Per-quadrant scratch buffers let the four even/odd quadrants of the
  // convolution run concurrently on private arrays.
  fftw_complex *Kq[4], *Xq[4];
  double *PG[4];
  std::complex<double> *wc;
  fftw_plan planc_kernel, planc_rhs, planc_inverse;

  // get h^2
  double hsq = h*h;

  // find the size of the last dimension in FFTW (add padding)
  uint32_t n1=nGridDims[0];
  uint32_t n2=nGridDims[1];
  size_t gsz = (size_t)n1 * n2;

  int rank = 2;
  int n[] = {static_cast<int>(n1), static_cast<int>(n2)};
  int istride = 1;
  int ostride = 1;
  int *inembed = NULL, *onembed = NULL;

  // allocate per-quadrant scratch memory
  for (int q = 0; q < 4; q++) {
    Kq[q] = (fftw_complex *) fftw_malloc( gsz * sizeof(fftw_complex) );
    Xq[q] = (fftw_complex *) fftw_malloc( gsz * nVec * sizeof(fftw_complex) );
    PG[q] = (double *) fftw_malloc( gsz * nVec * sizeof(double) );
  }
  fftw_complex *w = (fftw_complex *) fftw_malloc( n1 * sizeof(fftw_complex) );
  wc = reinterpret_cast<std::complex<double> *> (w);

  // get twiddle factors
  cilk_for (uint32_t i=0; i<nGridDims[0]; i++)
    wc[i] = std::polar(1.0, -2*pi*i/(2*nGridDims[0]) );

  // ~~~~~~~~~~~~~~~~~~~~ SETUP PARALLELISM

#ifndef FFTW_NO_PARALLEL
  fftw_init_threads();
  fftw_plan_with_nthreads(nProc);
#endif

  // ~~~~~~~~~~~~~~~~~~~~ SETUP FFTW PLANS
  // All quadrants share these read-only plans and apply them to their own
  // scratch arrays through the new-array execute functions (the planner
  // itself is not thread-safe, so plans are built on the serial path).
  planc_kernel = fftw_plan_dft_2d(n1, n2, Xq[0], Xq[0], FFTW_FORWARD, FFTW_ESTIMATE);

  planc_rhs = fftw_plan_many_dft(rank, n, 1, Xq[0], inembed,
                                 istride, (int) gsz,
                                 Xq[0], onembed,
                                 ostride, (int) gsz,
                                 FFTW_FORWARD, FFTW_ESTIMATE);

  planc_inverse = fftw_plan_many_dft(rank, n, 1, Xq[0], inembed,
                                     istride, (int) gsz,
                                     Xq[0], onembed,
                                     ostride, (int) gsz,
                                     FFTW_BACKWARD, FFTW_ESTIMATE);

  // ~~~~~~~~~~~~~~~~~~~~ RUN THE FOUR QUADRANTS IN PARALLEL
  cilk_for (int q = 0; q < 4; q++)
    conv2d_quadrant( q, PG[q], VGrid, Xq[q], Kq[q], wc,
                     planc_kernel, planc_rhs, planc_inverse,
                     n1, n2, nVec, hsq );

  // ~~~~~~~~~~~~~~~~~~~~ REDUCE QUADRANT CONTRIBUTIONS
  // Preserve the original accumulation order (even-even, odd-even, even-odd,
  // odd-odd) so the result is deterministic across worker counts and matches
  // the serial implementation up to FFTW codelet roundoff (sub-ULP).
  cilk_for (size_t i = 0; i < gsz*nVec; i++)
    PhiGrid[i] = PG[0][i];
  cilk_for (size_t i = 0; i < gsz*nVec; i++)
    PhiGrid[i] += PG[1][i];
  cilk_for (size_t i = 0; i < gsz*nVec; i++)
    PhiGrid[i] += PG[2][i];
  cilk_for (size_t i = 0; i < gsz*nVec; i++)
    PhiGrid[i] += PG[3][i];

  // ---------- data normalization (unchanged)
  cilk_for (size_t i = 0; i < gsz*nVec; i++)
    PhiGrid[i] *= 0.25 / ((double) n1*n2);

  // ~~~~~~~~~~~~~~~~~~~~ DESTROY FFTW PLANS
  fftw_destroy_plan( planc_kernel );
  fftw_destroy_plan( planc_rhs );
  fftw_destroy_plan( planc_inverse );
#ifndef FFTW_NO_PARALLEL
  fftw_cleanup_threads();
#endif

  // ~~~~~~~~~~~~~~~~~~~~ DE-ALLOCATE MEMORIES
  for (int q = 0; q < 4; q++) {
    fftw_free( Kq[q] );
    fftw_free( Xq[q] );
    fftw_free( PG[q] );
  }
  fftw_free( w );

}

void conv3dnopad( double * const PhiGrid,
                  const double * const VGrid,
                  const double h,
                  uint32_t * const nGridDims,
                  const uint32_t nVec,
                  const uint32_t nDim,
                  const uint32_t nProc ) {
  
  // ~~~~~~~~~~~~~~~~~~~~ DEFINE VARIABLES
  fftw_complex *K, *X, *w;
  std::complex<double> *Kc, *Xc, *wc;
  fftw_plan planc_kernel, planc_rhs, planc_inverse;
  
  // get h^2
  double hsq = h*h;
  
  // find the size of the last dimension in FFTW (add padding)
  uint32_t n1=nGridDims[0];
  uint32_t n2=nGridDims[1];
  uint32_t n3=nGridDims[2];

  int rank = 3;
  int n[] = {static_cast<int>(n1), static_cast<int>(n2), static_cast<int>(n3)};
  int howmany = nVec;
  int idist = n1*n2*n3;
  int odist = n1*n2*n3;
  int istride = 1;
  int ostride = 1;
  int *inembed = NULL, *onembed = NULL;

  // allocate memory for kernel and RHS FFTs
  K = (fftw_complex *) fftw_malloc( n1 * n2 * n3 * sizeof(fftw_complex) );
  X = (fftw_complex *) fftw_malloc( n1 * n2 * n3 * nVec * sizeof(fftw_complex) );
  w = (fftw_complex *) fftw_malloc( n1 * sizeof(fftw_complex) );

  Kc = reinterpret_cast<std::complex<double> *> (K);
  Xc = reinterpret_cast<std::complex<double> *> (X);
  wc = reinterpret_cast<std::complex<double> *> (w);

  // get twiddle factors
  cilk_for (uint32_t i=0; i<nGridDims[0]; i++)
    wc[i] = std::polar(1.0, -2*pi*i/(2*nGridDims[0]) );
  
  cilk_for (long int i = 0; i < n1*n2*n3; i++)
    Kc[i] = 0.0;
  cilk_for (long int i = 0; i < n1*n2*n3*nVec; i++)
    Xc[i] = 0.0;

  // ~~~~~~~~~~~~~~~~~~~~ SETUP PARALLELISM

#ifndef FFTW_NO_PARALLEL
  fftw_init_threads();
  fftw_plan_with_nthreads(nProc);
#endif
  
  // ~~~~~~~~~~~~~~~~~~~~ SETUP FFTW PLANS

  planc_kernel = fftw_plan_dft_3d(n1, n2, n3, K, K, FFTW_FORWARD, FFTW_ESTIMATE);

  planc_rhs = fftw_plan_many_dft(rank, n, howmany, X, inembed,
                                 istride, idist,
                                 X, onembed,
                                 ostride, odist,
                                 FFTW_FORWARD, FFTW_ESTIMATE);

  planc_inverse = fftw_plan_many_dft(rank, n, howmany, X, inembed,
                                     istride, idist,
                                     X, onembed,
                                     ostride, odist,
                                     FFTW_BACKWARD, FFTW_ESTIMATE);

  // ============================== 8 KERNELS
  
  eee( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );

  oee( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );

  eoe( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );

  ooe( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );

  eeo( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );

  oeo( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );

  eoo( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );

  ooo( PhiGrid, VGrid, Xc, Kc, wc,
       planc_kernel, planc_rhs, planc_inverse,
       n1, n2, n3, nVec, hsq );


  for (uint32_t iVec=0; iVec<nVec; iVec++){
    for (uint32_t k=0; k<n3; k++){
      for (uint32_t j=0; j<n2; j++){
        for (uint32_t i=0; i<n1; i++){
          PhiGrid[ SUB2IND4D(i, j, k, iVec, n1, n2, n3) ] *= 0.125 / ((double) n1*n2*n3);
        }
      }
    }
  }
  

  // ~~~~~~~~~~~~~~~~~~~~ DESTROY FFTW PLANS
  fftw_destroy_plan( planc_kernel );
  fftw_destroy_plan( planc_rhs );
  fftw_destroy_plan( planc_inverse );
#ifndef FFTW_NO_PARALLEL
  fftw_cleanup_threads();
#endif
  
  // ~~~~~~~~~~~~~~~~~~~~ DE-ALLOCATE MEMORIES
  fftw_free( K );
  fftw_free( X );
  fftw_free( w );

}
