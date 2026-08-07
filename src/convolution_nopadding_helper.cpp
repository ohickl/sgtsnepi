/*!
  \file   convolution_nopadding_helper.cpp
  \brief  Generic even/odd octant kernel for the 3-D non-periodic convolution.

  Replaces the eight hand-written octant functions (eee/oee/eoe/ooe/eeo/oeo/
  eoo/ooo) with one octant-parameterised routine. Octant \a q is a 3-bit mask:
  bit 0 = odd along i, bit 1 = odd along j, bit 2 = odd along k. For each
  octant the kernel-mirror sign pattern, the twiddle multipliers on the kernel
  and RHS, and the conjugate-twiddle normalisation are reproduced exactly in
  the same multiplication order as the original serial code, so every octant
  is bit-identical to its serial counterpart.

  \author Dimitris Floros / ohickl
  \date   2026-08-07
*/


#ifndef _CONVOLUTION_NOPADDING_HELPER_H_
#define _CONVOLUTION_NOPADDING_HELPER_H_

//! Compute one even/odd octant of the 3-D non-periodic convolution.
/*!
  Octant \a q isolates one of the eight even/odd frequency components by a
  sign pattern on the kernel and twiddle multipliers on the kernel/RHS. Each
  octant reads \a VGrid and writes its private contribution into \a PG so the
  eight octants can run concurrently on disjoint scratch arrays. The \a pk /
  \a pr / \a pi plans are shared read-only FFTW handles; they are applied with
  fftw_execute_dft on this octant's arrays (distinct data, plan unmodified),
  which is safe under concurrent execution.
*/
static void conv3d_octant( int q,
                           double * const PG,
                           const double * const VGrid,
                           fftw_complex * const X,
                           fftw_complex * const K,
                           const std::complex<double> * const wc,
                           fftw_plan pk, fftw_plan pr, fftw_plan pi,
                           uint32_t n1, uint32_t n2, uint32_t n3,
                           uint32_t nVec, double hsq ) {

  size_t gsz = (size_t)n1 * n2 * n3;
  std::complex<double> *Xc = reinterpret_cast<std::complex<double> *> (X);
  std::complex<double> *Kc = reinterpret_cast<std::complex<double> *> (K);

  // octant parity per axis
  const bool oi = (q & 1) != 0;
  const bool oj = (q & 2) != 0;
  const bool ok = (q & 4) != 0;

  // ~~~~~~~~~~~~~~~~~~~~ RESET SCRATCH
  // K is accumulated in place by the kernel build, so it must start at zero;
  // X is fully overwritten by the RHS setup below, so it needs no reset.
  cilk_for (size_t i = 0; i < gsz; i++)
    Kc[i] = 0.0;

  // ~~~~~~~~~~~~~~~~~~~~ SETUP KERNEL (octant-specific sign pattern)
  for (uint32_t k=0; k<n3; k++) {
    for (uint32_t j=0; j<n2; j++) {
      for (uint32_t i=0; i<n1; i++) {
        std::complex<double> tmp( kernel3d( hsq, i, j, k ), 0 );
        Kc[SUB2IND3D(i,j,k,n1,n2)] += tmp;
        if (i>0) Kc[SUB2IND3D(n1-i,j,k,n1,n2)] += oi ? -tmp : tmp;
        if (j>0) Kc[SUB2IND3D(i,n2-j,k,n1,n2)] += oj ? -tmp : tmp;
        if (i>0 && j>0) Kc[SUB2IND3D(n1-i,n2-j,k,n1,n2)] += (oi ^ oj) ? -tmp : tmp;
        if (k>0) Kc[SUB2IND3D(i,j,n3-k,n1,n2)] += ok ? -tmp : tmp;
        if (k>0 && i>0) Kc[SUB2IND3D(n1-i,j,n3-k,n1,n2)] += (oi ^ ok) ? -tmp : tmp;
        if (k>0 && j>0) Kc[SUB2IND3D(i,n2-j,n3-k,n1,n2)] += (oj ^ ok) ? -tmp : tmp;
        if (k>0 && i>0 && j>0) Kc[SUB2IND3D(n1-i,n2-j,n3-k,n1,n2)] += (oi ^ oj ^ ok) ? -tmp : tmp;
      }
    }
  }

  // ~~~~~~~~~~~~~~~~~~~~ TWIDDLE MULTIPLICATION ON KERNEL
  // Apply the axis twiddles in the original serial order (j, then i, then k).
  // For single-axis octants the product equals the axis twiddle exactly, and
  // for multi-axis octants it matches the serial wc[j]*wc[i][*wc[k]] product.
  for (uint32_t kk=0; kk<n3; kk++)
    for (uint32_t jj=0; jj<n2; jj++)
      for (uint32_t ii=0; ii<n1; ii++) {
        std::complex<double> tw(1.0, 0.0);
        if (oj) tw *= wc[jj];
        if (oi) tw *= wc[ii];
        if (ok) tw *= wc[kk];
        Kc[SUB2IND3D(ii,jj,kk,n1,n2)] *= tw;
      }

  // ~~~~~~~~~~~~~~~~~~~~ SETUP RHS (twiddle factors per octant)
  for (uint32_t iVec=0; iVec<nVec; iVec++) {
    for (uint32_t k=0; k<n3; k++) {
      for (uint32_t j=0; j<n2; j++) {
        for (uint32_t i=0; i<n1; i++) {
          std::complex<double> v( VGrid[ SUB2IND4D(i, j, k, iVec, n1, n2, n3) ], 0 );
          if (oj) v *= wc[j];
          if (oi) v *= wc[i];
          if (ok) v *= wc[k];
          Xc[ SUB2IND4D(i, j, k, iVec, n1, n2, n3) ] = v;
        }
      }
    }
  }

  // ---------- execute kernel plan
  fftw_execute_dft(pk, K, K);

  // ---------- execute RHS plan (one transform per vector, in parallel)
  cilk_for (uint32_t v=0; v<nVec; v++)
    fftw_execute_dft(pr, X + (size_t)v*gsz, X + (size_t)v*gsz);

  // ~~~~~~~~~~~~~~~~~~~~ HADAMARD PRODUCT
  for (uint32_t jVec=0; jVec<nVec; jVec++) {
    for (uint32_t k=0; k<n3; k++){
      for (uint32_t j=0; j<n2; j++){
        for (uint32_t i=0; i<n1; i++){
          Xc[SUB2IND4D(i,j,k,jVec,n1,n2,n3)] = Xc[SUB2IND4D(i,j,k,jVec,n1,n2,n3)] *
            Kc[SUB2IND3D(i,j,k,n1,n2)];
        }
      }
    }
  }

  // ---------- execute inverse plan (one transform per vector, in parallel)
  cilk_for (uint32_t v=0; v<nVec; v++)
    fftw_execute_dft(pi, X + (size_t)v*gsz, X + (size_t)v*gsz);

  // ---------- data normalization (conjugate twiddle per octant, serial order)
  for (uint32_t iVec=0; iVec<nVec; iVec++) {
    for (uint32_t k=0; k<n3; k++){
      for (uint32_t j=0; j<n2; j++) {
        for (uint32_t i=0; i<n1; i++) {
          if (oj) Xc[ SUB2IND4D(i, j, k, iVec, n1, n2, n3) ] *= std::conj(wc[j]);
          if (oi) Xc[ SUB2IND4D(i, j, k, iVec, n1, n2, n3) ] *= std::conj(wc[i]);
          if (ok) Xc[ SUB2IND4D(i, j, k, iVec, n1, n2, n3) ] *= std::conj(wc[k]);
        }
      }
    }
  }

  cilk_for (size_t i = 0; i < gsz*nVec; i++)
    PG[i] = Xc[i].real();

}


#endif /* _CONVOLUTION_NOPADDING_HELPER_H_ */
