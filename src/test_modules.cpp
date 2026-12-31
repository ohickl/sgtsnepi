/*!
  \file   test_modules.cpp
  \brief  

  <long description>

  \author Dimitris Floros
  \date   2019-06-28
*/


#include <iostream>
#include <random>
#include <cstring>
#include <cmath>
#include <algorithm>

#include <cilk/cilk.h>
#include "utils.hpp"
#include "qq.hpp"
#include "pq.hpp"
#include "../csb/csb_wrapper.hpp"
#include "sgtsne.hpp"
#include "stop_test.hpp"

#define N_NUM 3
#define D_NUM 3
#define H_NUM 3

double * generateRandomCoord( int n, int d ){

  double *y = new double [n*d];

  std::uniform_real_distribution<double> unif(0,1);
  std::default_random_engine re;
  
  for (int i=0; i<n*d; i++)
    y[i] = unif(re);

  return y;
  
}

sparse_matrix *generateRandomCSC(int n){

  sparse_matrix *P = new sparse_matrix;
  
  P->n = n; P->m = n;
  
  P->col = new matidx [n+1];

  for (int j=0 ; j<n ; j++)
    P->col[j] = rand() % 10 + 2;

  int cumsum = 0;
  for(int i = 0; i < P->n; i++){     
    int temp = P->col[i];
    P->col[i] = cumsum;
    cumsum += temp;
  }
  P->col[P->n] = cumsum;
  P->nnz = cumsum;

  P->row = new matidx [P->nnz];
  P->val = new matval [P->nnz];

  std::uniform_real_distribution<double> unif(0,1);
  std::default_random_engine re;

  for (int l = 0; l < P->nnz; l++){
    P->row[l] = rand() % n;
    P->val[l] = unif(re);
  }
  
  return P;
  
}



bool testAttractiveTerm( int n, int d){

  bool flag = true;

  double *y  = generateRandomCoord( n, d );
  sparse_matrix *P = generateRandomCSC(n);
  symmetrizeMatrix( P );
 

  double *Fg = new double [n*d] ();
  double *Ft = new double [n*d] ();

  pq( Fg, y, P->val, P->row, P->col, n, d);
  
  // initialize CSB object
  BiCsb<matval, matidx> *csb = NULL;

  // build CSB object (with default workers & BETA)
  csb = prepareCSB<matval, matidx>
    ( P->val, P->row, P->col,
      P->nnz,
      P->m,
      P->n,
      0, 0 );

  csb_pq( NULL, NULL, csb, y, Ft, n, d, 0, 0, 0 );

  double maxErr = 0;
  for (int i = 0; i<n*d; i++)
    maxErr = maxErr < abs( Fg[i] - Ft[i] )
                      ? abs( Fg[i] - Ft[i] )
                      : maxErr;

  if ( maxErr > 1e-10 )
    flag = false;
  
  deallocate(csb);
  delete P;
  delete [] y;
  delete [] Fg;
  delete [] Ft;
  return flag;
  
}

bool testRepulsiveTerm( int n, int d, int np){

  bool flag = true;

  double *y  = generateRandomCoord( n, d );
  double *Fg = new double [n*d] ();
  double *Ft = new double [n*d];

  double h[H_NUM] = {0.05, 0.08, 0.13};

  double zg = computeFrepulsive_exact(Fg, y, n, d);
  
  for (int i = 0; i<H_NUM; i++){

    std::memset( Ft, 0, n*d * sizeof(double) );
    double zt = computeFrepulsive_interp(Ft, y, n, d, h[i], np);

    double maxErr = 0;
    for (int jj = 0; jj<n*d; jj++)
      maxErr = maxErr < abs( Fg[jj] - Ft[jj] )
                      ? abs( Fg[jj] - Ft[jj] )
                      : maxErr;

    if ( maxErr > 1e-7 || abs(zg - zt)/zg > 1e-4 )
      flag = false;
    
  }
      
  delete [] y;
  delete [] Fg;
  delete [] Ft;

  return flag;
  
}


//! Points in two groups with empty grid rows between them.
bool testRepulsiveTermWithGap( int n, int d, int np){

  double *y  = generateRandomCoord( n, d );
  for (int i = 0; i<n*d; i++)
    y[i] = y[i] < 0.5 ? 1.2*y[i] : 0.8 + 1.2*y[i];   // [0,0.6) and [1.4,2)

  double *Fg = new double [n*d] ();
  double *Ft = new double [n*d] ();

  computeFrepulsive_exact(Fg, y, n, d);
  computeFrepulsive_interp(Ft, y, n, d, 0.05, np);

  double err = 0, ref = 0;
  for (int i = 0; i<n*d; i++){
    err += (Fg[i] - Ft[i]) * (Fg[i] - Ft[i]);
    ref += Fg[i] * Fg[i];
  }

  delete [] y;
  delete [] Fg;
  delete [] Ft;

  return std::sqrt( err / ref ) < 1e-3;

}

//! Every point linked to every other one, column-stochastic.
sparse_matrix completeGraph( int n ){

  sparse_matrix P;
  P.m = n; P.n = n; P.nnz = n*(n-1);
  P.col = new matidx [n+1];
  P.row = new matidx [P.nnz];
  P.val = new matval [P.nnz];
  int k = 0;
  for (int j = 0; j<n; j++){
    P.col[j] = k;
    for (int i = 0; i<n; i++)
      if (i != j){ P.row[k] = i; P.val[k++] = 1.0/(n-1); }
  }
  P.col[n] = k;

  return P;

}

//! Every point linked to its neighbours 1 and 17 places away on a ring.
sparse_matrix ringGraph( int n ){

  sparse_matrix P;
  P.m = n; P.n = n; P.nnz = 4*n;
  P.col = new matidx [n+1];
  P.row = new matidx [4*n];
  P.val = new matval [4*n];
  for (int j = 0; j<n; j++){
    int nb[4] = {(j+1)%n, (j+n-1)%n, (j+17)%n, (j+n-17)%n};
    std::sort( nb, nb+4 );
    P.col[j] = 4*j;
    for (int k = 0; k<4; k++){ P.row[4*j+k] = nb[k]; P.val[4*j+k] = 0.25; }
  }
  P.col[n] = 4*n;

  return P;

}

//! A graph too small for the block layout of all workers: same force as without blocks, and a finite embedding.
bool testSmallGraph( int n, int d ){

  sparse_matrix P = completeGraph( n );
  double *x  = generateRandomCoord( n, d );
  double *Fg = new double [n*d] ();
  double *Ft = new double [n*d] ();
  pq( Fg, x, P.val, P.row, P.col, n, d );
  BiCsb<matval, matidx> *csb = prepareCSB<matval, matidx>
    ( P.val, P.row, P.col, P.nnz, P.m, P.n, 0, 0 );
  csb_pq( NULL, NULL, csb, x, Ft, n, d, 0, 0, 0 );

  bool flag = true;
  for (int i = 0; i<n*d; i++)
    if ( !(std::fabs( Fg[i] - Ft[i] ) <= 1e-10) ) flag = false;

  deallocate(csb);
  delete [] x;
  delete [] Fg;
  delete [] Ft;

  tsneparams params;
  params.n = n; params.d = d; params.np = getWorkers();
  params.maxIter = 200; params.earlyIter = 100;   // default learning rate

  coord *y = sgtsne( completeGraph( n ), params );   // prepareCSB has freed P
  for (int i = 0; i<n*d; i++)
    if ( !(std::fabs( y[i] ) < 200) ) flag = false;   // not flown apart, not NaN
  delete [] y;

  return flag;

}

//! Start coordinates belong to the points in input order. One step of size ~0 returns them.
bool testStartOrder( int n, int d ){

  sparse_matrix P = ringGraph( n );

  double *start = new double [n*d];
  for (int i = 0; i<n; i++)
    for (int k = 0; k<d; k++)
      start[i*d+k] = 1e-3 * ( ((i*(2*k+1)) % n) - (n-1)/2.0 );

  tsneparams params;
  params.n = n; params.d = d; params.np = getWorkers();
  params.maxIter = 1; params.earlyIter = 1;
  params.eta = 1e-20; params.conv_tol = 0;

  coord *y = sgtsne( P, params, start );

  bool flag = true;
  for (int i = 0; i<n*d; i++)
    if ( !(std::fabs( y[i] - start[i] ) <= 1e-12) ) flag = false;   // NaN fails

  delete [] start;
  delete [] y;

  return flag;

}


//! The early exit with errors that are not finite, and as before with finite ones.
bool testStopTest(){

  const double bad = std::nan("");
  StopTest stop(0.01);
  bool flag = !stop(2.0, 1.0) && stop(1.0, 0.999) && stop(1.0, 1.1);
  for (int i = 1; i<StopTest::MAX_UNDEFINED; i++) flag = flag && !stop(bad, bad);
  flag = flag && !stop(2.0, 1.0);                                                  // counts from 0 again
  for (int i = 1; i<StopTest::MAX_UNDEFINED; i++) flag = flag && !stop(1.0, bad);
  return flag && stop(bad, 1.0);

}


int main(void)
{

  int n[N_NUM] = {1000, 2000, 3000};
  int d[D_NUM] = {1,2,3};

  std::cout << "\n\n *** TESTING SG-TSNE-PI INSTALLATION ***\n\n";

  int np = getWorkers();
  
  std::cout << " %% Using " << np << " threads\n\n";
  
  std::cout << "\n - Attractive term [PQ]\n";

  int n_pass = 0;
  int n_fail = 0;
  
  for (int i = 0; i < N_NUM; i++){
    for (int j = 0; j < D_NUM; j++){
      std::cout << "   > N = " << n[i] << " D = " << d[j] << "..." << std::flush;

      bool status = testAttractiveTerm(n[i], d[j]);
      n_pass +=  status;
      n_fail += !status;
      
      if ( status )
        std::cout << "PASS" << std::endl;
      else
        std::cout << "FAIL!!!" << std::endl;
    }
  }

  std::cout << "\n - Repulsive term [QQ]\n";

  for (int i = 0; i < N_NUM; i++){
    for (int j = 0; j < D_NUM; j++){
      std::cout << "   > N = " << n[i] << " D = " << d[j] << "..." << std::flush;

      bool status = testRepulsiveTerm(n[i], d[j], np);
      n_pass +=  status;
      n_fail += !status;

      if ( status )
        std::cout << "PASS" << std::endl;
      else
        std::cout << "FAIL!!!" << std::endl;
    }
  }

  std::cout << "\n - Repulsive term with empty grid rows [QQ]\n";

  for (int j = 0; j < D_NUM; j++){
    std::cout << "   > N = " << n[0] << " D = " << d[j] << "..." << std::flush;

    bool status = testRepulsiveTermWithGap(n[0], d[j], np);
    n_pass +=  status;
    n_fail += !status;
    std::cout << (status ? "PASS" : "FAIL!!!") << std::endl;
  }

  bool stopOk = testStopTest();
  n_pass +=  stopOk;
  n_fail += !stopOk;
  std::cout << "\n - Early exit..." << (stopOk ? "PASS" : "FAIL!!!") << std::endl;

  std::cout << "\n - Small graphs\n";

  int small[4] = {5, 9, 33, 70};
  for (int j = 0; j < 4; j++){
    bool ok = testSmallGraph(small[j], 2);
    n_pass +=  ok;
    n_fail += !ok;
    std::cout << "   > N = " << small[j] << " D = 2..." << (ok ? "PASS" : "FAIL!!!") << std::endl;
  }

  std::cout << "\n - Order of the start coordinates\n";

  for (int j = 1; j < D_NUM; j++){
    bool status = testStartOrder(1024, d[j]);
    n_pass +=  status;
    n_fail += !status;
    std::cout << "   > N = 1024 D = " << d[j] << "..." << (status ? "PASS" : "FAIL!!!") << std::endl;
  }

  std::cout << "\n\n *** SUMMARY ***\n";
  std::cout << "  > " << n_pass << " tests passed" << std::endl;
  std::cout << "  > " << n_fail << " tests failed" << std::endl;

  if (n_fail == 0){
    std::cout << "\n *** INSTALLATION SUCESSFUL ***" << std::endl << std::endl;
    return 0;
  } else {
    std::cout << "\n *** INSTALLATION FAILED!!! ***" << std::endl << std::endl;
    return -1;
  }
  
}
