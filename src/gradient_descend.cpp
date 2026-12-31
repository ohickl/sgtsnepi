/*!
  \file   gradient_descend.cpp
  \brief  

  <long description>

  \author Dimitris Floros
  \date   2019-06-20
*/


#include <iostream>
#include "gradient_descend.hpp"
#include <algorithm>
#include <cmath>
#include "stop_test.hpp"
#include <cfloat>
#include <cstdlib>
#include <climits>
#include <limits>
#include <cilk/cilk.h>
#include <cilk/opadd_reducer.h>

#include "timers.hpp"
#include "qq.hpp"

//! Up to this many points the repulsive forces are summed over all pairs.
static const int EXACT_POINTS = 256;

template <class dataPoint>
void compute_dy(dataPoint       * const dy,
		dataPoint const * const Fattr,
		dataPoint const * const Frep,
		int               const N,
		int               const dim,
                dataPoint         const alpha){


  cilk_for (int k = 0; k < N*dim; k++)
    dy[k] = alpha * Fattr[k] - Frep[k];

}

template <class dataPoint>
void update_positions(dataPoint * const dY,
		      dataPoint * const uY,
		      int         const N,
		      int         const no_dims,
		      dataPoint * const Y,
		      dataPoint * const gains,
		      double      const momentum,
		      double      const eta){


  // Update gains
  cilk_for(int i = 0; i < N * no_dims; i++){
    gains[i] = (sign(dY[i]) != sign(uY[i])) ? (gains[i] + .2) : (gains[i] * .8);
    if(gains[i] < .01) gains[i] = .01;
    uY[i] = momentum * uY[i] - eta * gains[i] * dY[i];
  }

  // Cut long steps, as openTSNE does (max_step_norm = 5): with few points the
  // learning rate is too high, and the points fly apart without this limit.
  const double maxStep = 5;
  cilk_for(int n = 0; n < N; n++){
    double norm = 0;
    for(int d = 0; d < no_dims; d++) norm += uY[n*no_dims + d] * uY[n*no_dims + d];
    norm = sqrt( norm );
    for(int d = 0; d < no_dims; d++){
      if(norm > maxStep) uY[n*no_dims + d] *= maxStep / norm;
      Y[n*no_dims + d] += uY[n*no_dims + d];
    }
  }

  // find mean
  dataPoint meany[no_dims];
  for (int i = 0; i < no_dims; i++){
    dataPoint cilk_reducer(cilk::zero<dataPoint>, cilk::plus<dataPoint>) meany_reducer = 0;
    cilk_for (int j = i; j < N*no_dims; j += no_dims)
      meany_reducer += Y[j];
    meany[i] = meany_reducer / N;
  }

  // zero-mean
  cilk_for(int n = 0; n < N; n++) {
    for(int d = 0; d < no_dims; d++) {
      Y[n*no_dims + d] -= meany[d];
    }
  }
  
}


template <class dataPoint>
double compute_gradient(dataPoint *dy,
                        double *timeFrep,
                        double *timeFattr,
			tsneparams params,
			dataPoint *y,
			BiCsb<dataPoint, unsigned int> * csb,
                        double *timeInfo){


  // ----- parse input parameters
  int d = params.d;
  int n = params.n;

  // ----- timing
  struct timeval start;

  // ----- Allocate memory
  dataPoint * Fattr = new dataPoint [n*d] ();
  dataPoint * Frep  = new dataPoint [n*d] ();

  // ------ Compute PQ (fattr)
  start = tsne_start_timer();
  csb_pq( NULL, NULL, csb, y, Fattr, n, d, 0, 0, 0 );
  if (timeInfo != nullptr) {
    timeInfo[0] = tsne_stop_timer("PQ", start);
    *timeFattr += timeInfo[0];
  } else
    *timeFattr += tsne_stop_timer("PQ", start);
  
  // ------ Compute QQ (frep)
  start = tsne_start_timer();
  double zeta;
  if (n <= EXACT_POINTS) {
    // The grid loses too many digits when few points lie far apart: the sum
    // over all pairs (zeta) can come out negative and turn the forces around.
    zeta = computeFrepulsive_exact(Frep, y, n, d);
    if (timeInfo != nullptr) std::fill(timeInfo + 1, timeInfo + 6, 0.0);
  } else if (timeInfo != nullptr)
    zeta = computeFrepulsive_interp(Frep, y, n, d, params.h, params.np,
                                           &timeInfo[1]);
  else
    zeta = computeFrepulsive_interp(Frep, y, n, d, params.h, params.np);
  *timeFrep += tsne_stop_timer("QQ", start);

  // ----- Compute gradient (dY)
  compute_dy(dy, Fattr, Frep, n, d, params.alpha);
  
  // ----- Free-up memory
  delete [] Fattr;
  delete [] Frep;
  return zeta;
}

/*!
  \brief openTSNE two-phase gradient-descent schedule.

  Reproduces binny1's pca_tsne.embed() GD schedule (EE + main) as closely as
  this architecture allows:

    EE   : alpha = early_exagg = max(4, min(100, floor(n*0.00025))),
           eta = max(2, floor(n/early_exagg)), momentum = params.momentum (0.5),
           floor = params.earlyIter (250), cap = params.eeCap (2000)
    main : alpha = 1, eta = max(200, min(64e3, n*0.1)),
           momentum = params.final_momentum (0.8),
           floor = 500 (openTSNE constant, warm-start off), cap = params.maxIter

  Each phase runs 125-iteration blocks (openTSNE opt_cycle). EE starts with
  the openTSNE 3-iteration bootstrap. Convergence is openTSNE's sign-aware
  single check evaluated at block boundaries:

    stop when (prev_kl - kl) <= conv_tol * kl

  The floor is evaluated BEFORE each block, so the first eligible check lands
  one block past the floor exactly as in openTSNE's while-loop. The reported
  cost mirrors openTSNE's embedding.kl_divergence: plain KL(P||Q), computed
  with alpha=1 even during the exaggerated EE phase. Gains and the momentum
  velocity are carried continuously across the bootstrap/EE/main phases, like
  openTSNE's persistent gradient_descent optimizer.

  Note: the per-iteration timeInfo array is not filled (the demo passes
  nullptr; only the MATLAB MEX path uses it, and it does not enable twophase).

  At the end of the run the lowest-KL embedding reached at any block boundary
  (best-state) is restored into y if the final block regressed above it. Only
  the coordinates are restored; gains/velocity are left at their final values.
*/
static void kl_minimization_twophase(coord* y, tsneparams params,
                                   BiCsb<matval, matidx> *csb,
                                   double **timeInfo) {
  (void) timeInfo;
  int    n = params.n;
  int    d = params.d;
  const int opt_cycle = 125;

  // ----- data-adaptive parameters (openTSNE formulas, int truncation)
  double ee_alpha = params.alpha;                     // -a; 0 = auto
  if (ee_alpha <= 0)
    ee_alpha = std::max(4.0, std::min(100.0, std::floor(n * 0.00025)));
  double ee_eta = params.ee_eta;                      // -E; 0 = auto
  if (ee_eta <= 0)
    ee_eta = std::max(2.0, std::floor(n / ee_alpha));
  double main_eta = params.eta;                       // -t; 0 = auto
  if (main_eta <= 0)
    main_eta = std::max(200.0, std::min(64e3, std::floor(n * 0.1)));

  const int ee_floor   = params.earlyIter;            // -e
  const int ee_cap     = params.eeCap;                // -C
  const int main_floor = 500;                         // openTSNE constant (no warm-start)
  int main_cap   = params.maxIter;                    // -m
  if (main_cap <= 0) main_cap = INT_MAX;              // -m 0 keeps the unbounded spirit
  const double conv_tol = params.conv_tol;            // -q; 0 disables early exit

  std::cout << "[twophase] early_exagg=" << ee_alpha
            << " lr_ee=" << ee_eta << " lr_main=" << main_eta
            << " EE floor/cap=" << ee_floor << "/" << ee_cap
            << " main floor/cap=" << main_floor << "/" << main_cap
            << " momentum=" << params.momentum << "->" << params.final_momentum
            << " tol=" << conv_tol << std::endl;

  // ----- allocate once; gains + velocity persist across all phases
  coord* dy    = new coord [n*d];
  coord* uy    = new coord [n*d];
  coord* gains = new coord [n*d];
  for (int i = 0; i < n*d; i++) { uy[i] = .0; gains[i] = 1.0; }

  // ----- best-state restore
  // Track the lowest-KL embedding reached at any block boundary (EE and main)
  // and restore it into y at the end if the final block regressed. Only the
  // coordinates y are restored (a checkpoint of the embedding); the gains and
  // momentum velocity are never rolled back.
  coord* best_y = new coord [n*d];
  matval best_cost = std::numeric_limits<double>::infinity();
  int best_iter = -1;
  const char* best_stage = nullptr;
  auto consider_best = [&](const char* stage, int iter, matval C) {
    if (C < best_cost) {
      std::copy(y, y + n*d, best_y);
      best_cost = C;
      best_iter = iter;
      best_stage = stage;
    }
  };

  double timeFattr = 0.0, timeFrep = 0.0;
  double stageAcc[6] = {0,0,0,0,0,0};

  auto run_block = [&](int n_iters, double alpha, double eta,
                       double momentum) -> coord {
    params.alpha = alpha;
    coord zeta = 0;
    for (int it = 0; it < n_iters; it++) {
      double perIter[6];
      zeta = compute_gradient(dy, &timeFrep, &timeFattr, params, y, csb, perIter);
      for (int s = 0; s < 6; s++) stageAcc[s] += perIter[s];
      update_positions<coord>(dy, uy, n, d, y, gains, momentum, eta);
    }
    return zeta;
  };

  // Reported cost = plain KL(P||Q), matching openTSNE embedding.kl_divergence.
  auto report_cost = [&](coord zeta) -> matval {
    return tsne_cost(csb, y, n, d, 1.0, zeta);
  };

  // ----- EE phase (3-iteration bootstrap, then 125-cycle blocks)
  coord zeta = run_block(3, ee_alpha, ee_eta, params.momentum);
  int ee_iter = 3;
  matval kl_prev = report_cost(zeta);
  matval kl = kl_prev;
  matval kl_diff;
  StopTest ee_stop(conv_tol);
  bool stop = false;
  consider_best("EE", ee_iter, kl_prev);

  while (ee_iter <= ee_cap &&
         (conv_tol <= 0 || ee_iter <= ee_floor || !stop)) {
    zeta = run_block(opt_cycle, ee_alpha, ee_eta, params.momentum);
    ee_iter += opt_cycle;
    matval C = report_cost(zeta);
    kl_diff = kl_prev - C;
    if (ee_iter > ee_floor) stop = ee_stop(kl_prev, C);
    kl_prev = C;
    kl = C;
    std::cout << "EE iteration " << ee_iter << ": error is " << C
              << " (KLDRC: " << (kl != 0 ? 100.0 * kl_diff / kl : 0.0)
              << "%)" << std::endl;
    consider_best("EE", ee_iter, C);
  }
  std::cout << "EE phase ended after " << ee_iter << " iterations" << std::endl;

  // ----- main phase
  int main_iter = 0;
  kl_prev = report_cost(zeta);
  kl = kl_prev;
  StopTest main_stop(conv_tol);
  stop = false;

  while (main_iter <= main_cap &&
         (conv_tol <= 0 || main_iter <= main_floor || !stop)) {
    zeta = run_block(opt_cycle, 1.0, main_eta, params.final_momentum);
    main_iter += opt_cycle;
    matval C = report_cost(zeta);
    kl_diff = kl_prev - C;
    if (main_iter > main_floor) stop = main_stop(kl_prev, C);
    kl_prev = C;
    kl = C;
    std::cout << "Main iteration " << main_iter << ": error is " << C
              << " (KLDRC: " << (kl != 0 ? 100.0 * kl_diff / kl : 0.0)
              << "%)" << std::endl;
    consider_best("main", main_iter, C);
  }

  // ----- best-state restore: if the final block's cost regressed above the
  // best embedding reached anywhere in the run, restore that best embedding.
  matval final_cost = kl;
  if (best_cost < final_cost || (std::isfinite(best_cost) && !std::isfinite(final_cost))) {
    std::copy(best_y, best_y + n*d, y);
    std::cout << "[twophase] best-state restore: restored y (cost "
              << final_cost << " -> " << best_cost << ") from " << best_stage
              << " iteration " << best_iter << std::endl;
  } else {
    std::cout << "[twophase] best-state restore: no restore (final cost "
              << final_cost << " <= best " << best_cost << ")" << std::endl;
  }
  delete [] best_y;

  delete [] dy;
  delete [] uy;
  delete [] gains;

  std::cout << " --- Time spent in each module --- \n" << std::endl;
  std::cout << " Attractive forces: " << timeFattr
            << " sec [" << timeFattr / (timeFattr + timeFrep) * 100
            << "%] |  Repulsive forces: " << timeFrep
            << " sec [" << timeFrep / (timeFattr + timeFrep) * 100
            << "%]" << std::endl;
  std::cout << " Per-stage: PQ=" << stageAcc[0]
            << " Gridding=" << stageAcc[1]
            << " S2G=" << stageAcc[2]
            << " G2G=" << stageAcc[3]
            << " G2S=" << stageAcc[4]
            << " F&Z=" << stageAcc[5]
            << " [sum=" << (stageAcc[0]+stageAcc[1]+stageAcc[2]+stageAcc[3]+stageAcc[4]+stageAcc[5])
            << "]" << std::endl;
}

void kl_minimization(coord* y,
                     tsneparams params, 
                     BiCsb<matval, matidx> *csb,
                     double **timeInfo = nullptr){

  if (params.twophase) {
    kl_minimization_twophase(y, params, csb, timeInfo);
    return;
  }

  // ----- t-SNE hard coded parameters - Same as in vdM's code
  int    stop_lying_iter = params.earlyIter, mom_switch_iter = params.momSwitchIter;
  double momentum = params.momentum, final_momentum = params.final_momentum;
  int    iterPrint = 125;  // Check cadence (matches openTSNE opt_cycle)
  
  double timeFattr = 0.0;
  double timeFrep  = 0.0;
  double stageAcc[6] = {0,0,0,0,0,0};

  struct timeval start;

  int    n = params.n;
  int    d = params.d;
  int    max_iter = params.maxIter;

  // -m 0 disables the iteration cap: run until the -q convergence early exit
  // fires. If early exit is also disabled (-q 0), clamp to a sane safety cap
  // so the run always terminates.
  if (max_iter <= 0) {
    max_iter = (params.conv_tol > 0) ? INT_MAX : 100000;
    std::cout << "Iteration cap disabled (maxIter = " << params.maxIter
              << "): running until convergence"
              << ((params.conv_tol > 0)
                    ? " (early exit on)"
                    : " (early exit off; safety cap 100000)")
              << std::endl;
  }

  // ----- Learning rate: native auto-eta (openTSNE LR schedule) unless overridden
  // A non-positive eta (-t 0, the default) selects
  //   eta = max(200, min(64e3, n * 0.1))
  double eta = params.eta;
  if (eta <= 0) {
    eta = std::max(200.0, std::min(64e3, n * 0.1));
    std::cout << "Learning rate eta auto (n = " << n << "): eta = "
              << eta << std::endl;
  }

  // ----- Convergence-based early exit parameters
  // 0 tolerance disables early exit; otherwise stop on the FIRST sign-aware
  // improvement check (every iterPrint iterations) that fails to improve
  // the KLD by at least conv_tol relative to the current error.
  double conv_tol = params.conv_tol;
  matval err_prev = 0;
  StopTest stop(conv_tol);

  coord zeta = 0;

  // ----- Allocate memory
  coord* dy    = new coord [n*d];
  coord* uy    = new coord [n*d];
  coord* gains = new coord [n*d];

  // ------ Initialize
  for(int i = 0; i < n*d; i++){
    uy[i] =  .0;
    gains[i] = 1.0;
  }  

  // ----- Print precision
  if (sizeof(y[0]) == 4)
    std::cout << "Working with single precision" << std::endl;
  else if (sizeof(y[0]) == 8)
    std::cout << "Working with double precision" << std::endl;

  // ----- Start t-SNE iterations
  start = tsne_start_timer();
  for(int iter = 0; iter < max_iter; iter++) {

    // ----- Gradient calculation
    if (timeInfo == nullptr) {
      double perIter[6];
      zeta = compute_gradient(dy, &timeFrep, &timeFattr, params, y, csb,
                              perIter);
      for (int s = 0; s < 6; s++) stageAcc[s] += perIter[s];
    } else {
      zeta = compute_gradient(dy, &timeFrep, &timeFattr, params, y, csb,
                              timeInfo[iter]);
      for (int s = 0; s < 6; s++) stageAcc[s] += timeInfo[iter][s];
    }
    // ----- Position update
    update_positions<coord>(dy, uy, n, d, y, gains, momentum, eta);

    // Stop lying about the P-values after a while, and switch momentum
    if(iter == stop_lying_iter) {
      params.alpha = 1;
    }

    // Change momentum after a while
    if(iter == mom_switch_iter){
      momentum = final_momentum;
    }
    
    // Print out progress
    if( iter % iterPrint == 0 || iter == max_iter - 1 ) {
      matval C = tsne_cost( csb, y, n, d, params.alpha, zeta );
      if(iter == 0){
        std::cout << "Iteration " << iter+1
                  << ": error is " << C
                  << std::endl;
	
      } else {
        double iterTime = tsne_stop_timer("QQ", start);
        std::cout << "Iteration " << iter
                  << ": error is " << C
                  << " (" << iterPrint << " iterations in " << iterTime
                  << " seconds)"
                  << std::endl;

        start = tsne_start_timer();
      }

      // ----- Convergence-based early exit (openTSNE-style, single sign-aware check)
      // Every iterPrint iterations compare the KLD against the previous check.
      // With a fixed learning rate and momentum the gradient descent ORBITS a
      // local minimum on real data: the KLD oscillates ±3-5% around a plateau,
      // so the old 3-consecutive |dKL|/KL < tol% rule never fired and every
      // run burned all maxIter iterations. openTSNE (pca_tsne.optimize, opt_cycle
      // = 125) instead stops on a SINGLE sign-aware check per block:
      //   improve = kl_prev - kl;   stop when improve <= tol * kl
      // i.e. improvement fell below 1% OR the error regressed (improve < 0,
      // which makes the condition true because the RHS is non-negative).
      // params.conv_checks is ignored by the GD loop (kept for ABI compat).
      // openTSNE twophase: the convergence stop is NEVER evaluated before the
      // main-phase floor (earlyIter + 500). openTSNE's pca_tsne.optimize uses
      // `main_iter <= 500` as the floor before any early-exit logic, so the
      // first eligible check here is the first iterPrint multiple >= earlyIter
      // + 500. Before the floor only err_prev is kept fresh, so the first
      // eligible check compares against the KLD at the floor.
      if (conv_tol > 0 && iter > 0) {
        if (iter >= params.earlyIter + 500) {
          if (stop(err_prev, C)) {
            std::cout << "Convergence detected at iteration " << iter + 1
                      << ": improvement < tol% (KLD prev->cur: "
                      << err_prev << " -> " << C
                      << ", tol = " << conv_tol << "); stopping early (maxIter = "
                      << params.maxIter << ")" << std::endl;
            break;
          }
        }
      }
      err_prev = C;
    }
    
  }

  // ----- Print statistics (time spent at PQ and QQ)
  std::cout << " --- Time spent in each module --- \n" << std::endl;
  std::cout << " Attractive forces: " << timeFattr
            << " sec [" << timeFattr / (timeFattr + timeFrep) * 100
            << "%] |  Repulsive forces: " << timeFrep
            << " sec [" << timeFrep / (timeFattr + timeFrep) * 100
            << "%]" << std::endl;
  std::cout << " Per-stage: PQ=" << stageAcc[0]
            << " Gridding=" << stageAcc[1]
            << " S2G=" << stageAcc[2]
            << " G2G=" << stageAcc[3]
            << " G2S=" << stageAcc[4]
            << " F&Z=" << stageAcc[5]
            << " [sum=" << (stageAcc[0]+stageAcc[1]+stageAcc[2]+stageAcc[3]+stageAcc[4]+stageAcc[5])
            << "]" << std::endl;


  delete [] dy;
  delete [] uy;
  delete [] gains;
}


// ***** EXPLICIT INSTATIATION

template
double compute_gradient(double *dy,
                        double *timeFrep,
                        double *timeFattr,
			tsneparams params,
			double *y,
			BiCsb<double, unsigned int> * csb,
                        double *timeInfo);

// template
// double compute_gradient(float *dy,
//                         double *timeFrep,
//                         double *timeFattr,
// 			tsneparams params,
// 			float *y,
// 			BiCsb<float, unsigned int> * csb,
//                         double *timeInfo);
