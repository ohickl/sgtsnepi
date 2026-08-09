/*!
  \file   sgtsne.hpp
  \brief  SG-t-SNE-Pi header with structure and function definitions.

  The main procedure definition, responsible for parsing the data
  and the parameters, preprocessing the input, running the
  gradient descent iterations and returning.

  \author Dimitris Floros
  \date   2019-06-21
*/


#ifndef SGTSNE_HPP
#define SGTSNE_HPP

#include "types.hpp"


//! List of SG-t-SNE-Pi parameters
/*! 
  A list of parameters available in SG-t-SNE-Pi, with default values
  specified.
*/
typedef struct {

  int    d         = 2;         //!< Number of embedding dimensions
  double lambda    = 1;         //!< λ rescaling parameter
  double alpha     = 12;        //!< Early exaggeration multiplier
  int    maxIter   = 1000;      //!< Maximum number of iterations
  int    earlyIter = 250;       //!< Number of early exaggeration iterations
  double eta       = 0;         //!< Gradient descent learning rate; 0 = auto max(200, min(64e3, n*0.1))
  double momentum       = 0.5;         //!< Momentum start value
  double final_momentum = 0.8;         //!< Momentum end value
  int    momSwitchIter  = 250;         //!< Iteration at which momentum switches
  double conv_tol       = 0.01;       //!< Sign-aware RELATIVE improvement tolerance (fraction of KLD); stop when (prev_kl - kl) <= tol * kl, i.e. improvement < tol or regression; 0 disables early exit
  int    conv_checks    = 3;           //!< [ABI compat] ignored by the GD loop: the single sign-aware improvement check replaces the old consecutive-streak rule
  double ee_eta         = 0;           //!< [twophase] EE-phase learning rate; 0 = auto max(2, floor(n/early_exagg))
  int    eeCap          = 2000;        //!< [twophase] EE-phase iteration cap (openTSNE EE cap)
  bool   twophase       = false;       //!< [twophase] enable the openTSNE two-phase schedule (EE + main); default OFF preserves the single-eta behaviour
  int    n         = 0;         //!< Number of vertices
  double h         = -1;        //!< Grid side length (accuracy control)
  bool   dropLeaf  = false;     //!< Drop edges originating from leaf nodes?
  int    np        = 0;         //!< Number of CILK workers (processes)
  
} tsneparams; 


//! Sparse matrix structure in CSC format
/*!
  Custom structure to hold the elements of a CSC sparse matrix format.
*/
typedef struct {

  int m;        //!< Number of rows
  int n;        //!< Number of columns
  int nnz;      //!< Number of nonzero elements
  
  matidx * row; //!< Rows indices (NNZ length)
  matidx * col; //!< Columns offset (N+1 length)
  matval * val; //!< Values (NNZ length)
  
} sparse_matrix;

// include utility functions
#include "utils.hpp"


//! Embed the sparse stochastic graph P
/*!
  Compute the embedding of the input stochastic graph P. 
  A list of parameters are defined in the tsneparams structure.
  

  \return [d-by-N] The embedding coordinates
*/
coord* sgtsne(sparse_matrix P,            //!< The sparse stochastic graph P in CSC storage
              tsneparams params,          //!< A struct with the SG-t-SNE parameters
              coord *y_in = nullptr,      //!< [Optional] The embedding coordinates
              double **timeInfo = nullptr //!< [Optional] Returns timing information
              );


//! Perplexity equalization
/*!

  The input as the kNN graph of a dataset, of size [(k+1)-by-N]. The
  (k+1) input must contain the self-loop as the first element. Both
  the indices and the distances are needed.


  \return The CSC sparse column-stochastic all-kNN, after perplexity equalization.
*/
sparse_matrix perplexityEqualization( int *I,    //!< [(k+1)-by-N] array with the neighbor IDs
                                      double *D, //!< [(k+1)-by-N] array with the neighbor distances
                                      int n,     //!< [scalar] Number of data points N
                                      int nn,    //!< [scalar] Number of neighbors k
                                      double u   //!< [scalar] Perplexity u
                                      );


#endif /* _SGTSNE_H_ */
