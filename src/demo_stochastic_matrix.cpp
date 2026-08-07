/*!
  \file   demo_stochastic_matrix.cpp
  \brief  Demo usage of SG-t-SNE-Pi 
  Demo usage of SG-t-SNE-Pi with a sparse stochastic graph stored in 
  Matrix Market format. The embedding [N-by-d] is exported in a binary 
  file in row-major storage.

  \author Dimitris Floros
  \date   2019-06-21
*/


#include <iostream>
#include <string>
#include <unistd.h>

#include "sgtsne.hpp"

void printUsage(){
  std::cerr <<
    "Usage: demo_stochastic_matrix <graph.mtx> [options]\n"
    "\n"
    "Embed a precomputed sparse stochastic graph P (Matrix Market .mtx) into\n"
    "d dimensions by minimizing the KL divergence between P and a Student-t\n"
    "kernel over the embedding. Affinities are NOT computed here; feed P.\n"
    "\n"
    "Options:\n"
    "  -l <lambda>    λ rescaling parameter (default 1; 1 skips rescaling)\n"
    "  -d <dims>      Embedding dimensions (default 2; 1, 2, 3 supported)\n"
    "  -a <alpha>     Early exaggeration multiplier on the attractive term\n"
    "                 (default 12)\n"
    "  -m <maxIter>   Maximum gradient-descent iterations (default 1000)\n"
    "  -e <earlyIter> Iterations of early exaggeration (default 250)\n"
    "  -h <h>         Grid box side length (default -1; per-dim 0.5/0.7/1.2)\n"
    "  -p <workers>   Desired worker count (default 0; ignored under OpenCilk)\n"
    "  -t <eta>       Learning rate eta; 0 (default) selects the automatic\n"
    "                 schedule eta = max(200, min(64e3, n*0.1)) where n is the\n"
    "                 number of points (openTSNE main-phase LR schedule)\n"
    "  -M <mom>       Start momentum (default 0.5)\n"
    "  -F <mom>       Final momentum (default 0.8)\n"
    "  -c <iter>      Iteration at which momentum switches (default 250)\n"
    "  -q <tol>       Convergence tolerance on the change in KL error between\n"
    "                 checks; stop early after 3 consecutive checks below tol\n"
    "                 (default 1e-5; -q 0 disables early exit and runs all\n"
    "                 maxIter iterations)\n"
    "\n"
    "Output: embedding.txt (n rows x d columns, row-major) in the current\n"
    "working directory.\n";
}

int main(int argc, char **argv)
{
  // ~~~~~~~~~~ variable declarations
  int opt;
  tsneparams params;
  std::string filename = "test.mtx";
  coord *y;

  // ~~~~~~~~~~ parse inputs

  // ----- retrieve the (non-option) argument:
  if ( (argc <= 1) || (argv[argc-1] == NULL) || (argv[argc-1][0] == '-') ) {
    // there is NO input...
    std::cerr << "No filename provided!" << std::endl;
    printUsage();
    return 1;
  }
  else {
    // there is an input...
    filename = argv[argc-1];
  }

  // ----- retrieve optional arguments

  // Shut GetOpt error messages down (return '?'): 
  opterr = 0;

  while ( (opt = getopt(argc, argv, "l:d:a:m:e:h:p:t:M:F:c:q:")) != -1 ) { 
    switch ( opt ) {
    case 'l':
      sscanf(optarg, "%lf", &params.lambda);
      break;
    case 'd':
      params.d = atoi(optarg);
      break;
    case 'm':
      params.maxIter = atoi(optarg);
      break;
    case 'e':
      params.earlyIter = atoi(optarg);
      break;
    case 'p':
      params.np = atoi(optarg);
      break;
    case 'a':
      sscanf(optarg, "%lf", &params.alpha);
      break;
    case 'h':
      sscanf(optarg, "%lf", &params.h);
      break;
    case 't':
      sscanf(optarg, "%lf", &params.eta);
      break;
    case 'M':
      sscanf(optarg, "%lf", &params.momentum);
      break;
    case 'F':
      sscanf(optarg, "%lf", &params.final_momentum);
      break;
    case 'c':
      params.momSwitchIter = atoi(optarg);
      break;
    case 'q':
      sscanf(optarg, "%lf", &params.conv_tol);
      break;
    case '?':  // unknown option...
      std::cerr << "Unknown option: '" << char(optopt) << "'!" << std::endl;
      break;
    }
  }

  // ~~~~~~~~~~ setup number of workers

#ifndef OPENCILK
  if (getWorkers() != params.np && params.np > 0)
    setWorkers( params.np );
#endif

  params.np = getWorkers();

  // ~~~~~~~~~~ load stochastic graph
  sparse_matrix P = buildPFromMTX( filename.c_str() );
  params.n = P.m;

  // ~~~~~~~~~~ Run SG-t-SNE
  y = sgtsne( P, params );

  // ~~~~~~~~~~ export results
  extractEmbeddingText( y, params.n, params.d );

  // ~~~~~~~~~~ print instruction to show the graph
  std::cout << std::endl << " If gnuplot is installed, issue" << std::endl << std::endl
            << "   gnuplot -e 'set size square; plot \"embedding.txt\" with dots'" << std::endl
            << std::endl << " to visualize the embedding" << std::endl << std::endl;
  

  delete [] y;

}
