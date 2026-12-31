/*!
  \file   demo_stochastic_matrix.cpp
  \brief  Demo usage of SG-t-SNE-Pi 
  Demo usage of SG-t-SNE-Pi with a sparse stochastic graph stored in 
  Matrix Market format. The embedding [N-by-d] is exported in a binary 
  file in row-major storage.

  \author Dimitris Floros
  \date   2019-06-21
*/


#include <cmath>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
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
    "  -m <maxIter>   Maximum gradient-descent iterations (default 1000; -m 0\n"
    "                 disables the cap and runs until the -q convergence early\n"
    "                 exit fires; if -q 0 is given as well, clamped to a safe\n"
    "                 100000 iterations)\n"
    "  -e <earlyIter> Iterations of early exaggeration (default 250)\n"
    "  -h <h>         Grid box side length (default -1; per-dim 0.5/0.7/1.2)\n"
    "  -p <workers>   Desired worker count (default 0; ignored under OpenCilk)\n"
    "  -t <eta>       Learning rate eta; 0 (default) selects the automatic\n"
    "                 schedule eta = max(200, min(64e3, n*0.1)) where n is the\n"
    "                 number of points (openTSNE main-phase LR schedule)\n"
    "  -M <mom>       Start momentum (default 0.5)\n"
    "  -F <mom>       Final momentum (default 0.8)\n"
    "  -c <iter>      Iteration at which momentum switches (default 250)\n"
    "  -q <tol>       sign-aware RELATIVE improvement tolerance (fraction of\n"
    "                 KLD). Stop when (prev_kl - kl) <= tol * kl, i.e.\n"
    "                 improvement < tol or regression. Default 0.01 (1%).\n"
    "                 -q 0 disables early exit.\n"
    "  -T             openTSNE twophase schedule: two-phase GD (EE + main) with\n"
    "                 the data-adaptive openTSNE learning rates, momentum\n"
    "                 switched at the EE/main boundary, per-phase sign-aware\n"
    "                 convergence floors/caps. Default OFF (single-eta mode).\n"
    "  -E <eta>       [twophase] EE-phase learning rate; 0 (default) selects\n"
    "                 auto max(2, floor(n/early_exagg)) with early_exagg =\n"
    "                 max(4, min(100, floor(n*0.00025)))\n"
    "  -C <iter>      [twophase] EE-phase iteration cap (default 2000)\n"
    "\n"
    "In twophase mode (-T), -a is the EE exaggeration (0 = auto early_exagg),\n"
    "-t is the MAIN learning rate (0 = auto max(200, min(64e3, n*0.1))), -e is\n"
    "the EE floor (default 250), -m is the MAIN cap (default 10000; floors/caps\n"
    "reproduce openTSNE's while-loop semantics, including the +1 block past the\n"
    "floor), -M/-F set the EE/main momentum, and -c is ignored.\n"
    "  -i <initfile>  Text file with the initial embedding coordinates: n rows\n"
    "                 x d columns of row-major, whitespace-separated values, in\n"
    "                 the same format as the embedding.txt output. A missing\n"
    "                 file or an inconsistent shape (row/column count mismatch\n"
    "                 vs the graph and -d) is an error. Without -i the start is\n"
    "                 random.\n"
    "\n"
    "Output: embedding.txt (n rows x d columns, row-major) AND embedding.bin\n"
    "(n x d float64, row-major) in the current working directory.\n"
    "\n"
    "The graph file may be a Matrix Market .mtx text file or the binary\n"
    "SGTSNEPI_CSR format (magic \"SGTSNEPI_CSR\", uint64 m/n/nnz, then uint32\n"
    "rows/cols + float64 values in 0-based COO); the format is auto-detected.\n";
}

//! Read an initial-embedding file into a row-major n-by-d vector.
/*!
  The file must contain exactly n rows of d whitespace-separated coordinates
  each, matching the embedding.txt output format. On success the vector is
  filled and true is returned; on an unreadable file, a wrong number of rows,
  or a wrong column count on any row, an error is printed and false is
  returned.
*/
static bool readInitFile(const char *path, int n, int d, std::vector<coord> &out){
  std::ifstream in(path);
  if (!in) {
    std::cerr << "Error: cannot open init file '" << path
              << "'" << std::endl;
    return false;
  }
  out.clear();
  out.reserve(static_cast<size_t>(n) * d);
  std::string line;
  int rows = 0;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string word;
    int cols = 0;
    while (ls >> word) {
      char *end;
      coord v = std::strtod(word.c_str(), &end);
      if (*end != '\0' || !std::isfinite(v)) {
        std::cerr << "Error: init file '" << path << "' row " << rows + 1
                  << " holds '" << word << "', not a finite number" << std::endl;
        return false;
      }
      out.push_back(v); ++cols;
    }
    if (cols == 0) continue;   // tolerate blank lines
    if (cols != d) {
      std::cerr << "Error: init file '" << path << "' row " << rows + 1
                << " has " << cols << " values; expected " << d
                << " columns" << std::endl;
      return false;
    }
    ++rows;
  }
  if (rows != n) {
    std::cerr << "Error: init file '" << path << "' has " << rows
              << " rows; expected " << n
              << std::endl;
    return false;
  }
  return true;
}

int main(int argc, char **argv)
{
  // ~~~~~~~~~~ variable declarations
  int opt;
  tsneparams params;
  std::string filename = "test.mtx";
  std::string initfile;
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

  while ( (opt = getopt(argc, argv, "l:d:a:m:e:h:p:t:M:F:c:q:i:TE:C:")) != -1 ) { 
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
    case 'T':
      params.twophase = true;
      break;
    case 'E':
      sscanf(optarg, "%lf", &params.ee_eta);
      break;
    case 'C':
      params.eeCap = atoi(optarg);
      break;
    case 'i':
      initfile = optarg;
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
  std::vector<coord> y_init;
  if (!initfile.empty()) {
    if (!readInitFile(initfile.c_str(), params.n, params.d, y_init)) return 1;
    y = sgtsne( P, params, y_init.data() );
  } else
    y = sgtsne( P, params );

  // ~~~~~~~~~~ export results
  extractEmbeddingText( y, params.n, params.d );
  extractEmbeddingBinary( y, params.n, params.d );

  // ~~~~~~~~~~ print instruction to show the graph
  std::cout << std::endl << " If gnuplot is installed, issue" << std::endl << std::endl
            << "   gnuplot -e 'set size square; plot \"embedding.txt\" with dots'" << std::endl
            << std::endl << " to visualize the embedding" << std::endl << std::endl;
  

  delete [] y;

}
