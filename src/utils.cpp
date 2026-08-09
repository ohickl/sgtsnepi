/*!
  \file   utils.cpp
  \brief  Auxilliary utilities.

  \author Dimitris Floros
  \date   2019-06-20
*/

#include "utils.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdio.h>
#include <fstream>

#include <cilk/cilk_api.h>

void printParams(tsneparams P){

  std::cout << "Number of vertices: " << P.n << std::endl
            << "Embedding dimensions: " << P.d << std::endl
            << "Rescaling parameter λ: " << P.lambda << std::endl
            << "Early exag. multiplier α: " << P.alpha << std::endl
            << "Maximum iterations: " << P.maxIter << std::endl
            << "Early exag. iterations: " << P.earlyIter << std::endl
            << "Box side length h: " << P.h << std::endl
            << "Learning rate η: " << P.eta
            << (P.eta > 0 ? "" : " (auto: max(200, min(64e3, n*0.1)))") << std::endl
            << "Momentum start: " << P.momentum << std::endl
            << "Momentum final: " << P.final_momentum << std::endl
            << "Momentum switch iteration: " << P.momSwitchIter << std::endl
            << "Convergence tolerance: " << P.conv_tol << std::endl
            << "Convergence checks: " << P.conv_checks << std::endl
            << "Drop edges originating from leaf nodes? " << P.dropLeaf << std::endl
            << "Number of processes: " << P.np << std::endl
            << "openTSNE twophase schedule: " << (P.twophase ? "on" : "off") << std::endl
            << "EE learning rate η: " << P.ee_eta
            << (P.ee_eta > 0 ? "" : " (auto: max(2, n/early_exagg))") << std::endl
            << "EE iteration cap: " << P.eeCap << std::endl;
  
}

double randn() {
  double x, y, radius;
  do {
    x = 2 * (rand() / ((double) RAND_MAX + 1)) - 1;
    y = 2 * (rand() / ((double) RAND_MAX + 1)) - 1;
    radius = (x * x) + (y * y);
  } while((radius >= 1.0) || (radius == 0.0));
  radius = sqrt(-2 * log(radius) / radius);
  x *= radius;
  y *= radius;
  return x;
}

//! Magic bytes of the binary CSR format (see buildPFromCSR).
static const char SGTSNEPI_CSR_MAGIC[] = "SGTSNEPI_CSR";
static const size_t SGTSNEPI_CSR_MAGIC_LEN = sizeof( SGTSNEPI_CSR_MAGIC ) - 1;

sparse_matrix buildPFromMTX( const char *filename ){

  // ----- detect the binary SGTSNEPI_CSR format and route to buildPFromCSR
  // so a single entry point (and the existing .mtx test fixtures) keep
  // working while the demo accepts the faster binary graph as well.
  {
    std::ifstream probe( filename, std::ios::binary );
    if ( probe ) {
      char magic[12];
      probe.read( magic, SGTSNEPI_CSR_MAGIC_LEN );
      if ( probe.gcount() == (std::streamsize) SGTSNEPI_CSR_MAGIC_LEN &&
           std::memcmp( magic, SGTSNEPI_CSR_MAGIC, SGTSNEPI_CSR_MAGIC_LEN ) == 0 ) {
        probe.close();
        return buildPFromCSR( filename );
      }
    }
  }

  // ~~~~~~~~~~ variable declarations
  sparse_matrix P;
  matval *val_coo;
  matidx *row_coo, *col_coo;

  // ~~~~~~~~~~ read matrix
  
  // open the file
  std::ifstream fin( filename );

  // ignore headers and comments
  while (fin.peek() == '%') fin.ignore(2048, '\n');

  // read defining parameters
  fin >> P.m >> P.n >> P.nnz;

  // allocate space for COO format
  val_coo = new matval [P.nnz];
  row_coo = new matidx [P.nnz];
  col_coo = new matidx [P.nnz];

  // read the COO data
  for (int l = 0; l < P.nnz; l++)
    fin >> row_coo[l] >> col_coo[l] >> val_coo[l];

  // close connection to file
  fin.close();

  // ~~~~~~~~~~ transform COO to CSC
  P.val = new matval [P.nnz];
  P.row = new matidx [P.nnz];
  P.col = new matidx [P.n+1] ();

  // ----- find the correct column sizes
  for (int l = 0; l < P.nnz; l++){            
    P.col[ col_coo[l]-1 ]++;
  }

  for(int i = 0, cumsum = 0; i < P.n; i++){     
    int temp = P.col[i];
    P.col[i] = cumsum;
    cumsum += temp;
  }
  P.col[P.n] = P.nnz;
  
  // ----- copy the row indices to the correct place
  for (int l = 0; l < P.nnz; l++){
    int col = col_coo[l]-1;
    int dst = P.col[col];
    P.row[dst] = row_coo[l]-1;
    P.val[dst] = val_coo[l];
    
    P.col[ col ]++;
  }
  
  // ----- revert the column pointers
  for(int i = 0, last = 0; i < P.n; i++) {     
    int temp = P.col[i];
    P.col[i] = last;

    last = temp;
  }

  // ~~~~~~~~~~ deallocate memory
  delete [] val_coo;
  delete [] row_coo;
  delete [] col_coo;

  // ~~~~~~~~~~ return value
  return P;
  
}


sparse_matrix buildPFromCSR( const char *filename ){

  // ~~~~~~~~~~ open the file in binary mode
  std::ifstream fin( filename, std::ios::binary );
  if ( !fin ) {
    std::cerr << "Error: cannot open binary CSR file '" << filename
              << "'" << std::endl;
    exit(1);
  }

  // ----- read and validate the magic header
  char magic[12];
  fin.read( magic, SGTSNEPI_CSR_MAGIC_LEN );
  if ( fin.gcount() != (std::streamsize) SGTSNEPI_CSR_MAGIC_LEN ||
       std::memcmp( magic, SGTSNEPI_CSR_MAGIC, SGTSNEPI_CSR_MAGIC_LEN ) != 0 ) {
    std::cerr << "Error: '" << filename
              << "' is not a SGTSNEPI_CSR binary file" << std::endl;
    exit(1);
  }

  // ----- read the defining parameters (uint64 header)
  uint64_t m64 = 0, n64 = 0, nnz64 = 0;
  fin.read( reinterpret_cast<char *>(&m64), sizeof(uint64_t) );
  fin.read( reinterpret_cast<char *>(&n64), sizeof(uint64_t) );
  fin.read( reinterpret_cast<char *>(&nnz64), sizeof(uint64_t) );

  sparse_matrix P;
  P.m   = static_cast<int>( m64 );
  P.n   = static_cast<int>( n64 );
  P.nnz = static_cast<int>( nnz64 );

  if ( P.nnz < 0 || P.nnz > 2000000000 ) {
    std::cerr << "Error: implausible nnz " << nnz64
              << " in binary CSR file '" << filename << "'" << std::endl;
    exit(1);
  }

  // ----- read the raw COO arrays (0-based, row-major)
  matidx *row_coo = new matidx [P.nnz];
  matidx *col_coo = new matidx [P.nnz];
  matval *val_coo = new matval [P.nnz];

  fin.read( reinterpret_cast<char *>(row_coo), sizeof(matidx) * P.nnz );
  fin.read( reinterpret_cast<char *>(col_coo), sizeof(matidx) * P.nnz );
  fin.read( reinterpret_cast<char *>(val_coo), sizeof(matval) * P.nnz );
  fin.close();

  // ~~~~~~~~~~ transform COO (0-based) to CSC
  P.val = new matval [P.nnz];
  P.row = new matidx [P.nnz];
  P.col = new matidx [P.n+1] ();

  // ----- find the correct column sizes
  for (int l = 0; l < P.nnz; l++){
    P.col[ col_coo[l] ]++;
  }

  for(int i = 0, cumsum = 0; i < P.n; i++){
    int temp = P.col[i];
    P.col[i] = cumsum;
    cumsum += temp;
  }
  P.col[P.n] = P.nnz;

  // ----- copy the row indices to the correct place
  for (int l = 0; l < P.nnz; l++){
    int col = col_coo[l];
    int dst = P.col[col];
    P.row[dst] = row_coo[l];
    P.val[dst] = val_coo[l];
    P.col[ col ]++;
  }

  // ----- revert the column pointers
  for(int i = 0, last = 0; i < P.n; i++) {
    int temp = P.col[i];
    P.col[i] = last;
    last = temp;
  }

  // ~~~~~~~~~~ deallocate memory
  delete [] val_coo;
  delete [] row_coo;
  delete [] col_coo;

  // ~~~~~~~~~~ return value
  return P;

}


void extractEmbeddingText( double *y, int n, int d ){

  std::ofstream f ("embedding.txt");

  if (f.is_open())
    {
      // Full round-trip precision (max_digits10 for double = 17): the text
      // export must be exactly as precise as the binary export so
      // np.loadtxt(embedding.txt) == np.fromfile(embedding.bin).
      f.precision( 17 );
      for (int i = 0 ; i < n ; i++ ){
        for (int j = 0 ; j < d ; j++ ){
          f << y[i*d + j] << " ";
        }
        f << std::endl;
      }

      f.close();
    }   
  
}


void extractEmbedding( double *y, int n, int d ){

  FILE * pFile;
  pFile = fopen ("embedding.bin", "wb");

  fwrite(y , sizeof(double), n*d, pFile);
  fclose(pFile);
  return;
}


void extractEmbeddingBinary( double *y, int n, int d ){
  extractEmbedding( y, n, d );
}

#ifndef OPENCILK
void setWorkers(int n){
  std::string str = std::to_string(n);

  __cilkrts_end_cilk();
  if ( 0!=__cilkrts_set_param("nworkers", str.c_str() ) )
    std::cerr << "Error setting workers" << std::endl;
}
#endif

int getWorkers(){
  return __cilkrts_get_nworkers();
}

double * readXfromMTX( const char *filename, int *n, int *d ){

  // ~~~~~~~~~~ variable declarations
  double *X;
  // ~~~~~~~~~~ read matrix
  
  // open the file
  std::ifstream fin( filename );

  // ignore headers and comments
  while (fin.peek() == '%') fin.ignore(2048, '\n');

  // read defining parameters
  fin >> n[0] >> d[0];

  // allocate space for COO format
  X = new double [n[0] * d[0]];

  // read the COO data
  for (int j = 0; j < d[0]; j++)
    for (int l = 0; l < n[0]; l++)
      fin >> X[l*d[0] + j];

  // close connection to file
  fin.close();


  // ~~~~~~~~~~ return value
  return X;
  
}

// ##################################################
// FUNCTIONS IMPLEMENTED BY VAN DER MAATEN TO INPUT/OUTPUT DATA
// IN THE SAME FORMAT

// Function that loads data from a t-SNE file
// Note: this function does a malloc that should be freed elsewhere
bool vdm_load_data(double** data, int* n, int* d, int* no_dims, double* theta, double* perplexity, int* rand_seed, int* max_iter) {

  // Open file, read first 2 integers, allocate memory, and read the data
  FILE *h;
  if((h = fopen("data.dat", "r+b")) == NULL) {
    printf("Error: could not open data file.\n");
    return false;
  }
  fread(n, sizeof(int), 1, h);             // number of datapoints
  fread(d, sizeof(int), 1, h);             // original dimensionality
  fread(theta, sizeof(double), 1, h);      // gradient accuracy
  fread(perplexity, sizeof(double), 1, h); // perplexity
  fread(no_dims, sizeof(int), 1, h);       // output dimensionality
  fread(max_iter, sizeof(int),1,h);        // maximum number of iterations
  *data = new double [*d * *n];
  if(*data == NULL) { printf("Memory allocation failed!\n"); exit(1); }
  fread(*data, sizeof(double), *n * *d, h);         // the data
  if(!feof(h)) fread(rand_seed, sizeof(int), 1, h); // random seed
  fclose(h);
  printf("Read the %i x %i data matrix successfully!\n", *n, *d);
  return true;
}

// Function that saves map to a t-SNE file
void vdm_save_data(double* data, int* landmarks, double* costs, int n, int d) {

  // Open file, write first 2 integers and then the data
  FILE *h;
  if((h = fopen("result.dat", "w+b")) == NULL) {
    printf("Error: could not open data file.\n");
    return;
  }
  fwrite(&n, sizeof(int), 1, h);
  fwrite(&d, sizeof(int), 1, h);
  fwrite(data, sizeof(double), n * d, h);
  fwrite(landmarks, sizeof(int), n, h);
  fwrite(costs, sizeof(double), n, h);
  fclose(h);
  printf("Wrote the %i x %i data matrix successfully!\n", n, d);
}
