/*!
  \file   stop_test.hpp
  \brief  Early exit of the gradient descent.
*/

#ifndef STOP_TEST_HPP
#define STOP_TEST_HPP

#include <cmath>

//! Stop when the error improves by no more than tol times its value.
/*!
  An error that is not finite says nothing about progress: the descent goes on,
  but not for more than MAX_UNDEFINED checks in a row, so that it always ends.
*/
struct StopTest {

  static const int MAX_UNDEFINED = 8;
  double tol;
  int    undefined;

  explicit StopTest( double tol ) : tol(tol), undefined(0) {}

  bool operator()( double previous, double current ){
    if ( !std::isfinite(previous) || !std::isfinite(current) )
      return ++undefined >= MAX_UNDEFINED;
    undefined = 0;
    return previous - current <= tol * current;
  }

};

#endif
