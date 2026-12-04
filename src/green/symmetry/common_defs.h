#ifndef GREEN_SYMMETRY_COMMON_DEFS_H
#define GREEN_SYMMETRY_COMMON_DEFS_H

#include <green/h5pp/archive.h>
#include <green/ndarray/ndarray.h>
#include <green/ndarray/ndarray_math.h>
#include <green/params/params.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>

namespace green::symmetry {
  // Tolerances for k-point floating-point comparisons
  const double K_POINT_EQ_TOL   = 1e-12; // for k-point equality (find_pos)
  const double K_POINT_WRAP_TOL = 1e-12; // for wrapping into BZ (wrap)
  const double K_POINT_ZERO_TOL = 1e-12; // for zeroing small values (wrap)
  template <size_t D>
  using itensor = green::ndarray::ndarray<int, D>;
  template <size_t D>
  using dtensor = green::ndarray::ndarray<double, D>;
  template <size_t D>
  using ztensor = green::ndarray::ndarray<std::complex<double>, D>;

  template <typename T>
  using Op_t = std::function<T(const T& val)>;

  template <typename T>
  Op_t<T> conj_op = [](const T& val) { return std::conj(val); };

  template <typename T>
  Op_t<T> no_op = [](const T& val) { return val; };

  // Matrix types
  template <typename prec>
  using MatrixX   = Eigen::Matrix<prec, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using MatrixXcd = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using MatrixXcf = Eigen::Matrix<std::complex<float>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using MatrixXd  = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  // Matrix-Map types
  template <typename prec>
  using MMatrixX   = Eigen::Map<Eigen::Matrix<prec, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using MMatrixXcd = Eigen::Map<Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using MMatrixXcf = Eigen::Map<Eigen::Matrix<std::complex<float>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using MMatrixXd  = Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  // Const Matrix-Map types
  template <typename prec>
  using CMMatrixX   = Eigen::Map<const Eigen::Matrix<prec, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using CMMatrixXcd = Eigen::Map<const Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using CMMatrixXcf = Eigen::Map<const Eigen::Matrix<std::complex<float>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  using CMMatrixXd  = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;

  namespace details {
    inline bool same_kpoint(const dtensor<1>& a, const dtensor<1>& b, double tolerance = K_POINT_EQ_TOL) {
      for (size_t j = 0; j < a.shape()[0]; ++j)
        if (!(std::abs(a(j) - b(j)) < tolerance)) return false;
      return true;
    }

    /**
     * Find index of k-point `k` in reciprocal grid `kmesh`
     *
     * @param k - point to be found
     * @param kmesh - reciprocal space grid
     * @return index of `k` in `kmesh` or throws an error
     */
    inline int find_pos(const dtensor<1>& k, const dtensor<2>& kmesh) {
      for (size_t i = 0; i < kmesh.shape()[0]; ++i) {
        if (same_kpoint(k, kmesh(i))) return i;
      }
      throw std::logic_error("K point (" + std::to_string(k(0)) + ", " + std::to_string(k(1)) + ", " + std::to_string(k(2)) +
                             ") has not been found in the mesh.");
    }

    /**
     * Wrap k-point into the first Brillouin zone
     *
     * @param k - current k-point
     * @return k-point from the first Brillouin zone that is equivivalent to a given k-point
     */
    inline dtensor<1> wrap(const dtensor<1>& k) {
      dtensor<1> kk = k.copy();
      for (size_t j = 0; j < kk.shape()[0]; ++j) {
        // Wrap values slightly above 1.0 back into [0,1)
        while ((kk(j) - (1.0 - K_POINT_WRAP_TOL)) > 0.0) {
          kk(j) -= 1.0;
        }
        // Snap very small values to zero
        if (std::abs(kk(j)) < K_POINT_ZERO_TOL) {
          kk(j) = 0.0;
        }
        // Wrap negative values into [0,1)
        while (kk(j) < 0) {
          kk(j) += 1.0;
        }
      }
      return kk;
    };

    using rational_kpoint = std::array<std::int64_t, 3>;

    /** Integer part of a lattice coordinate with a positive denominator. */
    inline std::int64_t floor_divide(std::int64_t numerator, std::int64_t denominator) {
      return numerator / denominator - (numerator % denominator < 0);
    }

    /** Wrap an exact reciprocal coordinate with a positive denominator. */
    inline std::int64_t wrap(std::int64_t numerator, std::int64_t denominator) {
      const auto remainder = numerator % denominator;
      return remainder < 0 ? remainder + denominator : remainder;
    }

    /** Wrap exact reciprocal coordinates with a common positive denominator. */
    inline rational_kpoint wrap(rational_kpoint numerators, std::int64_t denominator) {
      for (auto& value : numerators) value = wrap(value, denominator);
      return numerators;
    }

    /** Return the wrapped momentum transfer from k2 to k1. */
    inline dtensor<1> momentum_transfer(const dtensor<1>& k1, const dtensor<1>& k2) { return wrap(k1 - k2); }

    /** Return the same transfer for lattice coordinates with a common denominator. */
    inline rational_kpoint momentum_transfer(rational_kpoint k1, const rational_kpoint& k2, std::int64_t denominator) {
      for (std::size_t axis = 0; axis < k1.size(); ++axis) k1[axis] -= k2[axis];
      return wrap(k1, denominator);
    }
  }  // namespace details

  /**
   * Define names of parameters that are needed brillouin_zone_utils
   * @param p - parameters object
   */
  inline void define_parameters(green::params::params& p) { p.define<std::string>("input_file", "Input file"); }
}

#endif // GREEN_SYMMETRY_COMMON_DEFS_H
