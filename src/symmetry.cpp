/*
 * Copyright (c) 2020-2022 University of Michigan.
 *
 */

#include <green/params/params.h>

#include <complex>

#include "green/symmetry/symmetry.h"

using namespace std::literals::complex_literals;

namespace green::symmetry {

  kq_map::kq_map(const symmetry_base& kpt_sym, const symmetry_base& qpt_sym) {
    size_t nk = kpt_sym.nk();
    size_t nq = qpt_sym.nk();
    dtensor<2> kmesh = kpt_sym.mesh();
    dtensor<2> qmesh = qpt_sym.mesh();
    _q_from_k1k2.resize(nk, nk);
    _k1_from_k2q.resize(nk, nq);
    _k2_from_k1q.resize(nk, nq);
    for (int i = 0; i < nk; ++i) {
      dtensor<1> ki = kmesh(i);
      for (int j = 0; j < nk; ++j) {
        dtensor<1> kj = kmesh(j);
        auto       kq = details::momentum_transfer(ki, kj);
        int        q  = details::find_pos(kq, qmesh);
        _k2_from_k1q(i, q) = j;
        _k1_from_k2q(j, q) = i;
        _q_from_k1k2(i, j) = q;
      }
    }
  }

  brillouin_zone_utils::brillouin_zone_utils(const green::params::params& p) : _k_symmetry(p), _q_symmetry(p),
    _kq_map(_k_symmetry, _q_symmetry) {
    const dtensor<2>&    k_mesh = _k_symmetry.mesh();
    size_t nk = _k_symmetry.nk();
    size_t ink = _k_symmetry.ink();
    size_t nq = _q_symmetry.nk();

    _X2C = false;
    size_t nao = _k_symmetry.nao();
    size_t nso = _k_symmetry.nso();
    if (nao != nso) {_X2C = true;}

    _T_k_to_r.resize(nk, nk);
    _T_r_to_k.resize(nk, nk);
    _nkpw   = 1.0 / double(nk);
    _nqpw   = 1.0 / double(nq);

    auto [nkx, nky, nkz] = _k_symmetry.nk_list();
    if (nkx * nky * nkz != (int)nk)
      throw symmetry_incorrect_input_error(
          "nk_list [" + std::to_string(nkx) + "," + std::to_string(nky) + "," + std::to_string(nkz) +
          "] is inconsistent with nk=" + std::to_string(nk));
    dtensor<2> rmesh_scaled(nk, 3);
    for (int r = 0; r < nk; ++r) {
      int rx             = r / (nky * nkz);
      int ry             = (r / nkz) % nky;
      int rz             = r % nkz;
      rmesh_scaled(r, 0) = double(rx);
      rmesh_scaled(r, 1) = double(ry);
      rmesh_scaled(r, 2) = double(rz);
      for (int k = 0; k < nk; ++k) {
        auto kr         = rmesh_scaled(r, 0) * k_mesh(k, 0) + rmesh_scaled(r, 1) * k_mesh(k, 1) + rmesh_scaled(r, 2) * k_mesh(k, 2);
        _T_k_to_r(r, k) = std::exp(-2i * M_PI * kr) * _nkpw;
        _T_r_to_k(k, r) = std::exp(2i * M_PI * kr);
      }
    }
  }

  template <typename tensor_t>
  void brillouin_zone_utils::k_to_r(const tensor_t& in, tensor_t& out) const {
    size_t dim1  = in.shape()[0];
    size_t dim_k = std::accumulate(in.shape().begin() + 1, in.shape().end(), 1ul, std::multiplies<size_t>());
    size_t dim_r = std::accumulate(out.shape().begin() + 1, out.shape().end(), 1ul, std::multiplies<size_t>());
    assert(dim_k == dim_r);
    CMMatrixXcd f_k(in.data(), dim1, dim_k);
    MMatrixXcd  f_r(out.data(), dim1, dim_r);
    f_r = (_T_k_to_r * f_k).eval();
  }
  template <typename tensor_t>
  void brillouin_zone_utils::r_to_k(const tensor_t& in, tensor_t& out) const {
    size_t dim1  = in.shape()[0];
    size_t dim_r = std::accumulate(in.shape().begin() + 1, in.shape().end(), 1ul, std::multiplies<size_t>());
    size_t dim_k = std::accumulate(out.shape().begin() + 1, out.shape().end(), 1ul, std::multiplies<size_t>());
    assert(dim_k == dim_r);
    CMMatrixXcd f_r(in.data(), dim1, dim_r);
    MMatrixXcd  f_k(out.data(), dim1, dim_k);
    f_k = (_T_r_to_k * f_r).eval();
  }

#ifndef FT_BZ_OP
#define FT_BZ_OP(N)                                                                           \
  template void brillouin_zone_utils::k_to_r(const ztensor<N>& in, ztensor<N>& out) const; \
  template void brillouin_zone_utils::r_to_k(const ztensor<N>& in, ztensor<N>& out) const;
#endif

  FT_BZ_OP(4)
  FT_BZ_OP(3)
  FT_BZ_OP(2)
  FT_BZ_OP(1)

}  // namespace green::symmetry
