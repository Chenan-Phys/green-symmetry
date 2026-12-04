/*
 * Copyright (c) 2026 University of Michigan.
 *
 */

#include "green/symmetry/integral_pair_map.h"
#include "green/symmetry/common_defs.h"
#include "green/symmetry/except.h"

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace green::symmetry {
  namespace {
    using complex = std::complex<double>;
    using matrix  = MatrixXcd;
    using integer = std::int64_t;
    using point   = details::rational_kpoint;
    template <std::size_t Rank>
    using index_tensor = green::ndarray::ndarray<integer, Rank>;

    constexpr std::size_t metadata_bound = 128ul * 1024 * 1024;
    constexpr integer lattice_bound = integer{1} << 31;
    static_assert(sizeof(complex) == 2 * sizeof(double));

    [[noreturn]] void invalid(const std::string& message) {
      throw symmetry_incorrect_input_error("Space-group integral archive: " + message);
    }

    struct handle {
      hid_t id;
      herr_t (*close)(hid_t);
      handle(hid_t value, herr_t (*closer)(hid_t)) : id(value), close(closer) {
        if (id < 0) invalid("HDF5 open failed");
      }
      ~handle() {
        if (id >= 0) close(id);
      }
      operator hid_t() const { return id; }
      handle(const handle&) = delete;
      handle(handle&& other) noexcept : id(std::exchange(other.id, H5I_INVALID_HID)), close(other.close) {}
    };

    // H5PP owns files and datasets. Check the archive's exact shape and
    // datatype before allocating or letting HDF5 convert the contents.
    template <class T>
    h5pp::object checked_dataset(const h5pp::archive& file, const std::string& name,
                                 const std::vector<hsize_t>& expected) {
      if (!file.is_data(name)) invalid("missing dataset: " + name);
      auto data = file[name];
      handle space(H5Dget_space(data.current_id()), H5Sclose);
      const auto rank = H5Sget_simple_extent_ndims(space);
      std::vector<hsize_t> shape(expected.size());
      if (rank != static_cast<int>(expected.size()) || H5Sget_simple_extent_type(space) == H5S_NULL ||
          H5Sget_simple_extent_dims(space, shape.data(), nullptr) < 0 || shape != expected)
        invalid("bad shape: " + name);
      handle type(H5Dget_type(data.current_id()), H5Tclose);
      if constexpr (std::is_same_v<T, double>) {
        if (H5Tget_class(type) != H5T_FLOAT || H5Tget_size(type) != 8) invalid("wrong float64 layout: " + name);
      } else if constexpr (std::is_same_v<T, std::string>) {
        if (H5Tget_class(type) != H5T_STRING) invalid("non-string dataset: " + name);
      } else if (H5Tget_class(type) != H5T_INTEGER || H5Tget_size(type) > sizeof(integer)) {
        invalid("wrong integer layout: " + name);
      }
      return data;
    }

    integer read_integer(const h5pp::archive& file, const std::string& name) {
      const auto data = checked_dataset<integer>(file, name, {});
      integer result{};
      if (H5Dread(data.current_id(), H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &result) < 0)
        invalid("read failed: " + name);
      return result;
    }

    template <class T, std::size_t Rank>
    green::ndarray::ndarray<T, Rank> read_array(const h5pp::archive& file, const std::string& name,
                                               const std::array<std::size_t, Rank>& dimensions) {
      const std::vector<hsize_t> expected(dimensions.begin(), dimensions.end());
      const auto data = checked_dataset<T>(file, name, expected);
      std::size_t count = 1;
      for (auto dimension : dimensions) {
        if (dimension > metadata_bound / sizeof(T) || (dimension && count > metadata_bound / sizeof(T) / dimension))
          invalid("descriptor exceeds 128 MiB array bound: " + name);
        count *= dimension;
      }
      green::ndarray::ndarray<T, Rank> result(dimensions);
      const hid_t type = std::is_same_v<T, double> ? H5T_NATIVE_DOUBLE : H5T_NATIVE_INT64;
      if (count && H5Dread(data.current_id(), type, H5S_ALL, H5S_ALL, H5P_DEFAULT, result.data()) < 0)
        invalid("read failed: " + name);
      return result;
    }

    template <class Read>
    std::string read_string(hid_t type, Read read, const std::string& name) {
      if (H5Tis_variable_str(type) > 0) {
        char* text = nullptr;
        auto status = read(&text);
        std::unique_ptr<char, decltype(&H5free_memory)> owned(text, &H5free_memory);
        if (status < 0) invalid("string read failed: " + name);
        return text ? text : "";
      }
      const std::size_t length = H5Tget_size(type);
      if (length > 4096) invalid("oversized string: " + name);
      std::vector<char> text(length + 1, 0);
      if (read(text.data()) < 0) invalid("string read failed: " + name);
      return text.data();
    }

    handle scalar_attribute(const h5pp::archive& file, const std::string& name) {
      if (!file.has_attribute(name)) invalid("missing attribute: " + name);
      handle attr(H5Aopen(file.current_id(), name.c_str(), H5P_DEFAULT), H5Aclose);
      handle space(H5Aget_space(attr), H5Sclose);
      if (H5Sget_simple_extent_type(space) != H5S_SCALAR) invalid("non-scalar attribute: " + name);
      return attr;
    }

    std::string attribute(const h5pp::archive& file, const std::string& name) {
      const auto attr = scalar_attribute(file, name);
      handle type(H5Aget_type(attr), H5Tclose);
      if (H5Tget_class(type) != H5T_STRING) invalid("non-string attribute: " + name);
      const auto value = read_string(type, [&](void* text) { return H5Aread(attr, type, text); }, name);
      if (value.empty()) invalid("empty attribute: " + name);
      return value;
    }

    std::string string_dataset(const h5pp::archive& file, const std::string& name) {
      const auto data = checked_dataset<std::string>(file, name, {});
      handle type(H5Dget_type(data.current_id()), H5Tclose);
      return read_string(type, [&](void* text) { return H5Dread(data.current_id(), type, H5S_ALL, H5S_ALL, H5P_DEFAULT, text); },
                         name);
    }
    void close_matrix(const matrix& actual, const matrix& expected, const std::string& what) {
      if (actual.rows() != expected.rows() || actual.cols() != expected.cols() || !actual.allFinite() || !expected.allFinite())
        invalid(what + " dimensions/nonfinite data");
      for (Eigen::Index i = 0; i < actual.size(); ++i)
        if (std::abs(actual.data()[i] - expected.data()[i]) > 1e-10 + 1e-10 * std::abs(expected.data()[i]))
          invalid(what + " covariance failed");
    }
  }  // namespace

  struct integral_pair_map::implementation {
    std::string                directory, fingerprint, kind, gauge_id, basis;
    std::size_t                nk, nao, naux, nrep, nq, nops, capacity, descriptor = 0, budget, resident = 0, peak = 0;
    integer                    denominator, qdenominator;
    integral_reader_statistics stats;
    index_tensor<1> inverses, counts;
    index_tensor<2> mesh, qmesh, reps, pair_rep, pair_op, tr, ex, pair_q, translations, translation_denominators, mult, point_maps;
    index_tensor<3> rotations, carries;
    index_tensor<4> wraps;
    struct sparse {
      index_tensor<1> offsets, rows, columns;
      dtensor<1> values;
      dtensor<3> phases;
    } orbital, auxiliary;
    std::vector<bool> orbital_validated;
    std::vector<matrix> stored_x, stored_inverse;
    struct entry {
      std::shared_ptr<const matrix>    value;
      std::list<std::string>::iterator position;
    };
    std::list<std::string>       recent;
    std::map<std::string, entry> cache;

    template <std::size_t Rank>
    index_tensor<Rank> read_indices(const h5pp::archive& file, const std::string& name,
                                    const std::array<std::size_t, Rank>& shape) {
      auto data = read_array<integer, Rank>(file, "sg/" + name, shape);
      descriptor += data.size() * sizeof(integer);
      return data;
    }

    implementation(const std::string& path, const std::string& expected, const std::string& expected_kind, std::size_t bytes) :
        directory(path), budget(bytes) {
      if (expected.empty() || (expected_kind != "hf" && expected_kind != "correlation"))
        invalid("explicit input/set identity is required");
      const h5pp::archive file(path + "/meta.h5", "r");
      if (attribute(file, "integral_format") != format_name) invalid("unknown format");
      const auto version = scalar_attribute(file, "format_version");
      const handle version_type(H5Aget_type(version), H5Tclose);
      integer number = 0;
      if (H5Tget_class(version_type) != H5T_INTEGER || H5Tget_size(version_type) > sizeof(number) ||
          H5Aread(version, H5T_NATIVE_INT64, &number) < 0 || number != 1)
        invalid("unsupported format version");
      fingerprint            = attribute(file, "input_fingerprint");
      kind                   = attribute(file, "set_kind");
      gauge_id               = attribute(file, "auxiliary_gauge_id");
      const auto kernel_id   = attribute(file, "kernel_id");
      basis                  = attribute(file, "orbital_basis");
      const auto finite_size = attribute(file, "finite_size_kind");
      if (finite_size != "none" && finite_size != "ewald") invalid("unsupported special finite-size profile");
      if (std::filesystem::exists(directory + "/df_ewald.h5") || std::filesystem::exists(directory + "/AqQ.h5"))
        invalid("special finite-size sidecars require a separately validated SG profile");
      attribute(file, "producer_revision");
      if (fingerprint != expected || kind != expected_kind) invalid("input fingerprint or HF/correlation set mismatch");
      if (attribute(file, "complex_storage") != "complex128_interleaved_f64" ||
          attribute(file, "transform_direction") != "representative_to_requested" ||
          attribute(file, "operation_order") != "spatial,time_reversal,exchange")
        invalid("unsupported precision/operation contract");
      if ((basis != "ao" && basis != "square_X") || (kernel_id != "ordinary-Coulomb" && kernel_id != "ewald-Coulomb"))
        invalid("unsupported basis/kernel");
      if (kernel_id != (finite_size == "ewald" ? "ewald-Coulomb" : "ordinary-Coulomb"))
        invalid("finite-size profile differs from captured Coulomb kernel");
      const auto dimensions = read_array<integer, 1>(file, "sg/dimensions", {6});
      for (std::size_t axis = 0; axis < dimensions.size(); ++axis)
        if (dimensions(axis) <= 0 || dimensions(axis) > lattice_bound) invalid("invalid dimensions");
      nk   = dimensions(0);
      nao  = dimensions(1);
      naux = dimensions(2);
      nrep = dimensions(3);
      nq   = dimensions(4);
      nops = dimensions(5);
      if (nk > 4096 || nops > 4096 || naux > 65536 || nao > 65536 || naux * nao * nao > metadata_bound / 16)
        invalid("dimensions exceed initial bounded-buffer domain");
      denominator  = read_integer(file, "sg/mesh_denominator");
      qdenominator = read_integer(file, "sg/q_denominator");
      if (denominator <= 0 || qdenominator <= 0 || denominator > lattice_bound || qdenominator > lattice_bound)
        invalid("invalid mesh denominator");
      mesh                     = read_indices<2>(file, "mesh", {nk, 3});
      qmesh                    = read_indices<2>(file, "q_mesh", {nq, 3});
      reps                     = read_indices<2>(file, "representative_pairs", {nrep, 2});
      pair_rep                 = read_indices<2>(file, "pair_to_representative", {nk, nk});
      pair_op                  = read_indices<2>(file, "pair_operation", {nk, nk});
      tr                       = read_indices<2>(file, "time_reversal", {nk, nk});
      ex                       = read_indices<2>(file, "exchange", {nk, nk});
      pair_q                   = read_indices<2>(file, "pair_q", {nk, nk});
      wraps                    = read_indices<4>(file, "reciprocal_wraps", {nk, nk, 2, 3});
      rotations                = read_indices<3>(file, "rotations", {nops, 3, 3});
      translations             = read_indices<2>(file, "translation_numerator", {nops, 3});
      translation_denominators = read_indices<2>(file, "translation_denominator", {nops, 3});
      mult                     = read_indices<2>(file, "multiplication", {nops, nops});
      carries                  = read_indices<3>(file, "translation_carries", {nops, nops, 3});
      inverses                 = read_indices<1>(file, "inverses", {nops});
      const auto chunk         = read_integer(file, "sg/chunk_size");
      if (chunk <= 0) invalid("invalid chunk capacity");
      capacity = chunk;
      if (capacity > metadata_bound / (16 * naux * nao * nao)) invalid("source chunk exceeds 128 MiB bound");
      const std::size_t nchunks = (nrep + capacity - 1) / capacity;
      const auto starts        = read_indices<1>(file, "chunk_start", {nchunks});
      counts                   = read_indices<1>(file, "chunk_valid_count", {nchunks});
      for (std::size_t i = 0; i < nchunks; ++i)
        if (starts(i) != integer(i * capacity) || counts(i) != integer(std::min(capacity, nrep - i * capacity)))
          invalid("chunk coverage/final valid count");
      checked_dataset<double>(file, "sg/captured_C", {nq, naux, 2 * naux});
      auto sparse_load = [&](const std::string& name, std::size_t n) {
        sparse result;
        result.offsets = read_indices<1>(file, name + "/offsets", {nops + 1});
        const auto nnz = result.offsets(nops);
        if (nnz < 0 || nnz > integer(metadata_bound / sizeof(complex)) || result.offsets(0) != 0)
          invalid("invalid sparse offsets");
        const auto entries = static_cast<std::size_t>(nnz);
        result.rows    = read_indices<1>(file, name + "/rows", {entries});
        result.columns = read_indices<1>(file, name + "/columns", {entries});
        result.values  = read_array<double, 1>(file, "sg/" + name + "/values", {2 * entries});
        result.phases = read_array<double, 3>(file, "sg/" + name + "/phase_vectors", {nops, n, 3});
        descriptor += (result.values.size() + result.phases.size()) * sizeof(double);
        for (std::size_t i = 1; i <= nops; ++i)
          if (result.offsets(i) < result.offsets(i - 1)) invalid("nonmonotone sparse offsets");
        for (std::size_t i = 0; i < entries; ++i)
          if (result.rows(i) < 0 || result.rows(i) >= integer(n) || result.columns(i) < 0 || result.columns(i) >= integer(n))
            invalid("invalid sparse row/column");
        for (std::size_t i = 0; i < result.values.size(); ++i)
          if (!std::isfinite(result.values(i))) invalid("nonfinite angular block");
        for (std::size_t i = 0; i < result.phases.size(); ++i) {
          const double phase = result.phases.data()[i];
          if (!std::isfinite(phase) || std::abs(phase - std::round(phase)) > 1e-6) invalid("invalid row Bloch lattice phase");
          if (i < n * 3 && phase != 0.) invalid("identity operation has a nonzero orbital or auxiliary phase");
        }
        return result;
      };
      orbital   = sparse_load("orbital", nao);
      auxiliary = sparse_load("auxiliary", naux);
      orbital_validated.resize(nops);
      if (basis == "square_X") {
        for (auto name : {"stored_x", "stored_x_inverse"}) {
          const auto data = read_array<double, 3>(file, std::string("sg/") + name, {nk, nao, 2 * nao});
          descriptor += data.size() * sizeof(double);
          auto& target = std::string(name) == "stored_x" ? stored_x : stored_inverse;
          for (std::size_t k = 0; k < nk; ++k) {
            matrix x(nao, nao);
            std::copy_n(data.data() + k * nao * 2 * nao, 2 * nao * nao, reinterpret_cast<double*>(x.data()));
            target.push_back(std::move(x));
          }
        }
        for (std::size_t k = 0; k < nk; ++k)
          close_matrix(stored_x[k] * stored_inverse[k], matrix::Identity(nao, nao), "stored basis inverse");
      }
      validate_geometry();
    }

    static point coordinate(const index_tensor<2>& data, std::size_t k) {
      return {data(k, 0), data(k, 1), data(k, 2)};
    }
    std::array<integer, 9> reciprocal(std::size_t op) const {
      const auto* r = rotations.data() + 9 * op;
      for (int i = 0; i < 9; ++i)
        if (r[i] < -10000 || r[i] > 10000) invalid("unbounded lattice rotation");
      const auto det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) +
                       r[2] * (r[3] * r[7] - r[4] * r[6]);
      if (std::abs(det) != 1) invalid("non-unimodular rotation");
      return {(r[4] * r[8] - r[5] * r[7]) / det, (r[5] * r[6] - r[3] * r[8]) / det, (r[3] * r[7] - r[4] * r[6]) / det,
              (r[2] * r[7] - r[1] * r[8]) / det, (r[0] * r[8] - r[2] * r[6]) / det, (r[1] * r[6] - r[0] * r[7]) / det,
              (r[1] * r[5] - r[2] * r[4]) / det, (r[2] * r[3] - r[0] * r[5]) / det, (r[0] * r[4] - r[1] * r[3]) / det};
    }
    static point apply(const std::array<integer, 9>& r, const point& source) {
      point result{};
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) result[i] += r[3 * i + j] * source[j];
      return result;
    }
    void validate_geometry() {
      using details::wrap;
      auto check_coordinates = [](const index_tensor<2>& coordinates) {
        for (std::size_t i = 0; i < coordinates.size(); ++i) {
          const auto coordinate = coordinates.data()[i];
          if (coordinate < -lattice_bound || coordinate > lattice_bound) invalid("unbounded momentum coordinate");
        }
      };
      check_coordinates(mesh);
      check_coordinates(qmesh);
      std::map<point, std::size_t> k_ids;
      for (std::size_t k = 0; k < nk; ++k)
        if (!k_ids.emplace(wrap(coordinate(mesh, k), denominator), k).second) invalid("duplicate k points");
      std::set<point> transfers;
      std::vector<point> wrapped_q(nq);
      for (std::size_t q = 0; q < nq; ++q) {
        wrapped_q[q] = wrap(coordinate(qmesh, q), qdenominator);
        if (!transfers.insert(wrapped_q[q]).second) invalid("duplicate q points");
      }

      std::vector<std::array<integer, 9>> reciprocal_rotations;
      reciprocal_rotations.reserve(nops);
      integer largest_translation_sum = 1;
      for (std::size_t op = 0; op < nops; ++op) {
        reciprocal_rotations.push_back(reciprocal(op));
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const integer terms = 1 + std::abs(rotations(op, axis, 0)) + std::abs(rotations(op, axis, 1)) +
                                std::abs(rotations(op, axis, 2));
          largest_translation_sum = std::max(largest_translation_sum, terms);
        }
      }
      // The fractional origin can lead to large reduced denominators. Bound
      // the common denominator by the range needed for the integer affine sum.
      const integer max_denominator = std::numeric_limits<integer>::max() / largest_translation_sum;
      integer td = 1;
      for (std::size_t op = 0; op < nops; ++op) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const auto d = translation_denominators(op, axis);
          const auto v = translations(op, axis);
          if (d <= 0 || v < 0 || v >= d || std::gcd(v, d) != 1) invalid("noncanonical affine translation");
          const auto reduced = td / std::gcd(td, d);
          if (reduced > max_denominator / d) invalid("translation common denominator overflow");
          td = reduced * d;
        }
      }
      for (std::size_t axis = 0; axis < 3; ++axis) {
        if (translations(0, axis) != 0) invalid("operation zero is not affine identity");
        for (std::size_t column = 0; column < 3; ++column)
          if (rotations(0, axis, column) != (axis == column ? 1 : 0)) invalid("operation zero is not identity");
      }

      point_maps.resize(nops, nk);
      std::set<std::array<integer, 15>> unique_operations;
      for (std::size_t a = 0; a < nops; ++a) {
        std::array<integer, 15> operation_key{};
        std::copy_n(rotations.data() + 9 * a, 9, operation_key.begin());
        for (std::size_t i = 0; i < 3; ++i) {
          operation_key[9 + 2 * i] = translations(a, i);
          operation_key[10 + 2 * i] = translation_denominators(a, i);
        }
        if (!unique_operations.insert(operation_key).second) invalid("duplicate affine operation");
        for (std::size_t k = 0; k < nk; ++k) {
          const auto found = k_ids.find(wrap(apply(reciprocal_rotations[a], coordinate(mesh, k)), denominator));
          if (found == k_ids.end()) invalid("operation does not preserve actual mesh");
          point_maps(a, k) = found->second;
        }
        for (std::size_t b = 0; b < nops; ++b) {
          const auto c = mult(a, b);
          if (c < 0 || c >= integer(nops)) invalid("invalid multiplication ID");
          for (std::size_t i = 0; i < 3; ++i) {
            integer v = translations(a, i) * (td / translation_denominators(a, i));
            for (std::size_t j = 0; j < 3; ++j)
              v += rotations(a, i, j) * translations(b, j) * (td / translation_denominators(b, j));
            if (wrap(v, td) != translations(c, i) * (td / translation_denominators(c, i)) ||
                details::floor_divide(v, td) != carries(a, b, i))
              invalid("affine translation composition/carry");
            for (std::size_t j = 0; j < 3; ++j) {
              integer r = 0;
              for (std::size_t l = 0; l < 3; ++l) r += rotations(a, i, l) * rotations(b, l, j);
              if (r != rotations(c, i, j)) invalid("rotation group is not closed");
            }
          }
        }
        const auto inv = inverses(a);
        if (inv < 0 || inv >= integer(nops) || mult(a, inv) != 0 || mult(inv, a) != 0)
          invalid("invalid two-sided group inverse");
      }

      std::vector<bool> coverage(nrep, false);
      std::set<std::array<integer, 2>> distinct;
      for (std::size_t p = 0; p < nrep; ++p) {
        const std::array<integer, 2> rep{reps(p, 0), reps(p, 1)};
        if (rep[0] < 0 || rep[1] < 0 || rep[0] >= integer(nk) || rep[1] >= integer(nk) || !distinct.insert(rep).second)
          invalid("invalid/duplicate representative pair");
      }
      for (std::size_t i = 0; i < nk; ++i)
        for (std::size_t j = 0; j < nk; ++j) {
          const auto rep = pair_rep(i, j), op = pair_op(i, j), q = pair_q(i, j);
          if (rep < 0 || rep >= integer(nrep) || op < 0 || op >= integer(nops) || q < 0 || q >= integer(nq) ||
              tr(i, j) < 0 || tr(i, j) > 1 || ex(i, j) < 0 || ex(i, j) > 1)
            invalid("invalid pair/operation/gauge ID");
          coverage[rep] = true;
          for (std::size_t leg = 0; leg < 2; ++leg) {
            const auto source = reps(rep, ex(i, j) ? 1 - leg : leg);
            auto transformed = apply(reciprocal_rotations[op], coordinate(mesh, source));
            if (tr(i, j))
              for (auto& axis : transformed) axis = -axis;
            const auto target = coordinate(mesh, leg ? j : i);
            if (wrap(transformed, denominator) != wrap(target, denominator))
              invalid("pair operation does not land on requested pair");
            for (std::size_t d = 0; d < 3; ++d)
              if ((transformed[d] - target[d]) / denominator != wraps(i, j, leg, d))
                invalid("invalid reciprocal wrapping");
          }
          // The archive orders the legs so q = kj - ki. Compare the two
          // wrapped fractions exactly before trusting this transfer index.
          const auto transfer = details::momentum_transfer(coordinate(mesh, j), coordinate(mesh, i), denominator);
          for (std::size_t d = 0; d < 3; ++d)
            if (transfer[d] * qdenominator != wrapped_q[q][d] * denominator) invalid("pair gauge q sign/frame mismatch");
        }
      if (std::find(coverage.begin(), coverage.end(), false) != coverage.end()) invalid("incomplete representative coverage");
    }

    std::shared_ptr<const matrix> cached(const std::string& key, const std::function<matrix()>& factory) {
      auto found = cache.find(key);
      if (found != cache.end()) {
        ++stats.cache_hits;
        recent.splice(recent.end(), recent, found->second.position);
        return found->second.value;
      }
      ++stats.cache_misses;
      auto        value = std::make_shared<const matrix>(factory());
      std::size_t bytes = value->size() * sizeof(complex);
      if (bytes <= budget) {
        while (resident + bytes > budget && !recent.empty()) {
          auto old = cache.find(recent.front());
          resident -= old->second.value->size() * sizeof(complex);
          cache.erase(old);
          recent.pop_front();
          ++stats.cache_evictions;
        }
        recent.push_back(key);
        cache.emplace(key, entry{value, std::prev(recent.end())});
        resident += bytes;
        peak = std::max(peak, resident);
      }
      return value;
    }
    matrix operation(const sparse& data, std::size_t n, std::size_t op, point target, long den) const {
      matrix out = matrix::Zero(n, n);
      for (integer index = data.offsets(op); index < data.offsets(op + 1); ++index) {
        const auto row = data.rows(index);
        double phase = 0;
        for (std::size_t d = 0; d < 3; ++d) phase += double(target[d]) / den * data.phases(op, row, d);
        out(row, data.columns(index)) =
            complex(data.values(2 * index), data.values(2 * index + 1)) * std::exp(complex(0, 2 * std::acos(-1.) * phase));
      }
      return out;
    }

    std::shared_ptr<const matrix> orbital_map(std::size_t op, std::size_t k) {
      return cached("AO:" + std::to_string(op) + ":" + std::to_string(k), [&]() {
        matrix action = operation(orbital, nao, op, coordinate(mesh, k), denominator);
        // Momentum changes only the unit-modulus row phases. A successful
        // isometry check therefore covers every k for this spatial operation.
        if (!orbital_validated[op]) {
          const auto identity = matrix::Identity(nao, nao);
          if (op == 0) close_matrix(action, identity, "orbital identity action");
          close_matrix(action.adjoint() * action, identity, "orbital isometry");
          orbital_validated[op] = true;
        }
        return action;
      });
    }

    std::shared_ptr<const matrix> metric_factor(std::size_t q) {
      return cached("C:" + std::to_string(q), [&]() {
        const h5pp::archive file(directory + "/meta.h5", "r");
        const auto data = checked_dataset<double>(file, "sg/captured_C", {nq, naux, 2 * naux});
        handle  space(H5Dget_space(data.current_id()), H5Sclose);
        hsize_t start[3] = {q, 0, 0}, count[3] = {1, naux, 2 * naux};
        if (H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, count, nullptr) < 0) invalid("metric hyperslab");
        hsize_t dims[2] = {naux, 2 * naux};
        handle  memory(H5Screate_simple(2, dims, nullptr), H5Sclose);
        matrix  c(naux, naux);
        if (H5Dread(data.current_id(), H5T_NATIVE_DOUBLE, memory, space, H5P_DEFAULT, reinterpret_cast<double*>(c.data())) < 0 ||
            !c.allFinite())
          invalid("captured factor read/nonfinite");
        stats.metric_read_bytes += naux * naux * sizeof(complex);
        double tolerance = 1e-12 * std::max(1., c.norm());
        for (std::size_t i = 0; i < naux; ++i) {
          if (c(i, i).real() <= 0 || std::abs(c(i, i).imag()) > 1e-12) invalid("nonpositive captured Cholesky factor");
          for (std::size_t j = i + 1; j < naux; ++j)
            if (std::abs(c(i, j)) > tolerance) invalid("captured factor is not lower triangular");
        }
        Eigen::FullPivLU<matrix> lu(c);
        if (lu.rcond() < 1e-12) invalid("ill-conditioned retained metric space");
        return c;
      });
    }
  };

  integral_reader_options integral_reader_options::from_parameters(const green::params::params& p, const std::string& kind) {
    return {p["integral_symmetry"].as<std::string>(), p["input_file"].as<std::string>(), kind,
            p["integral_symmetry_cache_bytes"].as<std::size_t>()};
  }

  void define_integral_parameters(green::params::params& p) {
    p.define<std::string>("integral_symmetry", "Integral storage: auto, legacy or space_group", "auto");
    p.define<std::size_t>("integral_symmetry_cache_bytes", "Dense map cache budget per integral reader (bytes)", 64ul * 1024 * 1024);
    p.define<std::size_t>("integral_symmetry_preload_bytes", "Space-group representative preload budget per node (bytes)",
                          1024ul * 1024 * 1024);
  }

  std::size_t integral_storage_bytes(std::size_t pairs, std::size_t naux, std::size_t nao, std::size_t element_bytes,
                                     std::size_t budget) {
    std::size_t bytes = element_bytes;
    for (auto factor : {pairs, naux, nao, nao}) {
      if (factor && bytes > std::numeric_limits<std::size_t>::max() / factor)
        throw std::overflow_error("integral storage byte count overflow");
      bytes *= factor;
    }
    if (bytes > budget) invalid("representative preload exceeds integral_symmetry_preload_bytes");
    return bytes;
  }

  void validate_auxiliary_isometry(const std::complex<double>* map, std::size_t naux) {
    if (!map || !naux) invalid("invalid whitened auxiliary map");
    Eigen::Map<const matrix> transform(map, naux, naux);
    if (!transform.allFinite()) invalid("nonfinite whitened auxiliary map");
    close_matrix(transform.adjoint() * transform, matrix::Identity(naux, naux), "whitened auxiliary isometry");
  }

  bool integral_pair_map::is_space_group(const std::string& directory) {
    const h5pp::archive file(directory + "/meta.h5", "r");
    if (!file.has_attribute("integral_format")) return false;
    if (attribute(file, "integral_format") != format_name) invalid("unknown integral format");
    return true;
  }
  integral_pair_map::integral_pair_map(const std::string& path, const std::string& fingerprint, const std::string& kind,
                                       std::size_t cache) :
      _impl(std::make_unique<implementation>(path, fingerprint, kind, cache)) {}
  integral_pair_map::~integral_pair_map() = default;
  std::unique_ptr<integral_pair_map> integral_pair_map::open(const std::string&             directory,
                                                             const integral_reader_options& options) {
    if (options.mode != "auto" && options.mode != "legacy" && options.mode != "space_group")
      invalid("integral_symmetry must be auto, legacy or space_group");
    if (options.cache_bytes > 2ul * 1024 * 1024 * 1024) invalid("dense map cache budget exceeds 2 GiB per reader");
    if (!is_space_group(directory)) return nullptr;
    if (options.mode == "legacy") invalid("legacy storage was selected for a space-group archive");
    if (options.input_file.empty()) invalid("space-group archive requires an identified input file");
    const h5pp::archive file(options.input_file, "r");
    auto   result = std::make_unique<integral_pair_map>(directory, string_dataset(file, "integral_symmetry/input_fingerprint"),
                                                        options.set_kind, options.cache_bytes);
    result->validate_input(options.input_file);
    return result;
  }
  std::size_t                integral_pair_map::nk() const { return _impl->nk; }
  std::size_t                integral_pair_map::nao() const { return _impl->nao; }
  std::size_t                integral_pair_map::naux() const { return _impl->naux; }
  std::size_t                integral_pair_map::nrepresentatives() const { return _impl->nrep; }
  std::size_t                integral_pair_map::chunk_size() const { return _impl->capacity; }
  std::size_t                integral_pair_map::descriptor_bytes() const { return _impl->descriptor; }
  std::size_t                integral_pair_map::cache_bytes() const { return _impl->resident; }
  std::size_t                integral_pair_map::cache_peak_bytes() const { return _impl->peak; }
  integral_reader_statistics integral_pair_map::statistics() const { return _impl->stats; }
  std::size_t                integral_pair_map::representative(std::size_t i, std::size_t j) const {
    if (i >= nk() || j >= nk()) invalid("requested k point out of range");
    return _impl->pair_rep(i, j);
  }
  std::size_t integral_pair_map::chunk_valid_count(std::size_t start) const {
    if (start >= nrepresentatives() || start % chunk_size()) invalid("requested chunk out of range");
    return _impl->counts(start / chunk_size());
  }
  void integral_pair_map::validate_input(const std::string& path) const {
    const h5pp::archive file(path, "r");
    if (string_dataset(file, "integral_symmetry/input_fingerprint") != _impl->fingerprint)
      invalid("identified input fingerprint differs from archive");
    const auto mesh = read_array<double, 2>(file, "symmetry/k/mesh_scaled", {nk(), 3});
    dtensor<1> scaled(3);
    for (std::size_t k = 0; k < nk(); ++k) {
      for (std::size_t axis = 0; axis < 3; ++axis) scaled(axis) = double(_impl->mesh(k, axis)) / _impl->denominator;
      if (!details::same_kpoint(scaled, mesh(k), 1e-10))
        invalid("actual input k mesh differs from descriptor");
    }
    if (read_integer(file, "params/nao") != integer(nao()) || read_integer(file, "params/nso") != integer(nao()) ||
        read_integer(file, "params/NQ") != integer(naux()))
      invalid("input dimension/spinor/retained-space mismatch");
    if (_impl->kind == "correlation" && file.is_data("symmetry/q/inq") && read_integer(file, "symmetry/q/inq") < integer(_impl->nq)) {
      if (string_dataset(file, "integral_symmetry/correlation_gauge_id") != _impl->gauge_id)
        invalid("reduced q symmetry requires the actual correlation auxiliary frame");
    }
  }
  void integral_pair_map::read_chunk(std::size_t start, complex* output, std::size_t capacity) const {
    const auto  started = std::chrono::steady_clock::now();
    std::size_t count   = chunk_valid_count(start);
    if (!output || capacity < count || capacity > chunk_size()) invalid("invalid chunk buffer capacity");
    const h5pp::archive file(_impl->directory + "/SGVQ_" + std::to_string(start) + ".h5", "r");
    const auto data = read_array<double, 4>(file, "factors", {count, naux(), nao(), 2 * nao()});
    if (!std::all_of(data.data(), data.data() + data.size(), [](double value) { return std::isfinite(value); }))
      invalid("nonfinite representative factor");
    std::fill(output, output + capacity * naux() * nao() * nao(), complex{});
    std::copy_n(data.data(), data.size(), reinterpret_cast<double*>(output));
    _impl->stats.factor_read_bytes += count * naux() * nao() * nao() * sizeof(complex);
    ++_impl->stats.chunk_reads;
    _impl->stats.read_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  }
  void integral_pair_map::reconstruct(std::size_t i, std::size_t j, const complex* source, complex* output, std::size_t offset,
                                      std::size_t count) const {
    const auto started = std::chrono::steady_clock::now();
    auto&      d       = *_impl;
    representative(i, j);
    if (count == 0) count = naux();
    if (!source || !output || offset >= naux() || count > naux() - offset)
      invalid("invalid owned output/auxiliary slice");
    const auto orbitals = nao() * nao();
    const std::less<const complex*> precedes;
    if (precedes(source, output + count * orbitals) && precedes(output, source + naux() * orbitals))
      invalid("source and requested output buffers overlap");
    const std::size_t position = d.pair_rep(i, j), op = d.pair_op(i, j);
    const std::size_t r0 = d.reps(position, 0), r1 = d.reps(position, 1);
    const std::size_t si = d.point_maps(op, r0), sj = d.point_maps(op, r1);
    const bool tr = d.tr(i, j), ex = d.ex(i, j), conjugate = tr != ex;
    const std::size_t iq = d.pair_q(si, sj), qs = d.pair_q(r0, r1), qt = d.pair_q(i, j);
    const std::string key = "D:" + std::to_string(op) + ":" + std::to_string(iq) + ":" + std::to_string(qs) + ":" +
                            std::to_string(qt) + ":" + std::to_string(conjugate);
    auto auxiliary = d.cached(key, [&]() {
      const auto a = d.operation(d.auxiliary, naux(), op, d.coordinate(d.qmesh, iq), d.qdenominator);
      const auto cs = d.metric_factor(qs);
      const auto ct = qs == qt ? cs : d.metric_factor(qt);
      matrix mapped = a * *cs;
      if (conjugate) mapped = mapped.conjugate().eval();
      close_matrix(mapped * mapped.adjoint(), *ct * ct->adjoint(), "captured auxiliary metric");
      matrix transform = ct->triangularView<Eigen::Lower>().solve(mapped);
      validate_auxiliary_isometry(transform.data(), naux());
      return transform;
    });
    matrix left = *d.orbital_map(op, ex ? sj : si), right = *d.orbital_map(op, ex ? si : sj);
    if (tr) {
      left  = left.conjugate().eval();
      right = right.conjugate().eval();
    }
    if (d.basis == "square_X") {
      matrix li = d.stored_inverse[ex ? r1 : r0], ri = d.stored_inverse[ex ? r0 : r1];
      if (tr) {
        li = li.conjugate().eval();
        ri = ri.conjugate().eval();
      }
      left  = (d.stored_x[i] * left * li).eval();
      right = (d.stored_x[j] * right * ri).eval();
    }
    matrix rotated(naux(), orbitals);
    for (std::size_t b = 0; b < naux(); ++b) {
      matrix v = CMMatrixXcd(source + b * orbitals, nao(), nao());
      if (conjugate) v = v.conjugate().eval();
      if (ex) v = v.transpose().eval();
      MMatrixXcd block(rotated.data() + b * orbitals, nao(), nao());
      block.noalias() = left * v * right.adjoint();
    }
    MMatrixXcd target(output, count, orbitals);
    target.noalias() = auxiliary->middleRows(offset, count) * rotated;
    ++d.stats.reconstructions;
    d.stats.reconstruction_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  }
}  // namespace green::symmetry
