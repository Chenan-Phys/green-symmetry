/*
 * Copyright (c) 2026 University of Michigan.
 *
 */

#include <green/symmetry/common_defs.h>
#include <green/symmetry/except.h>
#include <green/symmetry/integral_pair_map.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <vector>

namespace {
  using namespace green::symmetry;
  using green::h5pp::archive;
  using complex = std::complex<double>;

  struct fixture {
    std::filesystem::path root = std::filesystem::temp_directory_path() /
                                 ("green-integral-archive-" +
                                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    fixture() { REQUIRE(std::filesystem::create_directory(root)); }
    ~fixture() {
      std::error_code error;
      std::filesystem::remove_all(root, error);
    }

    std::string path() const { return root.string(); }
    std::string input() const { return (root / "input.h5").string(); }

    void write_input() const {
      archive file(input(), "w");
      file["integral_symmetry/input_fingerprint"] << std::string("fixture");
      file["params/nao"] << 1l;
      file["params/nso"] << 1l;
      file["params/NQ"] << 2l;
      dtensor<2> mesh(3, 3);
      std::fill_n(mesh.data(), mesh.size(), 0.);
      mesh(1, 0) = 1. / 3.;
      mesh(2, 0) = -1. / 3.;
      file["symmetry/k/mesh_scaled"] << mesh;
    }

    void write_archive(bool bad_metric = false, double orbital_identity = 1., double orbital_inversion = 1.) const {
      archive meta((root / "meta.h5").string(), "w");
      meta.set_attribute("integral_format", std::string(integral_pair_map::format_name));
      meta.set_attribute("format_version", 1l);
      meta.set_attribute("input_fingerprint", std::string("fixture"));
      meta.set_attribute("set_kind", std::string("hf"));
      meta.set_attribute("auxiliary_gauge_id", std::string("fixture-gauge"));
      meta.set_attribute("kernel_id", std::string("ordinary-Coulomb"));
      meta.set_attribute("finite_size_kind", std::string("none"));
      meta.set_attribute("orbital_basis", std::string("ao"));
      meta.set_attribute("producer_revision", std::string("fixture"));
      meta.set_attribute("complex_storage", std::string("complex128_interleaved_f64"));
      meta.set_attribute("transform_direction", std::string("representative_to_requested"));
      meta.set_attribute("operation_order", std::string("spatial,time_reversal,exchange"));
      meta["sg/dimensions"] << std::vector<long>{3, 1, 2, 5, 3, 2};
      meta["sg/mesh_denominator"] << 3l;
      meta["sg/q_denominator"] << 3l;

      itensor<2> mesh(3, 3);
      std::fill_n(mesh.data(), mesh.size(), 0);
      mesh(1, 0) = 1;
      mesh(2, 0) = -1;
      meta["sg/mesh"] << mesh;
      meta["sg/q_mesh"] << mesh;

      itensor<3> rotations(2, 3, 3);
      itensor<2> translations(2, 3), multiplication(2, 2);
      green::ndarray::ndarray<std::int64_t, 2> translation_denominators(2, 3);
      itensor<3> carries(2, 2, 3);
      std::fill_n(rotations.data(), rotations.size(), 0);
      std::fill_n(translations.data(), translations.size(), 0);
      std::fill_n(translation_denominators.data(), translation_denominators.size(), 1);
      std::fill_n(carries.data(), carries.size(), 0);
      for (std::size_t axis = 0; axis < 3; ++axis) {
        rotations(0, axis, axis) = 1;
        rotations(1, axis, axis) = -1;
      }
      // An inversion about a shifted origin squares exactly to the identity.
      translations(1, 0) = 1;
      translation_denominators(1, 0) = 500;
      translations(1, 1) = 1;
      translation_denominators(1, 1) = 1000000000000LL;
      for (std::size_t a = 0; a < 2; ++a)
        for (std::size_t b = 0; b < 2; ++b) multiplication(a, b) = a ^ b;
      meta["sg/rotations"] << rotations;
      meta["sg/translation_numerator"] << translations;
      meta["sg/translation_denominator"] << translation_denominators;
      meta["sg/multiplication"] << multiplication;
      meta["sg/translation_carries"] << carries;
      meta["sg/inverses"] << std::vector<long>{0, 1};

      itensor<2> reps(5, 2), pair_rep(3, 3), op(3, 3), pair_q(3, 3), unused_flags(3, 3);
      itensor<4> wraps(3, 3, 2, 3);
      std::fill_n(unused_flags.data(), unused_flags.size(), 0);
      std::fill_n(wraps.data(), wraps.size(), 0);
      std::size_t next = 0;
      // Identity and spatial inversion on k = 0, +1/3 and -1/3.
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          const auto other_i = (3 - i) % 3, other_j = (3 - j) % 3;
          const bool inverted = std::pair{i, j} > std::pair{other_i, other_j};
          op(i, j) = inverted;
          pair_q(i, j) = (j + 3 - i) % 3;
          if (inverted) {
            pair_rep(i, j) = pair_rep(other_i, other_j);
          } else {
            pair_rep(i, j) = next;
            reps(next, 0) = i;
            reps(next, 1) = j;
            ++next;
          }
        }
      }
      REQUIRE(next == 5);
      meta["sg/representative_pairs"] << reps;
      meta["sg/pair_to_representative"] << pair_rep;
      meta["sg/pair_operation"] << op;
      meta["sg/time_reversal"] << unused_flags;
      meta["sg/exchange"] << unused_flags;
      meta["sg/pair_q"] << pair_q;
      meta["sg/reciprocal_wraps"] << wraps;

      dtensor<3> orbital_phases(2, 1, 3), auxiliary_phases(2, 2, 3);
      std::fill_n(orbital_phases.data(), orbital_phases.size(), 0.);
      std::fill_n(auxiliary_phases.data(), auxiliary_phases.size(), 0.);
      orbital_phases(1, 0, 0) = 1.;
      meta["sg/orbital/offsets"] << std::vector<long>{0, 1, 2};
      meta["sg/orbital/rows"] << std::vector<long>{0, 0};
      meta["sg/orbital/columns"] << std::vector<long>{0, 0};
      meta["sg/orbital/values"] << std::vector<double>{orbital_identity, 0., orbital_inversion, 0.};
      meta["sg/orbital/phase_vectors"] << orbital_phases;
      meta["sg/auxiliary/offsets"] << std::vector<long>{0, 2, 4};
      meta["sg/auxiliary/rows"] << std::vector<long>{0, 1, 0, 1};
      meta["sg/auxiliary/columns"] << std::vector<long>{0, 1, 1, 0};
      meta["sg/auxiliary/values"] << std::vector<double>{1., 0., 1., 0., 1., 0., 1., 0.};
      meta["sg/auxiliary/phase_vectors"] << auxiliary_phases;

      dtensor<3> cholesky(3, 2, 4);
      std::fill_n(cholesky.data(), cholesky.size(), 0.);
      for (std::size_t q = 0; q < 3; ++q) {
        cholesky(q, 0, 0) = 1.;
        cholesky(q, 1, 2) = 1.;
      }
      if (bad_metric) {
        // The raw metrics agree to 3e-16, but whitening maps one row by 1/2.
        cholesky(1, 0, 0) = 1e-8;
        cholesky(2, 1, 2) = 2e-8;
      }
      meta["sg/captured_C"] << cholesky;
      meta["sg/chunk_size"] << 2l;
      meta["sg/chunk_start"] << std::vector<long>{0, 2, 4};
      meta["sg/chunk_valid_count"] << std::vector<long>{2, 2, 1};

      for (std::size_t start : {0, 2, 4}) {
        archive chunk((root / ("SGVQ_" + std::to_string(start) + ".h5")).string(), "w");
        dtensor<4> data(std::min(std::size_t{2}, 5 - start), 2, 1, 2);
        for (std::size_t i = 0; i < data.shape()[0]; ++i) {
          data(i, 0, 0, 0) = 1.;
          data(i, 0, 0, 1) = 2.;
          data(i, 1, 0, 0) = 3.;
          data(i, 1, 0, 1) = 4.;
        }
        chunk["factors"] << data;
      }
    }
  };
}  // namespace

TEST_CASE("Space-group archive reconstructs dense auxiliary slices in default CI", "[integral-archive]") {
  fixture files;
  files.write_archive();
  files.write_input();

  // A two-by-two complex map fills the cache. Other entries exercise eviction.
  integral_reader_options options;
  options.cache_bytes = 64;
  options.input_file = files.input();
  const auto map = integral_pair_map::open(files.path(), options);
  REQUIRE(map);
  REQUIRE(map->representative(0, 2) == map->representative(0, 1));
  REQUIRE(map->chunk_valid_count(4) == 1);

  std::array<complex, 4> chunk;
  map->read_chunk(4, chunk.data(), 2);
  REQUIRE(chunk[2] == complex{});
  REQUIRE(chunk[3] == complex{});
  map->read_chunk(0, chunk.data(), 2);
  const auto source = chunk;
  const auto phase = std::polar(1., 2. * std::acos(-1.) / 3.);

  std::array<complex, 2> full;
  complex slice;
  map->reconstruct(0, 2, chunk.data() + 2, full.data());
  map->reconstruct(0, 2, chunk.data() + 2, &slice, 1, 1);
  CHECK(std::abs(full[0] - phase * complex(3., 4.)) < 1e-14);
  CHECK(std::abs(full[1] - phase * complex(1., 2.)) < 1e-14);
  CHECK(std::abs(slice - full[1]) < 1e-14);
  CHECK(chunk == source);
  CHECK(map->statistics().cache_evictions > 0);
  CHECK(map->cache_peak_bytes() <= options.cache_bytes);
  CHECK_THROWS_AS(map->reconstruct(0, 2, chunk.data() + 2, chunk.data() + 3, 0, 1), symmetry_incorrect_input_error);
  CHECK(chunk == source);

  const integral_pair_map no_cache(files.path(), "fixture", "hf", 0);
  no_cache.reconstruct(0, 0, chunk.data(), full.data());
  CHECK(no_cache.statistics().metric_read_bytes == 4 * sizeof(complex));
}

TEST_CASE("Space-group archive rejects invalid actions and versions", "[integral-archive]") {
  fixture files;
  const std::array<complex, 2> source{complex(1.), complex(2.)};
  std::array<complex, 2> output;

  SECTION("raw metric covariance can pass while the whitened map changes the interaction") {
    files.write_archive(true);
    const integral_pair_map map(files.path(), "fixture", "hf", 0);
    CHECK_THROWS_WITH(map.reconstruct(0, 2, source.data(), output.data()),
                      "Space-group integral archive: whitened auxiliary isometry covariance failed");
  }
  SECTION("an identity spatial operation must preserve the orbital basis") {
    files.write_archive(false, -1.);
    const integral_pair_map map(files.path(), "fixture", "hf", 0);
    CHECK_THROWS_WITH(map.reconstruct(0, 0, source.data(), output.data()),
                      "Space-group integral archive: orbital identity action covariance failed");
  }
  SECTION("a nonidentity orbital action must preserve the orbital norm") {
    files.write_archive(false, 1., 0.);
    const integral_pair_map map(files.path(), "fixture", "hf", 0);
    CHECK_THROWS_WITH(map.reconstruct(0, 2, source.data(), output.data()),
                      "Space-group integral archive: orbital isometry covariance failed");
  }
  SECTION("a floating-point version must never be converted into a supported integer version") {
    files.write_archive();
    {
      archive meta((files.root / "meta.h5").string(), "a");
      REQUIRE(H5Adelete(meta.current_id(), "format_version") >= 0);
      meta.set_attribute("format_version", 1.5);
    }
    CHECK_THROWS_AS(integral_pair_map(files.path(), "fixture", "hf", 0), symmetry_incorrect_input_error);
  }
}

TEST_CASE("Integral reader detects legacy storage from its metadata", "[integral-archive]") {
  fixture files;
  {
    archive meta((files.root / "meta.h5").string(), "w");
    meta.set_attribute("__green_version__", std::string("1.1.0"));
  }
  CHECK_FALSE(integral_pair_map::open(files.path(), integral_reader_options{}));
}
