/*
 * Copyright (c) 2026 University of Michigan.
 *
 */

#ifndef GREEN_SYMMETRY_INTEGRAL_PAIR_MAP_H
#define GREEN_SYMMETRY_INTEGRAL_PAIR_MAP_H

#include <complex>
#include <cstddef>
#include <memory>
#include <string>

namespace green::params {
  class params;
}

namespace green::symmetry {
  /** Check that a row-major auxiliary map preserves the fitted Coulomb interaction. */
  void validate_auxiliary_isometry(const std::complex<double>* map, std::size_t naux);

  /** I/O, reconstruction and cache counters for one reader. */
  struct integral_reader_statistics {
    std::size_t factor_read_bytes = 0, metric_read_bytes = 0, chunk_reads = 0, reconstructions = 0, cache_hits = 0,
                cache_misses = 0, cache_evictions = 0;
    double read_seconds = 0, reconstruction_seconds = 0;
  };

  /** Solver input and memory settings for opening an integral directory. */
  struct integral_reader_options {
    std::string mode = "auto";  ///< Detect the format in meta.h5.
    std::string input_file;
    std::string set_kind    = "hf";
    std::size_t cache_bytes = 64ul * 1024 * 1024;

    /** Read the registered solver parameters for one integral set. */
    static integral_reader_options from_parameters(const green::params::params& p, const std::string& kind);
  };
  /** Register solver options shared by CPU and GPU integral readers. */
  void define_integral_parameters(green::params::params& p);

  /** Compute the storage needed for a representative preload within a byte budget. */
  std::size_t integral_storage_bytes(std::size_t pairs, std::size_t naux, std::size_t nao, std::size_t element_bytes,
                                     std::size_t budget);

  /** Read and reconstruct space-group density-fitting factors for CPU and GPU solvers.
   *
   * Each archive stores one factor per representative ordered momentum pair along
   * with the operations and Cholesky factors needed to reconstruct other pairs.
   * Dense transforms and metric factors share a cache whose size is set per reader.
   */
  class integral_pair_map {
  public:
    static constexpr const char*              format_name = "green.df.space_group.v1";

    /** Determine the integral layout from meta.h5 and reject unrecognized tags. */
    static bool is_space_group(const std::string& directory);

    /** Open a space-group archive and check its solver input. Return null for legacy directories. */
    static std::unique_ptr<integral_pair_map> open(const std::string& directory, const integral_reader_options& options);

    /** Open a space-group archive with a known input fingerprint and integral set kind. */
    integral_pair_map(const std::string& directory, const std::string& input_fingerprint, const std::string& set_kind,
                      std::size_t cache_bytes = 256ul * 1024 * 1024);
    ~integral_pair_map();
    integral_pair_map(const integral_pair_map&)                    = delete;
    integral_pair_map&         operator=(const integral_pair_map&) = delete;
    std::size_t                nk() const;
    std::size_t                nao() const;
    std::size_t                naux() const;
    std::size_t                nrepresentatives() const;
    std::size_t                chunk_size() const;

    /** Index of the stored factor from which the ordered pair (ki, kj) is reconstructed. */
    std::size_t                representative(std::size_t ki, std::size_t kj) const;
    /** Number of representatives in the chunk whose first index is start. */
    std::size_t                chunk_valid_count(std::size_t start) const;
    std::size_t                descriptor_bytes() const;
    std::size_t                cache_bytes() const;
    std::size_t                cache_peak_bytes() const;
    integral_reader_statistics statistics() const;

    /** Check the input fingerprint, mesh, dimensions and correlation auxiliary frame. */
    void validate_input(const std::string& input_file) const;

    /** Read a chunk into space for capacity factors and zero any unused positions. */
    void read_chunk(std::size_t start, std::complex<double>* buffer, std::size_t capacity) const;

    /** Reconstruct an ordered pair into a separate caller-owned buffer.
     *
     * The source is a complete representative with naux() rows of nao() * nao()
     * elements. The requested auxiliary rows begin at offset. A zero count
     * requests the full factor. Each output row uses all source auxiliary rows.
     */
    void reconstruct(std::size_t ki, std::size_t kj, const std::complex<double>* representative_buffer,
                     std::complex<double>* requested_buffer, std::size_t offset = 0, std::size_t count = 0) const;

  private:
    struct implementation;
    std::unique_ptr<implementation> _impl;
  };
}  // namespace green::symmetry
#endif
