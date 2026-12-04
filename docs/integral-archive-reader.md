# Space-group integral archive reader

GREEN's existing fermionic and bosonic mesh classes load maps from an
irreducible momentum point to its symmetry-related points. The density-fitting
archive stores representatives of **ordered pairs** of momenta. One spatial
operation must move both legs of the pair together. The reader applies the
recorded orbital phases and exchanges or conjugates the legs according to the
pair descriptor. It maps the auxiliary index between the Cholesky frames used
to generate the source and target integral factors.

The reader and `kq_map` share reciprocal wrapping and transfer conventions
from `common_defs.h`. The archive orders its legs so the transfer for
`(ki, kj)` is `kj - ki`. Archive coordinates and denominators are integers
because the reader verifies the recorded lattice translations and reciprocal
wraps exactly. The solver's scaled floating-point mesh is checked against the
archive using the existing momentum comparison. Once the archive transfer
indices have been validated, reconstruction looks them up directly. Affine
translation denominators can reflect an arbitrary shifted origin. The reader
checks that the integer composition fits in its arithmetic.

Metadata and factor buffers use GREEN tensors and its row-major matrix types.
`green::h5pp::archive` owns the HDF5 files and datasets. Low-level HDF5 calls
check the stored rank and element type before allocating or reading and load
only the requested Cholesky matrix from its dataset. The implementation keeps
these details and the transform cache private behind the CPU and GPU reader
interface.

The Python producer validates the operations it writes. The C++ reader checks
the data it receives because it can open existing archives independently of
the producer. It verifies group composition, lattice translations, pair
coverage and archive-to-input identity before using the recorded pair map.
It checks the orbital action and the Cholesky-frame transform before caching
them. Each returned auxiliary slice contains contributions from all auxiliary
rows of the stored factor.

For a solver using the default `auto` mode, the integral directory's
`meta.h5` identifies its format. The solver can use the integral format
selected during input generation. A space-group archive must match the solver
input's fingerprint and, for reduced correlation transfers, its auxiliary
frame. Legacy input version checks are handled by the legacy solver path.

Default CTest runs a small generated archive through the reader and verifies
reconstruction, slices, cache limits and rejection of invalid data. For
physical regression tests, pass `GREEN_SG_VALIDATION_ROOT` with `hf` and
`correlation` subdirectories, or specify those directories separately using
`GREEN_SG_HF_FIXTURE_DIR` and `GREEN_SG_CORRELATION_FIXTURE_DIR`. Each directory
contains the archive in `sg/`, its `native-input.h5` and an independently
computed `native-reference.h5`. The probe compares the factors and auxiliary
slices with the reference at three cache budgets.
