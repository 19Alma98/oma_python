# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-28

### Changed

- CovSSI cluster dimensions are now smaller, because each identified pole counts only once per
  model order (see below). `minimum_cluster_dimension` is therefore stricter than before for the same value:
  lower it if modes that were previously reported are now missing.
- SciPy is now limited to `>=1.15.3,<1.16`: `CovSSI.apply` fails with its default settings on newer
  versions.

### Fixed

- CovSSI damping ratios no longer include the artificial damping of the exponential window applied to
  the impulse response. They were overestimated by about `100 * 0.75 / (2 * pi * f)` percentage points
  (e.g. +4.8 at 2.5 Hz), which also discarded low-frequency modes through `damping_max_value`.
  Natural frequencies change slightly as well. **Damping ratios from previous versions should be
  recomputed.**
- CovSSI no longer counts the same pole several times: the stability check returns each pole once, with
  its best status, and only one pole per conjugate pair is kept. Clusters and stability plot data
  previously contained duplicates, and stable poles were also plotted as new ones.
- CovSSI now rejects `order_min >= order_max` with `ModalIdentificationError`, and supports an
  `order_max` not aligned to `order_steps`, instead of failing during `apply`.
- FDD accepts peak ranges reaching `frequency_max` when no frequency bin falls exactly on it.
- The optimized cross spectral density no longer halves the last bin when the window length is odd.
- `complex_mode_to_real_mode` no longer raises on collinear modes whose angle is exactly -π.

## [0.1.1] - 2026-09-30

### Changed

- CovSSI cluster filtering now keeps clusters with size **greater than or equal to**
  `minimum_cluster_dimension` (inclusive minimum). Callers who previously relied on
  `minimum_cluster_dimension=1` to require at least two modes now get size-1 clusters as well.
- Documented that exact zero singular values become **0 dB** in `compute_signal_svd`
  (replaced with `1` before `10*log10`).

### Fixed

- `get_svd_plot_data` now raises `ModalIdentificationError` when `dashboard_data` is
  `None` (typical when `continuous_mode=True`), instead of failing with a TypeError.
- CovSSI `number_of_steps` now follows `len(np.arange(order_min, order_max + order_steps,
  order_steps))` instead of `round((order_max - order_min) / order_steps + 1)`, which
  under-counted for some order grids and caused `IndexError` in modal identification.

## [0.1.0] - 2026-09-30

### Added

- Initial public release of `oma-python` (`dynoma`): FDD and Covariance SSI algorithms.
- CI on Python 3.10–3.13 and PyPI publish via Trusted Publishing on `v*` tags.

### Release process

1. Bump `version` in `pyproject.toml`.
2. Add a new section under this changelog.
3. Push a matching git tag `vX.Y.Z` to trigger the publish workflow.

[Unreleased]: https://github.com/19Alma98/oma_python/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/19Alma98/oma_python/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/19Alma98/oma_python/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/19Alma98/oma_python/releases/tag/v0.1.0
