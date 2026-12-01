# Changelog

## [1.0.0] - 2026-12-01

### Added

- Added a GitHub Actions workflow that runs the Python unit tests on pushes
  and pull requests targeting `main`.
- Added a CI status badge to the README.

### Changed

- Moved NLP processing into `main()` so tests can import the helper functions
  without running the pipeline.
- Evaluated the sentiment classifier on a stratified holdout set and documented
  per-class results and dataset limitations in the README.
- Regenerated the processed reviews CSV used by the dashboard.

### Removed

- Removed an empty `Set-ExecutionPolicy` file accidentally tracked by Git.
