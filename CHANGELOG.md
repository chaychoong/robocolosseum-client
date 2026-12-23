# Changelog

All notable changes are listed here. See `VERSIONING.md` for the versioning rules.

## Unreleased

- `uv.lock` includes the `gui` and `earth-rover` extras, and the GUI review test is skipped when `gui` is not installed.
- SO101: `scripts/so101_sim.py` runs offline evals on a simulated arm.

## v1.0.1 — 2026-12-17

First versioned baseline. No functional change from the previous `main`; this release adds the versioning policy and aligns the package version with the tag.

### Impact on stations
- Stations can now pin `v1.0.1`. Run a tagged release instead of an untracked copy.

### Impact on model owners
- Pin `v1.0.1` of the SDK. Any `1.0.x` SDK is compatible with stations running client `1.0.x`.
