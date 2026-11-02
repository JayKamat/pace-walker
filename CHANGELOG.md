# Changelog

Version lives in `pyproject.toml` only; tag releases as `v<version>` (see
`.github/workflows/release.yml`). All results are simulation only.

## 0.1.0 (initial setup)

- Setup on macOS with uv and Python 3.12; ARC-RL Leaper as a pinned submodule; `pace doctor`.
- Stock gait check (`pace gait-check`): presets × payloads × seeds, videos, per-step log.
- Live viewer (`pace play`): steer, change speed and payload, shove, leg loss.
- Walk table (`pace walk-log`): `WalkRecord` rows, site-partitioned Parquet.
- Layout follows the master deck: section packages, slide-11 contract stubs with xfail tests,
  `configs/metrics.yaml` semantic layer, deck map, roadmap, reports folders.
- Structure for growth: `pace.core` shared types and protocols, name registries for robots /
  walkers / terrains / planners, validated experiment configs (`pace run`), run folders with
  provenance, `--workers` parallel runs, CLI package with `--verbose`, wheel with configs,
  release workflow, Dockerfile for headless runs.
- Shared AI context (`AGENTS.md`, `CLAUDE.md`), setup guide for a new teammate.
