# CLAUDE.md

@AGENTS.md

## Claude Code notes

- Prefix Python commands with `uv run` (the repo's `.venv`, Python 3.12).
- MuJoCo video on macOS needs `MUJOCO_GL=glfw` (the gait-check harness sets it); headless
  runs use `MUJOCO_GL=disable`.
- `pace play` re-launches itself under `mjpython` on macOS; it opens a window, so don't run
  it in CI or tests (use `PlaySession` there).
- `.claude/settings.json` (shared) blocks pushes to main/dev, force-push, merge, rebase, hard
  reset, amend and edits to `third_party/` and `prototypes/`. Personal settings go in
  `.claude/settings.local.json` and notes in `CLAUDE.local.md` (both gitignored).
