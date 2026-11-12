# Token rules

How assistants (Claude Code, Codex, Copilot, Cursor, ...) keep sessions short and in sync.
Both of us follow the same rules, so either assistant can pick up the other's work.

## Starting a session

- Start from an issue. Give the assistant the task ID (e.g. `1.5`) and the issue link; the
  issue holds the goal, steps, dependencies and dates.
- Read in this order, and stop once you have enough: the issue →
  [STATUS.md](../project/STATUS.md) → the newest file in [handoffs/](handoffs/) → the files
  in that task's vertical
  ([TRACKING.md](TRACKING.md#verticals)) → [ARCHITECTURE.md](../engineering/ARCHITECTURE.md)
  only if you're crossing a package boundary.
- Don't read `third_party/`, `prototypes/`, `data/`, `runs/` or notebooks unless the task
  says so.

## During a session

- Read a file once, and only the part you need. Search before opening big files.
- Run the fast checks (`uv run pytest -m "not sim"`, `uv run ruff check .`) before the slow
  ones. Run sim tests only for sim changes.
- One task per session. If the work drifts to another task, note it in that issue instead.

## Ending a session

- Replies are minimal: what was done and its effect, in a few lines. Detail goes in the
  issue, PR or docs.
- Tick the finished steps in the issue and move the card on the board.
- Update an existing doc rather than adding a new one; a new doc gets a row in
  [docs/README.md](../README.md).
- Add one row to the AI usage log ([TRACKING.md](TRACKING.md#ai-usage-log)).
- If the other person's work depends on what you did, add a dated handoff in
  [handoffs/](handoffs/) in the same PR.
