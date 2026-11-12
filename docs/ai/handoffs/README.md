# Handoffs

Dated notes from one of us (and our assistant) to the other. The newest file is the current
sync point: read it after [STATUS.md](../project/STATUS.md) at the start of a session.

Name: `YYYY-MM-DD_<from>_to_<to>.md`, e.g. `2026-11-12_jay_to_henry.md`. Add one in the same PR
as the work it describes, whenever the other person's work depends on it. Never edit an old
handoff; write a new one.

## Format

1. **Summary**: two or three sentences.
2. **What landed**: PR numbers and branches, merged or open.
3. **Numbers**: with their status label (VERIFIED, PRELIMINARY, ...) and "simulation only".
4. **How to run it**: copy-paste commands.
5. **Seams and stand-ins**: interfaces the other person's code meets, and every `hack:`
   stand-in waiting for their module, with the exact function to replace.
6. **Next steps**: for each person.
7. **Open questions**: decisions needed from both of us.
8. **Gotchas**: things that cost time.
