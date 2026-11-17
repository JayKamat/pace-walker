# Progress report (≤ 4 pages)

Draft: [progress_report.md](progress_report.md) → `progress_report.pdf` (4 pages). Summary,
Architecture, the simulator and walker parts of Method, results and risks are drafted. To add
before submitting: the fall-model paragraph and its figure (deck slot 38), and the agreed
research question wording. Check the references against their sources.

Build: `pandoc progress_report.md -s --css report.css --metadata pagetitle="PACE progress report" -o progress_report.html`,
then print the HTML to PDF from a browser (Letter, margins from the page). Rebuild the figures
first with the commands in [../figures/README.md](../figures/README.md).

The course asks for: implementation status, data pipeline and baseline results,
preliminary evaluation, lessons learned and remaining risks.

Master deck slides it uses: **69, 10, 23, 21, 22, 30, 38, 68, 71**.

| Slide | Content | Source in this repo |
|---|---|---|
| 69 | Progress log: done, with evidence | [docs/project/ROADMAP.md](../../docs/project/ROADMAP.md) |
| 10 | From terrain to decisions | `figures/pipeline.png`, [docs/project/DECK_MAP.md](../../docs/project/DECK_MAP.md) |
| 23 | Dataset summary (data slot) | `figures/slot23_dataset.png` |
| — | Baseline results on real terrain (job A routes × trots) | `figures/jobA_routes.png`, [STATUS.md](../../docs/project/STATUS.md) |
| 21 | Pilot: where the default gait fails | `prototypes/arc_stress_lab/` |
| 22 | Load sweep | `pace gait-check` |
| 30 | Learning curves (data slot) | `figures/slot30_*.png` |
| 38 | Model comparison (data slot) | `figures/slot38_*.png` |
| 68 | Risk register | deck slide 68 |
| 71 | Feedback and what we changed (data slot) | `feedback.md` (add when feedback arrives) |
