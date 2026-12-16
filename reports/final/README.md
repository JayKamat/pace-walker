# Final talk and final report

| File | What |
|---|---|
| `final_report.pdf` | the 4-page project report (summary, data, architecture and method, evaluation, ethics, contributions, references) |
| `final_report.html` | its source; every number is copied from [docs/project/STATUS.md](../../docs/project/STATUS.md) |
| `PACE_Final_Talk.pdf` | the final talk, 7 slides (PDF export of the Keynote deck) |
| `make_figures.py` | draws `img/results.png` (Figure 2) from the STATUS.md numbers |
| `img/stages.jpg` | Figure 1, the six stages (from the talk) |
| `img/scenes.jpg` | Figure 3, frames from the simulator films (from the talk) |

All results are **simulation only**.

## Rebuild

```bash
uv run python reports/final/make_figures.py        # img/results.png
cd reports/final
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --print-to-pdf="$PWD/final_report.pdf" "file://$PWD/final_report.html"
```

Any Chromium-based browser works (on Linux: `chromium --headless ...`), or open
`final_report.html` and print to PDF with headers and footers off.

Each number in the report has a reproducing command in the main
[README](../../README.md#reproduce-the-results) and in STATUS.md.
