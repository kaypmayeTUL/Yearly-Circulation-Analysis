# Collection Trend Analysis

Collection-usage trends, subject analysis, weeding candidates, and e-book
targets from an Alma physical-circulation export. Works with whatever fiscal
years are in the file: select several years to see trends, or one year for a
detailed snapshot.

## Files

- `analysis_dashboard.py` — everything: the dashboard, the command-line
  batch run, the built-in list of retired LC headings, and the decision guide
- `requirements.txt` — Python dependencies
- `README.md` — this file

## Run it

```bash
pip install -r requirements.txt

# Interactive dashboard (opens on http://localhost:8501)
streamlit run analysis_dashboard.py

# Batch run: writes CSVs and PNG charts to ./outputs
python analysis_dashboard.py --input physical_usage.csv
python analysis_dashboard.py -i physical_usage.csv -H holdings.csv -o outputs

# Add subject retention criteria (CSVs + subject_retention_criteria.xlsx)
python analysis_dashboard.py -i physical_usage.csv --retention
```

In the dashboard, upload a physical-usage CSV in the sidebar to begin. Add a
holdings CSV to unlock the uncirculated-holdings weeding view.

## Input format

**Circulation CSV (required)** — one row per Title × Loan Fiscal Year:

- `Title`, `Author`, `Publication Year`
- `Call Number`, `Subjects`
- `Loan Fiscal Year` (values like `FY-2023`, `FY-2024`, …)
- `Loans (In House + Not In House)`

**Holdings CSV (optional)** — `Call Number` plus either `Title` or
`Title (Normalized)`.

## Tabs

- **Overview**
  - *Trend mode:* the overall circulation trend, the biggest risers and
    decliners, the age of borrowed items, and a region roll-up.
  - *Snapshot mode:* loans compared with the prior year, how concentrated
    use is, how loans spread across titles, the biggest LC subclass moves
    since the prior year, and the age of borrowed items.
- **LC Class / LC Subclass** — shifts by classification, filterable by
  discipline.
- **Subject Headings** — full LC heading strings, searchable.
- **Subject Components** — each heading split into head term, topical,
  geographic, chronological, and form subdivisions, with each kind counted
  on its own. Chronological subdivisions also roll up to centuries, and you
  can drill into one head term to see its subdivisions.
- **Subjects × LC** — where subject terms sit across classes and
  subclasses.
- **Geographic** — trends by place and by region.
- **Weeding** — tiered decay candidates (Strong / Medium / Weak), with
  recent publications protected.
- **Retention Criteria** — subject terms that circulate steadily enough to
  protect in a weeding project. Topical head terms are scored over complete
  fiscal years (a partial year is detected and left out) on four tests:
  used every year, a floor on the weakest year, low year-to-year swing (CV),
  and no steady loss of share. Terms are tiered Core / Supporting / Review,
  with Strict / Recommended / Generous presets, one ranked list of every
  subdivided heading with steady use (marked as an umbrella criterion,
  already covered by a Core main heading, or adding protection), a
  discipline balance check, genre/form terms scored separately, and an
  .xlsx export whose tiers are live formulas tied to a Settings sheet.
- **E-Book Candidates** — high-demand titles with a rationale for each.
- **Holdings Weeding** — only when a holdings CSV is uploaded.
- **Guide** — how to read each tab and turn it into decisions.

## Metrics

**Cumulative % change (trend)** — a linear trend fitted through every
selected fiscal year, expressed as a percentage of the first year. Interior
spikes and dips count toward it.

**% change vs. overall circulation** — the same trend fitted to each row's
share of total loans. It removes the collection-wide rise or fall, so a
subject that fell exactly as much as everything else reads as ~0%. Under
**Trend options** in the sidebar, you can rank charts by this instead of
raw loans.

**Trend confidence** — "Consistent" when R² ≥ 0.5, "Noisy" below that,
"Flat" when there is no change, and "2 FYs only" when the window has two
years (two points always fit a line). The sidebar can hide Noisy trends from
the ranked charts.

**Snapshot context** — in single-year mode, every table includes share of
the year's loans, loans per title, prior-year loans and % change, and a
comparison with the average of every other year in the upload.

## Heading lists

Retired LC headings (for example *Aliens → Noncitizens*) are built in. To
extend the list without editing code, put an `lcsh_heading_changes.csv` next
to `analysis_dashboard.py` with the columns `old_heading, new_heading,
change_type, year, source, note`. That file then replaces the built-in list.
