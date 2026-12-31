# Geng Academic Integrity Screening Toolkit

[中文版](README.md)

This repository is an upgraded fork of [wooly99/geng-academic-fraud-detector](https://github.com/wooly99/geng-academic-fraud-detector). The upstream project shipped a prompt-only Agent Skill organized around the “six techniques” popularized by 耿同学讲故事. This fork turns that skill into an **executable, evidence-backed** Python screening toolkit and keeps an upgraded Agent Skill.

The work is inspired by 耿同学讲故事, who emphasized side-by-side figure comparison, numerical checks, and an evidence trail. Every automated output here is a **screening flag**, not a finding of misconduct.

## What this fork upgrades

- Replaces text-only PDF prompting with runnable modules for image forensics, statistical checks, literature metadata, and a unified CLI.
- Extracts embedded PDF images, splits light- and dark-background microscopy grids, screens for reuse after rotation, flip, crop, scale, or partial field-of-view overlap, and records ELA plus seam signals on continuous-tone regions. v1.1.0 adds same-page extraction deduplication, statistical-plot routing, and a cross-figure RootSIFT descriptor index for partial-crop overlap.
- Implements GRIM, GRIMMER, statcheck-style p-value recomputation, trailing-digit tests, identical SDs, constant column relationships, source-data reuse scans, Table 1 count/percentage checks, and p-value clustering. Source-data scans also align slightly unequal series, flag templated fractional parts, and run per-workbook trailing-digit checks. Sparse `.xlsx` files are read with a streaming XML parser; sheets longer than 2,000 rows use an O(N) tiered screen and are listed in `large_sheets_tiered_screened`. v1.2.0 adds an informational uniform white-noise fingerprint (`synthetic_uniform_noise`) and high-severity PRNG seed inversion (`prng_seed_match`). v1.2.1 tightens own-DOI cleanup, `.xlsx` numeric-token parsing, and GRIM / GRIMMER eligibility for continuous measurements.
- Flagged image-reuse pairs also get an aligned pixel-difference overlay. An optional MinerU directory or local MinerU API can be supplied; MinerU is off by default and the toolkit falls back to the PDF parser if it is unavailable.
- Queries Crossref and PubMed, builds PubPeer lookup URLs, and degrades cleanly on timeout, offline use, or rate limits.
- Adds bilingual documentation and a pytest suite.
- Instructs agents to run the scripts, visually inspect flagged pairs, and follow “flag ≠ proof” guardrails.

## Six screening dimensions

| # | Dimension | What the toolkit does |
|---|-----------|------------------------|
| 1 | Image reuse | Perceptual hashes, SSIM, cross-correlation, optional local-feature matching including flips, side-by-side sheets, aligned difference overlays |
| 2 | Data anomalies | GRIM, GRIMMER, trailing digits, identical SDs, column relationships, source-data reuse and templated decimals, uniform-noise fingerprints, PRNG seed inversion, Table 1 count checks |
| 3 | Image splicing | ELA anomaly scores on continuous-tone regions plus vertical/horizontal seam and background-noise checks |
| 4 | Statistical anomalies | Recompute p-values from t / F / χ² / r; flag decision-changing gaps and p-value clustering |
| 5 | Publication pattern / timeline | Coarse PubMed timeline and recent author-volume checks |
| 6 | Citations and methods | DOI/PMID parsing, Crossref retractions/corrections, reference DOI resolution, PubPeer URLs |

## Installation

### Agent Skill

```bash
npx skills add https://github.com/erongcao/geng-academic-fraud-detector
```

### Python toolkit

Python 3.10+ is required.

```bash
git clone https://github.com/erongcao/geng-academic-fraud-detector.git
cd geng-academic-fraud-detector
python3 -m pip install -r requirements.txt
# optional
python3 -m pip install -r requirements-optional.txt
python3 -m pip install -r requirements-dev.txt
```

Core dependencies are `pymupdf`, `pypdf`, `Pillow`, `numpy`, `scipy`, `requests`, and `openpyxl`. `opencv-python-headless` is optional (`requirements-optional.txt` or the `cv` extra) and enables SIFT/AKAZE/ORB local-feature matching; the toolkit falls back to hashes and SSIM/NCC when it is absent. MinerU is not a dependency and must be installed by the user.

## Quickstart

```bash
python3 scripts/analyze_paper.py paper.pdf --out-dir out/paper --skip-network
python3 scripts/analyze_paper.py paper.pdf --out-dir out/paper --skip-network --source-data source.xlsx
```

Omit `--skip-network` when you want Crossref, PubMed, and PubPeer reachability checks.

Typical outputs:

- `out/paper/report.json`
- `out/paper/report.md`
- `out/paper/images_module/` extracted images, comparison sheets, aligned difference overlays, ELA heatmaps
- `out/paper/stats_module/stats_checker.json`
- `out/paper/lit_module/lit_checker.json`

See also:

- [docs/USAGE_EN.md](docs/USAGE_EN.md)
- [docs/USAGE_ZH.md](docs/USAGE_ZH.md)

## Module usage

```bash
python3 scripts/image_forensics.py paper.pdf --out-dir out/images
python3 scripts/stats_checker.py --pdf paper.pdf --csv table.csv --out-dir out/stats
python3 scripts/lit_checker.py --doi 10.xxxx/xxxxx --out-dir out/lit
python3 scripts/analyze_paper.py paper.pdf --out-dir out/full --render-pages
```

## Output format

`report.json` includes `screening_only: true`, a six-dimension map, and findings with location, severity, evidence, and artifact paths. Severity is a **human-review priority**, not a misconduct grade.

`report.md` lists flags by dimension and includes a review checklist plus the disclaimer.

## Tests

```bash
python3 -m pytest
```

Tests use synthetic images and a synthetic PDF. They cover exact, rotated, flipped, and cropped reuse; difference overlays; seam and ELA flags; blank-strip filtering; GRIM; GRIMMER; source-data reuse; unequal-length constant differences; templated decimals; source-data trailing digits; tiered large-sheet screening and indexed comparison; integer-step noise filtering; count/percentage checks; MinerU directory ingestion and fallback; p-value recomputation; constant column differences; trailing digits; literature parsing with mocked APIs; and an end-to-end `--skip-network` smoke run. v1.0.1 also covers glued-DOI cleanup, reference page-range false positives, GRIM skips for continuous clinical units, trailing-digit effect-size thresholds, statistical-column / self-split noise filters, and UMAP plus multi-channel immunofluorescence exclusions. v1.1.0 covers cross-figure partial-crop RootSIFT retrieval, parent-versus-child panel deduplication, Kaplan–Meier exclusion, Table 1 bare-integer denominators and staging-percent exclusion, source-data self-comparison filtering, balanced-parenthesis DOI cleanup, and screening-level calibration. v1.2.0 covers uniform white-noise fingerprints, seed inversion for NumPy MT19937 / PCG64 and Python `random`, multi-column sequential draws across blank-row gaps, and zero false positives on normal and autocorrelated series. v1.2.1 covers publisher DOI suffixes, glued `.The` / URL tokens, `.xlsx` namespace and numeric-token edge cases, and GRIM / GRIMMER skips for continuous percentages and assay measurements.

The upstream example report remains at [test/example-report.md](test/example-report.md) as a record of the earlier prompt-only skill. That example discusses a publicly retracted paper. Automated tests in this fork do not depend on real papers.

## Limitations

- Automated matching can flag similar compositions, legitimate reused controls, or compression artifacts.
- GRIM / GRIMMER assume integer-scale observations and skip continuous percentages, physical units, and assay/morphometric means.
- A Carlisle-style baseline balance test is not implemented.
- MinerU must be installed and started by the user; it is off by default.
- Statistical recomputation defaults to two-sided tests and depends on text parsing.
- Scanned pages, low-resolution figures, and heavy cropping reduce recall.
- Network failures are warnings, not paper-level findings.
- The toolkit cannot inspect unpublished raw data.

## Academic-integrity disclaimer

- For discussion, teaching, and human-review support only.
- Screening flags are not accusations and not a final determination.
- Do not publicly accuse researchers on the basis of a single flag.
- Final determinations belong to journals, institutions, and formal investigations.
- Users should respect reputation rights and verify the underlying evidence.

## Attribution and license

- Upstream: [wooly99/geng-academic-fraud-detector](https://github.com/wooly99/geng-academic-fraud-detector)
- Inspiration: 耿同学讲故事
- This fork: [erongcao/geng-academic-fraud-detector](https://github.com/erongcao/geng-academic-fraud-detector)
- License: [MIT](LICENSE)
