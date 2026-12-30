# Usage (English)

[中文](USAGE_ZH.md) · [README](../README_EN.md)

## Unified command

```bash
python3 scripts/analyze_paper.py PAPER.pdf --out-dir OUTDIR [--skip-network] [--render-pages] [--csv TABLE.csv] [--json DATA.json]
```

| Flag | Meaning |
|------|---------|
| `PAPER.pdf` | Paper to screen |
| `--out-dir` | Directory for reports and evidence artifacts |
| `--skip-network` | Skip Crossref / PubMed / PubPeer requests |
| `--render-pages` | Also render full pages, useful for scans without embedded images |
| `--csv` / `--json` | Extra numeric tables or structured statistical input |

## Module commands

```bash
python3 scripts/image_forensics.py PAPER.pdf --out-dir OUTDIR [--render-pages] [--min-side 48]
python3 scripts/stats_checker.py --pdf PAPER.pdf [--text-file T.txt] [--csv T.csv] [--json T.json] --out-dir OUTDIR
python3 scripts/lit_checker.py --pdf PAPER.pdf [--doi DOI] [--pmid PMID] [--authors "A, B"] [--skip-network] --out-dir OUTDIR
```

## How to read flags

Every finding carries `screening_flag: true`. A flag means “worth a human look”, not a conclusion.

### Image reuse

- `exact_or_near_duplicate`: pixels or hashes nearly match.
- `transformed_reuse`: still highly similar after rotation or flip.
- `cropped_or_scaled_overlap`: cross-correlation suggests a cropped or scaled overlap.
- `local_feature_overlap`: local keypoints plus RANSAC geometry support a partial field-of-view overlap. The overlapping field is warped into alignment and must still look similar. Comparison sheets box the inlier region.
- `flipped_partial_overlap`: the same local-feature check matches after a horizontal or vertical flip.
- Same-structure panels from different fluorescence channels are not treated as reuse.
- Open the side-by-side sheets in `comparisons/` and rule out similar composition or a legitimately shared control. Red boxes and blue points mark the matched inlier region.

### Image splicing

- Elevated ELA score: local compression history may differ on continuous-tone photos, bright-field microscopy, or blots.
- Vertical / horizontal seam: background mean or noise jumps at a column or row.
- Charts, labels, panel borders, and sparse fluorescence fields are excluded from ELA splice flags.
- Panels whose overall recompression error is too low for ELA to separate ordinary tissue edges are also left unflagged.
- Arrows, crop edges, and contrast edits can still create false positives.

### Statistics and data

- `grim_inconsistency`: under an integer-scale assumption, the reported mean is incompatible with n.
- `p_value_mismatch`: the p-value recomputed from t/F/χ²/r disagrees with the paper, or the significance decision flips.
- `constant_difference`: two columns differ by a nearly constant value.
- `trailing_digit_anomaly`: trailing digits depart from a uniform distribution.
- `identical_sds`: many SDs are exactly the same.
- `p_value_clustering`: many p-values fall in 0.04–0.05.

### Literature

- `retraction_notice` / `correction_notice`: Crossref update records.
- `unresolved_reference_doi`: a sampled reference DOI did not resolve.
- `publication_timeline` / `author_publication_volume`: coarse timeline or volume signals.
- Timeouts, offline use, and HTTP 429 appear only as `warnings`.

## Suggested review order

1. Read the six-dimension summary in `report.md`.
2. Open every image comparison sheet.
3. Check whether GRIM and p-value recomputation match the paper’s rounding and one- vs two-sided tests.
4. If network checks ran, open the PubPeer / Crossref links and read them yourself.
5. Record items that cannot be judged as undetermined.
