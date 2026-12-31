# Usage (English)

[中文](USAGE_ZH.md) · [README](../README_EN.md)

## Unified command

```bash
python3 scripts/analyze_paper.py PAPER.pdf --out-dir OUTDIR [--skip-network] [--render-pages] [--csv TABLE.csv] [--json DATA.json] [--source-data FILE ...] [--mineru-dir DIR] [--mineru-url URL] [--prng-year YEAR] [--no-prng-check]
```

| Flag | Meaning |
|------|---------|
| `PAPER.pdf` | Paper to screen |
| `--out-dir` | Directory for reports and evidence artifacts |
| `--skip-network` | Skip Crossref / PubMed / PubPeer requests |
| `--render-pages` | Also render full pages, useful for scans without embedded images |
| `--csv` / `--json` | Extra numeric tables or structured statistical input |
| `--source-data` | One or more supplementary `.xlsx` / `.csv` files |
| `--mineru-dir` | Already-parsed MinerU output directory with Markdown/HTML tables and images |
| `--mineru-url` | Optional local MinerU HTTP API, for example `http://127.0.0.1:8000`. Default off. You must install and start MinerU yourself. If it is unset or unreachable, the toolkit falls back to the PDF parser. `MINERU_API_URL` is also accepted. |
| `--prng-year` | Publication/submission year. Date seeds then cover `[year-2, year+1]`; otherwise the default window is 2022-01-01 through 2026-12-31. |
| `--no-prng-check` | Disable PRNG seed inversion. Fast seed screening is on by default. |

## Module commands

```bash
python3 scripts/image_forensics.py PAPER.pdf --out-dir OUTDIR [--render-pages] [--min-side 48]
python3 scripts/stats_checker.py --pdf PAPER.pdf [--text-file T.txt] [--csv T.csv] [--json T.json] [--source-data FILE ...] [--prng-year YEAR] [--no-prng-check] --out-dir OUTDIR
python3 scripts/lit_checker.py --pdf PAPER.pdf [--doi DOI] [--pmid PMID] [--authors "A, B"] [--skip-network] --out-dir OUTDIR
```

## How to read flags

Every finding carries `screening_flag: true`. A flag means “worth a human look”, not a conclusion.

### Image reuse

- `exact_or_near_duplicate`: pixels or hashes nearly match.
- `transformed_reuse`: still highly similar after rotation or flip.
- `cropped_or_scaled_overlap`: cross-correlation suggests a cropped or scaled overlap.
- `local_feature_overlap`: local keypoints plus RANSAC geometry support a partial field-of-view overlap. The overlapping field is warped into alignment and must still look similar. Comparison sheets box the inlier region. v1.1.0 retrieves these pairs from a paper-wide RootSIFT index, including cross-figure 20–50% crops that whole-panel pHash would miss.
- `flipped_partial_overlap`: the same local-feature check matches after a horizontal or vertical flip.
- Same-page duplicate PDF extractions of one image are collapsed before pairwise comparison, and a composite figure is never compared with its own extracted subpanel.
- Kaplan–Meier curves and other statistical plots are excluded from microscopy reuse and ELA alerts.
- Same-structure panels from different fluorescence channels are not treated as reuse.
- Multi-channel immunofluorescence splits of one field, such as DAPI-only versus Merge or Red-only versus Green-only, are treated as expected channel views rather than undisclosed reuse.
- Vector/synthetic plots (UMAP, t-SNE, scatter, bar, violin) with a light canvas are excluded from microscopy reuse and ELA splice alerts.
- Near-blank blot strips with very low contrast or a mostly uniform white/gray background are excluded from reuse comparisons.
- Open the side-by-side sheets in `comparisons/` and the aligned difference images in `overlays/`. Identical overlap pixels are black; pixels outside the aligned overlap are gray. Red boxes and blue points mark the matched inlier region.
- A same-figure pair is down-ranked only when one panel is much smaller and the aligned difference is nearly empty, which can indicate a zoomed inset.

### Image splicing

- Elevated ELA score: local compression history may differ on continuous-tone photos, bright-field microscopy, or blots.
- Vertical / horizontal seam: background mean or noise jumps at a column or row.
- Charts, labels, panel borders, and sparse fluorescence fields are excluded from ELA splice flags.
- Panels whose overall recompression error is too low for ELA to separate ordinary tissue edges are also left unflagged.
- Arrows, crop edges, and contrast edits can still create false positives.

### Statistics and data

- `grim_inconsistency`: under an integer-scale assumption, the reported mean is incompatible with n. Continuous clinical units, percentages, physical/biological measurements (area, thickness, intensity, expression, and similar), large-`n` non-discrete means, and sample sizes below 5 are skipped. Likert, rating-scale, and integer-count means remain eligible.
- `grimmer_inconsistency`: under an integer-scale and sample-SD assumption, the reported mean and SD are incompatible with n. The same integer-scale and sample-size guardrails apply.
- `p_value_mismatch`: the p-value recomputed from t/F/χ²/r disagrees with the paper, or the significance decision flips.
- `welch_marker_mismatch`: a Welch p-value recomputed from mean ± SD (n) disagrees with a nearby significance marker.
- `identical_sequence` / `reordered_identical_sequence` / `near_identical_sequence`: source-data or table series repeat, including the same values in a different order. Series whose lengths differ by at most about 15% (and at least 3) are aligned by prefix, suffix, or sliding window.
- `constant_difference` / `constant_ratio` / `linear_relationship`: two numeric series differ by a constant, a constant ratio, or an approximate line `y ≈ a*x + b`. Fractional measurement offsets such as `+0.3` or `-0.15` rank first; time/day, monotonic index, and integer-step columns are filtered.
- `templated_decimal_sequence`: groups differ in their integer parts but reuse the same fractional/decimal endings. Rounded `.00` / `.50` data do not trigger this check.
- `sd_fixed_percent_of_mean`: reported SDs stay near a fixed percentage of the corresponding means.
- `percent_count_mismatch` / `subgroup_count_mismatch`: Table 1 style `n (%)` values disagree with counts, or subgroup counts do not add up to the reported total n. References, bibliography, and acknowledgements are stripped first; page ranges and years such as `93–110 (2020)` are not treated as `n (%)`. Bare Table 1 totals such as `86`, `Total 86`, or `Cases (86)` are accepted as denominators. Clinical staging prose such as `T3 (42.55%)` or `Stage II (30.1%)` is not treated as `n (%)`.
- Screening levels are `clean`, `low`, `review`, and `review_strongly`. Informational notices such as mild trailing-digit skew do not by themselves raise a paper to `review_strongly`.
- `trailing_digit_anomaly`: trailing digits depart from a uniform distribution. `--source-data` feeds decimal measurements from `.xlsx` / `.csv` into this check and reports exact digit counts and proportions. A flag requires both statistical significance and a practical concentration threshold, so large near-uniform scRNA-seq sheets are not flagged for 11–13% top-digit shares.
- `near_identical_sequence` ignores benign matches among statistical output columns (`p_val`, `padj`, `pct.1`, `pct.2`, `logfc`, and similar) and marker-gene summary columns.
- Numeric columns longer than 2,000 rows are not skipped. They go through an O(N) whole-column screen for exact copies, constant differences, constant ratios, templated decimals, and trailing digits. Those sheets are listed in `large_sheets_tiered_screened`. Only extreme sheets above about 500,000 rows or 500 numeric columns are skipped and recorded in `skipped_large_sheets`.
- `synthetic_uniform_noise`: a continuous source-data column looks like uniform white noise (excess kurtosis near `-1.2`, small KS distance to Uniform(min, max), weak lag-1 autocorrelation). This is a low/medium review lead. Genuine uniform experimental designs can trigger it, so it does not by itself raise a paper to `review_strongly`.
- `prng_seed_match`: published values reproduce a named generator and seed (`numpy_mt19937`, `numpy_pcg64`, or `python_random`) after linear scaling. The finding reports generator, seed, matched/total counts, inferred range, and a reproducible snippet. Blank-row gaps and later columns drawn from the same continued stream are checked together. This is high severity and raises the screening level to `review_strongly`.
- `identical_sds`: many SDs are exactly the same.
- `p_value_clustering`: many p-values fall in 0.04–0.05.
- Markdown and HTML tables are parsed when present.
- A Carlisle-style baseline balance test is not implemented.

### Literature

- `retraction_notice` / `correction_notice`: Crossref update records.
- `unresolved_reference_doi`: a sampled reference DOI did not resolve.
- `publication_timeline` / `author_publication_volume`: coarse timeline or volume signals.
- Timeouts, offline use, and HTTP 429 appear only as `warnings`.
- Glued PDF tokens such as `10.1038/s41467-024-53104-9.Correspondence` or `10.1172/JCI204312.The` are cleaned back to the article DOI before Crossref / PubMed lookup.
- Publisher extras such as MDPI `/s1`, AME `/rc`, and eLife `.3.sa0` are stripped to the article DOI. Glued `https://` / `www.` tails are removed.
- Unbalanced trailing `)`, `]`, `.`, or `,` are stripped, while balanced Elsevier parentheses such as `10.1016/S0140-6736(20)30183-5` are preserved.

## Suggested review order

1. Read the six-dimension summary in `report.md`.
2. Open every image comparison sheet.
3. Check whether GRIM and p-value recomputation match the paper’s rounding and one- vs two-sided tests.
4. If network checks ran, open the PubPeer / Crossref links and read them yourself.
5. Record items that cannot be judged as undetermined.
