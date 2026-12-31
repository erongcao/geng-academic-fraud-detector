# Changelog

## 1.2.1

- Normalize own-DOIs that picked up MDPI `/sN` supplements, AME `/rc` `/prf` `/coif` `/dss` files, eLife version/decision-letter suffixes, glued sentence starts such as `.The`, and glued URLs.
- Harden the streaming `.xlsx` reader for prefixed namespaces, missing cell references, formula cached values, and numeric tokens with thousands separators or trailing `%`.
- Skip GRIM / GRIMMER on continuous percentages, physical/biological units, assay/morphometric context, and large-`n` non-discrete means, while keeping Likert, rating-scale, and integer-count checks.

## 1.2.0

- Uniform white-noise fingerprints and PRNG seed inversion for source-data columns.
