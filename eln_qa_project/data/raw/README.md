# Raw Dataset

This directory contains the original versions of the dataset at each major preprocessing stage. These files should be treated as historical snapshots and should not be modified directly.

## Dataset Versions

### Version 1
**Description:** Initial dataset generated using GitHub Copilot.

- Original chunked JSON files.
- Automatically generated structure.
- No manual standardisation.

---

### Version 2
**Description:** Canonical concept IDs added.

Changes:
- Added `canonical_concept_id` to each chunk.

---

### Version 3
**Description:** Irrelevant information removed.

Changes:
- Removed fields and content not required for the ELN quality framework.
- Fields removed: `source_title`, `institution`

---

### Version 4
**Description:** Improved JSON readability.

Changes:
- Improved formatting without altering the underlying dataset content.

## Notes

These files are considered **raw snapshots** of the dataset at different stages of development.

They should **not** be edited directly.

Any future processing (such as adding authority tiers, standardising controlled vocabularies, generating IDs, or producing training datasets) should create new processed versions rather than modifying these files.

The latest raw dataset is currently **Version 4**.