# ELN Quality Framework Dataset

## Overview

This directory contains the structured JSON dataset used to develop the Electronic Laboratory Notebook (ELN) Quality Framework and generate training data for the LLM.

The dataset consists of two main components:

- **Source Register (`source_register.jsonl`)** – contains metadata for every source document used in the dataset.
- **Chunk Files (`*.json`)** – contain the individual recommendations extracted from each source.

Each chunk is linked back to its original document using the `source_id` field.

---

# Source Register

The Source Register is a JSON Lines (`.jsonl`) file containing one JSON object per source document.

Example:

```json
{
  "source_id": "Aberystwyth_LabNotebook",
  "source_title": "Guidelines for the Production of Lab Notebooks for Computer Science Modules",
  "institution": "Aberystwyth University",
  "source_type": "University guidance",
  "source_url": "",
  "accessed_date": "2026-07-14",
  "source_tier": "B",
  "publication_date": "",
  "notes": ""
}
```

## Source Register Fields

### `source_id`

Unique identifier for the source document. This value links every chunk back to its original publication.

---

### `source_title`

The full title of the original source document.

---

### `institution`

The organisation or institution responsible for publishing the source.

---

### `source_type`

A controlled category describing the type of source.

Examples include:

- University guidance
- Government guidance
- Journal article
- Professional organisation

---

### `source_url`

The original URL where the source was obtained.

---

### `accessed_date`

The date on which the source was accessed during dataset construction.

---

### `source_tier`

The authority classification assigned to the source according to the project's authority-tier framework.

---

### `publication_date`

The publication date of the source, where available.

---

### `notes`

Optional comments relating to the source.

---

# Chunk Files

Each JSON file contains an array of chunk objects.

Each chunk represents a single recommendation or piece of guidance extracted from one source.

Example:

```json
{
  "chunk_id": "ABER_016",
  "source_id": "Aberystwyth_LabNotebook",
  "chunk_title": "Start New Work on a Fresh Page",
  "rubric_category": "ORG",
  "core_recommendation": "Start each new piece of work on a fresh page.",
  "why_it_matters": "Starting new work on a separate page improves readability and organization.",
  "supporting_concepts": "organization; record structure; segmentation",
  "evidence": "Start each new piece of work on a fresh page.",
  "llm_assessability": "No",
  "suggested_question_types": "Recall",
  "source_tier": "B"
}
```

---

# Chunk Fields

### `chunk_id`

Unique identifier assigned to an individual chunk.

Example:

```
ABER_016
```

---

### `source_id`

Links the chunk back to the corresponding entry in the Source Register.

Every chunk should reference one valid source.

---

### `chunk_title`

A short descriptive title summarising the recommendation contained within the chunk.

---

### `rubric_category`

The rubric category describing which aspect of laboratory record keeping the recommendation relates to.

Current abbreviations are:

| Code | Category |
|------|----------|
| CON | Context |
| DOC | Document Completeness |
| ORG | Organisation & Structure |
| REP | Reproducibility |
| TRA | Transparency |
| INT | Interpretability |
| EID | Experimental Identification |
| EIN | Experimental Inputs |
| ANL | Analysis |
| TRC | Traceability |
| ORD | Observations & Raw Data |
| VER | Version Control |

---

### `core_recommendation`

The primary recommendation extracted from the source.

This should contain the key guidance in a concise form.

---

### `why_it_matters`

A brief explanation describing why the recommendation is important.

This provides useful context for downstream processing and Q&A generation.

---

### `supporting_concepts`

Keywords describing concepts related to the recommendation.

These are primarily used to assist with concept grouping and later canonical concept mapping.

Concepts are stored as semicolon-separated values.

Example:

```
organization; record structure; segmentation
```

---

### `evidence`

Supporting evidence taken directly from the original source.

This field preserves the wording that supports the recommendation.

---

### `llm_assessability`

Indicates whether the recommendation can be objectively assessed by the LLM.

Typical values are:

- Yes
- No

---

### `suggested_question_types`

Suggested question type for future Q&A generation.

Examples include:

- Recall
- Evaluation
- Missing Information
- Comparison
- Application

---

### `source_tier`

Authority classification inherited from the Source Register.

Including this field within each chunk removes the need to repeatedly consult the Source Register during downstream processing.

---

# Relationship Between Files

Every chunk references its parent source using `source_id`.

```
Source Register
────────────────────────────────────
source_id = Aberystwyth_LabNotebook

            │
            ▼

Chunk 1
source_id = Aberystwyth_LabNotebook

Chunk 2
source_id = Aberystwyth_LabNotebook

Chunk 3
source_id = Aberystwyth_LabNotebook
```

This relationship ensures that every recommendation can always be traced back to the original publication.

---

# Design Principles

The dataset has been designed to support:

- Traceability back to original sources.
- Consistent structured metadata.
- Controlled vocabularies.
- Future schema validation.
- Canonical concept mapping.
- Generation of Q&A pairs for LLM training.
- Reproducible dataset construction.

The raw dataset should remain unchanged. Any cleaning, enrichment, or standardisation should be written to processed versions of the dataset rather than modifying the original files.

---

# Rerun Failed

The `rerun_failed` directory contains regenerated outputs for chunks or questions that failed during the original generation process.

Most failures occurred because of temporary issues with the local Ollama server, such as the server crashing or closing a connection unexpectedly.

Failed items were identified using the generation error tracking files and rerun using:

```text
rerun_failed_chunks.py