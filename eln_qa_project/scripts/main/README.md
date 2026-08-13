# Full Q&A and Example Generation Pipeline

This directory contains the main scripts used to generate the complete Q&A and synthetic ELN example dataset.

The pipeline was designed to process all source chunks automatically rather than running the generation process manually for each individual chunk.

---

## Pipeline Overview

The general workflow is:

```text
Processed source JSON
        ↓
Read source chunks
        ↓
Generate Q&A pairs
        ↓
Save Q&A output
        ↓
Generate synthetic ELN examples
        ↓
Save example output
        ↓
Record progress and errors
```

The generation pipeline uses a locally hosted LLM through **Ollama**.

The scripts were designed to run on the university HPC system using SLURM jobs.

---

## `full_generation.py`

This is the main script used to generate Q&A pairs and synthetic ELN examples for the full dataset.

Rather than running separate scripts for each individual chunk, the script processes all chunks contained within a source JSON file.

For each chunk, the script performs two main stages:

```text
Source chunk
     ↓
Q&A generation
     ↓
Generated Q&As
     ↓
Example generation
     ↓
Generated ELN examples
```

### Q&A Generation

The first stage uses the source material to generate structured questions and answer panels.

The generated questions are intended to assess different aspects of ELN quality.

Answer panels represent four possible assessment states:

```text
satisfactory
partially_satisfactory
deficient
not_assessable
```

---

### Example Generation

After the Q&As have been generated, the script creates synthetic ELN examples associated with the questions.

These examples provide realistic scenarios representing different levels of ELN documentation quality.

The generated examples can later be converted into training examples containing a single expected response.

---

## Output Organisation

Generated data is separated into two main categories:

```text
without_examples/
with_examples/
```

### `without_examples/`

Contains the original generated Q&A data before synthetic ELN examples are added.

### `with_examples/`

Contains the generated Q&A data together with the synthetic ELN examples.

Outputs are organised by source and chunk so that data from individual chunks can be inspected and processed independently.

This also prevents the output from one chunk from overwriting another.

---

## Progress Tracking

The generation pipeline records its progress while processing the source data.

Progress tracking is important because generating the complete dataset can take a long time and may require multiple HPC jobs.

Tracking files allow the pipeline to identify which chunks have already been processed successfully.

This prevents completed chunks from unnecessarily being generated again.

---

## Error Tracking

Errors encountered during generation are written to an error tracking JSON file.

A typical error record contains information such as:

```json
{
    "time": "2026-08-08 18:09:30",
    "stage": "example_generation",
    "chunk_id": "ABER_031",
    "message": "Remote end closed connection without response",
    "question_id": "ABER_031_Q016"
}
```

This records:

- when the error occurred;
- which generation stage failed;
- which chunk was being processed;
- the error message;
- the affected question, where applicable.

This allows failed generation tasks to be identified without repeating the entire source.

---

## `rerun_failed_chunks.py`

This script is used to recover chunks that failed during the original generation run.

The main reason for creating this script was that some long-running HPC generation jobs experienced temporary failures, particularly when the local **Ollama server stopped or crashed**.

This could cause individual chunks or generation stages to be skipped even though the rest of the source was processed successfully.

Instead of rerunning the complete generation pipeline, this script reads the recorded errors and attempts to regenerate only the affected data.

---

## Recovery Workflow

The recovery process is:

```text
Original generation
        ↓
Some chunks fail
        ↓
Errors recorded in tracking file
        ↓
rerun_failed_chunks.py
        ↓
Identify affected chunks
        ↓
Regenerate failed work
        ↓
Update output
```

This makes recovery substantially more efficient than regenerating every chunk in the source.

---

## Example Failure

A typical failure caused by the Ollama server becoming unavailable may appear as:

```text
Remote end closed connection without response
```

The error tracking information can then be used by `rerun_failed_chunks.py` to determine which chunk needs to be processed again.

---

## Intended Usage

The normal workflow is:

```text
1. Run full_generation.py
        ↓
2. Check the generation tracking/error files
        ↓
3. If failures occurred, run rerun_failed_chunks.py
        ↓
4. Confirm that the missing chunks have been generated
        ↓
5. Continue with dataset quality assessment and preparation
```

If no generation errors occurred, `rerun_failed_chunks.py` is not required.

---