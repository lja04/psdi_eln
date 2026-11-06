# ELN Assessment Using a Fine-Tuned LLM

## Overview

This directory contains scripts and supporting files for applying a fine-tuned Large Language Model (LLM) to assess electronic laboratory notebook (ELN) entries.

The aim is to investigate whether the fine-tuned model can evaluate a complete experimental record against laboratory notebook documentation criteria and provide useful, constructive feedback.

Two approaches are explored:
1. **Question-based assessment:** Evaluating an ELN against individual documentation criteria using questions derived from the training dataset.
2. **Whole-entry feedback:** Providing the model with an experimental record and requesting general feedback without explicitly evaluating individual criteria.

## Directory Structure

```text
using_model/
├── answers/
│   ├── Example_synthesis_experiment_feedback_1.txt
│   ├── Example_synthesis_experiment_feedback_2.txt
│   ├── real_eln_assessment_all.json
│   ├── real_eln_assessment_summary.ipynb
│   └── real_eln_test_5.json
├── assessment_questions.json
├── assess_real_eln.py
├── Example_synthesis_experiment.dat
├── extract_assessment_questions.py
├── extract_core_questions.py
├── parse_signals_export.py
├── prepare_model_input.py
├── slurm/
│   ├── assess_real_eln.slurm
│   ├── eln_assessment_1531692.err
│   └── eln_assessment_1531692.out
├── summarise_real_eln_assessment.py
└── test_whole_eln_feedback.py
```

## Workflow

### 1. ELN Parsing

**Script:** `parse_signals_export.py`

Parses the example experimental record (`Example_synthesis_experiment.dat`) exported from an electronic laboratory notebook.

The purpose of this stage is to extract experimental information into a structured format suitable for subsequent processing.

### 2. Preparing Model Input

**Script:** `prepare_model_input.py`

Prepares the extracted experimental information for use as input to the fine-tuned LLM.

This involves converting the parsed experimental record into a text representation that can be supplied to the model.

### 3. Extracting Assessment Questions

**Scripts:**
- `extract_assessment_questions.py`
- `extract_core_questions.py`

These scripts extract assessment questions from the existing ELN assessment dataset.

The resulting `assessment_questions.json` file contains questions that can be applied to experimental records to assess their documentation quality.

### 4. Assessing the ELN

**Script:** `assess_real_eln.py`

Applies the fine-tuned model to the experimental record using the extracted assessment questions.

Rather than requesting general feedback, the model evaluates the record against individual documentation criteria.

The assessment is intended to identify areas where the experimental documentation is satisfactory, partially satisfactory, or deficient.

The assessment can also be executed on the university's HPC infrastructure using `slurm/assess_real_eln.slurm`.

### 5. Summarising Results

**Script:** `summarise_real_eln_assessment.py`

Processes the generated assessments to provide a summary of the model's evaluations.

The `answers/` directory contains the assessment outputs and supporting analysis files.

| File | Description |
|---|---|
| `real_eln_assessment_all.json` | Assessment results generated for the experimental record. |
| `real_eln_test_5.json` | Results from a smaller assessment test. |
| `real_eln_assessment_summary.ipynb` | Jupyter notebook for analysing and visualising assessment results. |
| `Example_synthesis_experiment_feedback_1.txt` | Example of generated whole-entry feedback. |
| `Example_synthesis_experiment_feedback_2.txt` | Additional example of generated whole-entry feedback. |

### 6. Whole-Entry Feedback

**Script:** `test_whole_eln_feedback.py`

Investigates the model's ability to generate feedback when provided with an entire experimental record and asked to assess its quality.

Unlike the question-based approach, this method does not explicitly guide the model through individual assessment criteria.

The purpose is to compare the model's general feedback capabilities with its performance when given structured assessment questions.

## HPC Execution

The `slurm/` directory contains files associated with executing the assessment on the University of Southampton's Iridis HPC infrastructure.

| File | Description |
|---|---|
| `assess_real_eln.slurm` | SLURM job submission script. |
| `eln_assessment_1531692.out` | Standard output from the assessment job. |
| `eln_assessment_1531692.err` | Standard error output from the assessment job. |

## Purpose and Limitations

This directory represents an exploratory application of the fine-tuned ELN assessment model to a complete experimental record.

The primary objective is to investigate whether a model trained on individual ELN assessment question-answer pairs can generalise to evaluating a complete laboratory notebook entry.

The experiments also explore the differences between structured, criterion-based assessment and unrestricted feedback generation.

These tests provide an initial indication of the model's practical applicability. However, further evaluation against expert assessments would be required to determine the reliability and accuracy of the generated feedback.

## Project Context

This work forms part of the Physical Sciences Data Infrastructure (PSDI) project investigating the use of open-weight Large Language Models to assess electronic laboratory notebook entries and provide constructive feedback on scientific documentation.