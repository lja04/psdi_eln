# Initial Q&A Generation

This directory contains the early versions of the Q&A generation pipeline developed for the V2 ELN LLM experiment.

The purpose of these scripts was to investigate how **Gemma 3 12B** could be used to generate source-grounded questions and answers from ELN guidance chunks.

`ABER_001` was used as the initial development chunk.

---

## Development Approach

Several versions of the generation script were created while the Q&A structure and prompting strategy were being developed.

The general process was:

```text
ELN guidance chunk
        ↓
Gemma 3 12B
        ↓
Generated questions
        ↓
Generated answer panels
        ↓
Review of output
        ↓
Prompt / structure changes
        ↓
Next generation version
```

---

## `gemma3_qas_v1.py`

First version of the Gemma-based Q&A generation script.

This was used to test the basic idea of generating training questions directly from an ELN guidance chunk.

---

## `gemma3_qas_v2.py`

Second iteration of the Q&A generation script.

Changes were introduced after reviewing problems and limitations in the first generated dataset.

---

## `gemma3_qas_v3.py`

Further refinement of the generation prompt and Q&A structure.

This version continued the process of making the generated questions more suitable for the intended ELN critical-assessment task.

---

## `gemma3_qas_v4.py`

Final version of the initial Q&A generation experiments.

The results of these experiments informed the later optimised Q&A pipeline.

---

## Q&A Design

The generated Q&As were intended to teach the model to critically assess the quality of ELN entries rather than simply recall information from the guidance source.

Different question families were therefore explored, including areas such as:

- Evidence
- Uncertainty
- Evaluation
- Missing Information
- Improvement

The exact families used depend on what can reasonably be supported by the source chunk.

---

## Assessment States

Questions were designed around four possible assessment states:

```text
satisfactory
partially_satisfactory
deficient
not_assessable
```

This allows the resulting dataset to represent different levels of ELN quality.

---

## Outcome

The initial generation experiments demonstrated that Q&A generation was possible but also identified inconsistencies in the structure and quality of the generated data.

As a result, an additional optimisation pipeline was developed in:

```text
../optimised_qas/
```

This later pipeline reconstructs, rewrites, and cleans the generated Q&A data before it is used to create training examples.