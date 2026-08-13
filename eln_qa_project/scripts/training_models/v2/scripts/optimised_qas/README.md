# Optimised Q&A Pipeline

This directory contains the scripts used to improve and standardise the Q&A pairs produced during the initial Q&A generation experiments.

The initial Gemma-generated Q&As were useful but required additional restructuring, rewriting, and cleaning before they were suitable for generating model training examples.

---

## Pipeline

The optimisation process was:

```text
Initial generated Q&As
        ↓
Reconstruct Q&As with Gemma
        ↓
Prepare Q&As for rewriting
        ↓
Rewrite/refine with Qwen
        ↓
Deterministic cleaning
        ↓
Final structured Q&A dataset
```

---

## `reconstruct_qas_with_gemma.py`

Uses **Gemma 3 12B** to reconstruct the original generated Q&A data into a more consistent format.

The reconstructed format groups related questions into question families and creates structured answer panels representing different ELN assessment states.

Important question families included:

```text
Evidence
Uncertainty
Evaluation
Missing Information
Improvement
```

The model is not required to generate every question family for every source chunk.

A family should only be included where it can reasonably be supported by the source material.

---

## `create_quin_rewrite.py`

Prepares the reconstructed Q&A data for the rewriting stage.

This acts as an intermediate processing step between Q&A reconstruction and the Qwen rewriting process.

---

## `rewrite_qas_with_qwen.py`

Uses **Qwen** to rewrite and refine the generated Q&A wording.

The purpose of this stage is to improve the clarity and consistency of the questions and answers while preserving their original meaning and grounding in the source material.

---

## `clean_final_qas.py`

Performs deterministic cleaning of the final Q&A JSON.

Unlike the previous stages, this step does not require another LLM.

It is used to correct structural and formatting issues and ensure that the final Q&A files follow a consistent format before they are used to generate ELN training examples.

---

## Question Families

The optimised Q&A structure uses question families to group questions that assess similar aspects of an ELN entry.

Examples include:

- **Evidence** – whether claims or conclusions are adequately supported.
- **Uncertainty** – whether uncertainty or limitations are appropriately recognised.
- **Evaluation** – whether the quality or meaning of experimental information can be critically assessed.
- **Missing Information** – whether important experimental information is absent.
- **Improvement** – what additional information would improve the ELN record.

Not every family is appropriate for every source chunk.

Forcing unsupported question families was avoided because this could cause the model to invent assessment criteria that were not grounded in the original source.

---

## Assessment States

Answer panels were structured around four assessment states:

```text
satisfactory
partially_satisfactory
deficient
not_assessable
```

These represent different possible levels of quality in an ELN entry.

The answer panels are later used to generate individual examples containing a single expected answer for model training.

---

## Known Issue: `assessment_limitations`

One issue that was not completely resolved during development was the generation of the:

```text
assessment_limitations
```

field.

Gemma 3 12B would occasionally return an empty value for this section when reconstructing Q&As.

Attempts were made to reduce this behaviour by altering the prompt and explicitly encouraging the model to populate the field. However, this did not completely eliminate empty `assessment_limitations` values.

This was not considered a sufficiently serious issue to prevent the Q&A dataset from being used.

The limitation was therefore documented rather than introducing increasingly complex generation or correction stages solely to force this field to be populated.

---

## Output

The final output of this pipeline is a cleaned and structured Q&A dataset suitable for the next stage:

```text
Final Q&As
        ↓
Synthetic ELN example generation
        ↓
Train/test split
        ↓
QLoRA fine-tuning
```

The optimisation stage therefore acts as the bridge between the initial experimental Q&A generation process and the final model-training dataset.

This workflow was not continued as the reviews from Quin would result in a infinite cycle of improvements needed from Gemma. We were not able to fix this issues and thus resulted in continuing with a manual check fo the qas in future workflows instead.