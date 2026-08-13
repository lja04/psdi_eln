"""
Name: reconstruct_qas_with_gemma.py
Date: 3rd August 2026
Author: Leo Arogundade

Description:
Uses Gemma3:12b to reconstruct a final Q&A dataset from:

1. The original guidance chunk.
2. A source-grounded rewrite plan created by Qwen3:8b.
3. The original Gemma-generated Q&A dataset, treated as an untrusted draft.

This is a single reconstruction pass. The script validates that the final
question families match the Qwen plan and that the output preserves the source
provenance.
"""

import json
import urllib.error
import urllib.request
from pathlib import Path


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

MODEL = "gemma3:12b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# Original source chunk.
SOURCE_CHUNK_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/"
    "test_case_versions/ABER_001.json"
)

# Qwen planning output.
REWRITE_PLAN_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/rewrite_plans/"
    "ABER_001_rewrite_plan_qwen3.json"
)

# Original Gemma Q&A output.
DRAFT_QA_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/"
    "ABER_001_QAs_gemma3_v4.json"
)

# Final reconstructed output.
OUTPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/final/"
    "ABER_001_QAs_final.json"
)

TEMPERATURE = 0.3
SEED = 42
NUM_CTX = 32768
NUM_PREDICT = 12000


# ---------------------------------------------------------------------------
# LOAD INPUT FILES
# ---------------------------------------------------------------------------

def load_json(path):
    """Load a JSON file and return it as a Python dictionary."""

    if not path.exists():
        raise FileNotFoundError(f"Required file was not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


source_chunk = load_json(SOURCE_CHUNK_FILE)
rewrite_plan = load_json(REWRITE_PLAN_FILE)
draft_qas = load_json(DRAFT_QA_FILE)


# ---------------------------------------------------------------------------
# CHECK INPUT CONSISTENCY
# ---------------------------------------------------------------------------

expected_chunk_id = source_chunk["chunk_id"]
expected_source_id = source_chunk["source_id"]

if rewrite_plan.get("chunk_id") != expected_chunk_id:
    raise ValueError("Rewrite plan chunk_id does not match the source chunk.")

if draft_qas.get("chunk_id") != expected_chunk_id:
    raise ValueError("Draft Q&A chunk_id does not match the source chunk.")

if rewrite_plan.get("source_id") != expected_source_id:
    raise ValueError("Rewrite plan source_id does not match the source chunk.")

if draft_qas.get("source_id") != expected_source_id:
    raise ValueError("Draft Q&A source_id does not match the source chunk.")


# ---------------------------------------------------------------------------
# BUILD A PLAN-SPECIFIC OUTPUT SCHEMA
# ---------------------------------------------------------------------------

# Extract the family names selected by Qwen.
planned_families = [
    item["question_family"]
    for item in rewrite_plan["selected_families"]
]

# The output schema requires exactly the number of families selected by Qwen.
output_schema = {
    "type": "object",
    "properties": {
        "chunk_id": {"type": "string"},
        "source_id": {"type": "string"},
        "rubric_category": {"type": "string"},
        "llm_assessability": {
            "type": "string",
            "enum": ["Yes", "Partial"]
        },
        "generation_status": {
            "type": "string",
            "enum": ["reconstructed"]
        },
        "assessment_criterion": {"type": "string"},
        "core_assessment_question": {"type": "string"},
        "question_groups": {
            "type": "array",
            "minItems": len(planned_families),
            "maxItems": len(planned_families),
            "items": {
                "type": "object",
                "properties": {
                    "question_family": {
                        "type": "string",
                        "enum": planned_families
                    },
                    "family_purpose": {"type": "string"},
                    "core_family_question": {"type": "string"},
                    "wording_variants": {
                        "type": "array",
                        "minItems": 15,
                        "maxItems": 30,
                        "items": {"type": "string"}
                    },
                    "answer_panel": {
                        "type": "object",
                        "properties": {
                            "satisfactory": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "string"}
                            },
                            "partially_satisfactory": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "string"}
                            },
                            "deficient": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "string"}
                            },
                            "not_assessable": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "string"}
                            }
                        },
                        "required": [
                            "satisfactory",
                            "partially_satisfactory",
                            "deficient",
                            "not_assessable"
                        ],
                        "additionalProperties": False
                    }
                },
                "required": [
                    "question_family",
                    "family_purpose",
                    "core_family_question",
                    "wording_variants",
                    "answer_panel"
                ],
                "additionalProperties": False
            }
        },
        "assessment_guidance": {
            "type": "object",
            "properties": {
                "satisfactory": {"type": "string"},
                "partially_satisfactory": {"type": "string"},
                "deficient": {"type": "string"},
                "not_assessable": {"type": "string"}
            },
            "required": [
                "satisfactory",
                "partially_satisfactory",
                "deficient",
                "not_assessable"
            ],
            "additionalProperties": False
        },
        "assessment_limitation": {"type": "string"},
        "why_it_matters": {"type": "string"},
        "response_guidance": {
            "type": "object",
            "properties": {
                "for_satisfactory": {"type": "string"},
                "for_partial": {"type": "string"},
                "for_deficient": {"type": "string"},
                "for_not_assessable": {"type": "string"}
            },
            "required": [
                "for_satisfactory",
                "for_partial",
                "for_deficient",
                "for_not_assessable"
            ],
            "additionalProperties": False
        },
        "source_evidence": {"type": "string"}
    },
    "required": [
        "chunk_id",
        "source_id",
        "rubric_category",
        "llm_assessability",
        "generation_status",
        "assessment_criterion",
        "core_assessment_question",
        "question_groups",
        "assessment_guidance",
        "assessment_limitation",
        "why_it_matters",
        "response_guidance",
        "source_evidence"
    ],
    "additionalProperties": False
}


# ---------------------------------------------------------------------------
# BUILD THE GEMMA RECONSTRUCTION PROMPT
# ---------------------------------------------------------------------------

source_text = json.dumps(source_chunk, indent=2, ensure_ascii=False)
plan_text = json.dumps(rewrite_plan, indent=2, ensure_ascii=False)
draft_text = json.dumps(draft_qas, indent=2, ensure_ascii=False)

prompt = f"""
You are reconstructing a final dataset of assessment questions and reference
answers for an AI assistant that reviews scientific laboratory notebook
entries.

You will receive:

1. The original source chunk.
2. A source-grounded rewrite plan.
3. An existing Q&A dataset that must be treated as an untrusted draft.

The original source chunk is the factual authority.

The rewrite plan is the required design specification.

The draft Q&A dataset is optional raw material only.

Do not preserve a question family, question, answer, or limitation merely
because it appears in the draft.

Reuse draft content only when it fully complies with both the source and the
rewrite plan.

This is one final reconstruction pass.

Do not:
- produce an evaluation report;
- list suggested changes;
- explain your reasoning;
- request another revision;
- return markdown or commentary.

Return only the complete reconstructed JSON object.


BINDING PLAN RULES:

Use exactly these question families:

{json.dumps(planned_families, ensure_ascii=False)}

Return each selected family exactly once.

Follow the reason and family_focus given for each selected family.

Do not include any family that is absent from the rewrite plan.

Follow all allowed_evidence, prohibited_inferences, state_logic,
assessment_limitation, and generation_instructions in the rewrite plan.


ASSESSMENT-STATE RULES:

satisfactory:
Clear positive visible evidence shows that the criterion was met.

partially_satisfactory:
Some genuine supporting evidence is present, but it is incomplete or
ambiguous.

deficient:
Positive visible evidence shows that the criterion was not met.

not_assessable:
The visible record contains insufficient evidence to determine whether the
criterion was met.

Missing evidence is not evidence of failure.

The absence of a visible problem is not evidence of success.


QUESTION REQUIREMENTS:

For each family:

- generate between 15 and 30 genuinely distinct questions;
- assess an experimental record rather than the source document;
- avoid source-recall questions;
- avoid hypothetical notebook examples;
- avoid exact and near-identical duplicates;
- remain within the family_focus in the rewrite plan.


ANSWER PANEL REQUIREMENTS:

For each family, return exactly three answers for each state:

- satisfactory
- partially_satisfactory
- deficient
- not_assessable

The answers must remain grounded in the source.

Do not invent experimental facts.

Do not introduce authenticity, fabrication, honesty, or misconduct claims.


PROVENANCE RULES:

Preserve these fields exactly from the source chunk:

- chunk_id
- source_id
- rubric_category
- llm_assessability

Copy source_chunk["evidence"] into source_evidence.

Use source_chunk["why_it_matters"] for why_it_matters.

Set generation_status to "reconstructed".


ORIGINAL SOURCE CHUNK:

{source_text}


SOURCE-GROUNDED REWRITE PLAN:

{plan_text}


UNTRUSTED DRAFT Q&A DATASET:

{draft_text}
"""


# ---------------------------------------------------------------------------
# SEND THE REQUEST TO OLLAMA
# ---------------------------------------------------------------------------

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": prompt
        }
    ],
    "stream": False,
    "think": False,
    "format": output_schema,
    "options": {
        "temperature": TEMPERATURE,
        "seed": SEED,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT
    }
}

request = urllib.request.Request(
    url=OLLAMA_URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print(f"Reconstructing final Q&As for {expected_chunk_id}...")
print(f"Model: {MODEL}")
print(f"Planned families: {', '.join(planned_families)}")
print("This may take several minutes.")

try:
    with urllib.request.urlopen(request, timeout=1800) as response:
        response_bytes = response.read()

except urllib.error.HTTPError as error:
    error_body = error.read().decode("utf-8", errors="replace")
    raise RuntimeError(
        f"Ollama returned HTTP error {error.code}:\n{error_body}"
    ) from error

except urllib.error.URLError as error:
    raise RuntimeError(
        "Could not connect to Ollama. Make sure 'ollama serve' is running."
    ) from error


# ---------------------------------------------------------------------------
# PARSE GEMMA'S OUTPUT
# ---------------------------------------------------------------------------

api_result = json.loads(response_bytes.decode("utf-8"))

if "message" not in api_result:
    raise ValueError("Ollama response does not contain a message field.")

try:
    final_qas = json.loads(api_result["message"]["content"])

except json.JSONDecodeError as error:
    print("Gemma did not return valid JSON.")
    print(api_result["message"]["content"])
    raise ValueError("Unable to decode Gemma output as JSON.") from error

# ---------------------------------------------------------------------------
# PRESERVE SOURCE-DERIVED FIELDS
# ---------------------------------------------------------------------------

# These fields have already been decided by the source chunk or rewrite plan.
# Assign them directly in Python rather than relying on Gemma to copy them
# exactly.

final_qas["source_evidence"] = source_chunk["evidence"]

final_qas["why_it_matters"] = source_chunk["why_it_matters"]

final_qas["assessment_limitation"] = rewrite_plan["assessment_limitation"]

# ---------------------------------------------------------------------------
# VALIDATE THE FINAL OUTPUT
# ---------------------------------------------------------------------------

for field in [
    "chunk_id",
    "source_id",
    "rubric_category",
    "llm_assessability"
]:
    if final_qas.get(field) != source_chunk.get(field):
        raise ValueError(
            f"Final {field} does not match the source chunk."
        )

if final_qas.get("generation_status") != "reconstructed":
    raise ValueError(
        "generation_status must be 'reconstructed'."
    )

question_groups = final_qas["question_groups"]

returned_families = [
    group["question_family"]
    for group in question_groups
]

# Compare as sets so order does not matter.
if set(returned_families) != set(planned_families):
    raise ValueError(
        "Returned question families do not match the Qwen rewrite plan. "
        f"Planned: {sorted(planned_families)}. "
        f"Returned: {sorted(returned_families)}."
    )

if len(returned_families) != len(set(returned_families)):
    raise ValueError("Duplicate question families were returned.")

states = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]

for group in question_groups:
    family = group["question_family"]
    variants = group["wording_variants"]

    if not (15 <= len(variants) <= 30):
        raise ValueError(
            f"{family} contains {len(variants)} questions. "
            "Expected between 15 and 30."
        )

    for state in states:
        answers = group["answer_panel"].get(state, [])

        if len(answers) != 3:
            raise ValueError(
                f"{family} contains {len(answers)} "
                f"{state} answers instead of 3."
            )

# The final limitation must match the binding Qwen plan exactly.
if (
    source_chunk["llm_assessability"] == "Partial"
    and not final_qas["assessment_limitation"].strip()
):
    raise ValueError(
        "The Qwen rewrite plan contains an empty assessment limitation "
        "for a Partial chunk."
    )

if (
    source_chunk["llm_assessability"] == "Yes"
    and final_qas["assessment_limitation"].strip()
):
    raise ValueError(
        "The Qwen rewrite plan contains an assessment limitation "
        "for a fully assessable chunk."
    )


# ---------------------------------------------------------------------------
# REMOVE EXACT DUPLICATES
# ---------------------------------------------------------------------------

seen_questions = set()
duplicates_removed = 0

for group in question_groups:
    unique_questions = []

    for question in group["wording_variants"]:
        cleaned_question = question.strip()
        normalised_question = cleaned_question.lower()

        if normalised_question in seen_questions:
            duplicates_removed += 1
            continue

        seen_questions.add(normalised_question)
        unique_questions.append(cleaned_question)

    group["wording_variants"] = unique_questions


# Stop if deduplication leaves a family below the required minimum.
for group in question_groups:
    family = group["question_family"]
    question_count = len(group["wording_variants"])

    if question_count < 15:
        raise ValueError(
            f"{family} contains only {question_count} unique questions "
            "after duplicate removal."
        )


# ---------------------------------------------------------------------------
# ADD RELIABLE QUESTION IDS
# ---------------------------------------------------------------------------

question_number = 1

for group in question_groups:
    questions_with_ids = []

    for question in group["wording_variants"]:
        questions_with_ids.append(
            {
                "question_id": (
                    f"{expected_chunk_id}_Q{question_number:03d}"
                ),
                "question": question
            }
        )

        question_number += 1

    group["wording_variants"] = questions_with_ids


# ---------------------------------------------------------------------------
# ADD RECONSTRUCTION METADATA
# ---------------------------------------------------------------------------

final_qas["initial_generator_model"] = draft_qas.get(
    "model",
    "unknown"
)

final_qas["planner_model"] = rewrite_plan.get(
    "planner_model",
    "unknown"
)

final_qas["reconstruction_model"] = MODEL

final_qas["reconstructed_from"] = DRAFT_QA_FILE.name
final_qas["rewrite_plan_file"] = REWRITE_PLAN_FILE.name

final_qas["reconstruction_settings"] = {
    "temperature": TEMPERATURE,
    "seed": SEED,
    "num_ctx": NUM_CTX,
    "num_predict": NUM_PREDICT
}

final_qas["exact_duplicates_removed"] = duplicates_removed
final_qas["unique_question_count"] = question_number - 1


# ---------------------------------------------------------------------------
# SAVE THE FINAL DATASET
# ---------------------------------------------------------------------------

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        final_qas,
        file,
        indent=2,
        ensure_ascii=False
    )


# ---------------------------------------------------------------------------
# PRINT A SUMMARY
# ---------------------------------------------------------------------------

print()
print("Final reconstruction completed successfully.")
print(f"Chunk: {expected_chunk_id}")
print(f"Families: {', '.join(returned_families)}")
print(f"Exact duplicates removed: {duplicates_removed}")
print(f"Unique questions: {question_number - 1}")
print(f"Final output saved to: {OUTPUT_FILE}")