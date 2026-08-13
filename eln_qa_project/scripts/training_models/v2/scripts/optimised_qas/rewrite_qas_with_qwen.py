"""
Name: rewrite_qas_with_qwen.py
Date: 31st July 2026
Author: Leo Arogundade

Description:
Performs one quality-improvement pass over an existing generated Q&A file
using Qwen3:8b. The original guidance chunk is supplied as the source of truth.
There is no evaluation loop: Qwen rewrites the dataset once and Python saves
the result.

Methodological limitation:

The automated Q&A generation pipeline may occasionally select or justify question families that are only indirectly supported by the source text. 
This reflects the interpretive nature of using language models for schema-based dataset generation. To limit this risk, outputs are constrained 
by controlled family definitions, structured schemas, grounding instructions, and validation checks; however, some semantic misclassification may 
remain and should be considered during downstream evaluation and human review.
"""

import json
import urllib.error
import urllib.request
from pathlib import Path


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

MODEL = "qwen3:8b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# Original guidance chunk.
CHUNK_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/scripts/"
    "test_case_versions/ABER_001.json"
)

# Existing Q&A dataset to improve.
INPUT_QA_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/"
    "ABER_001_QAs_gemma3_v4.json"
)

# New rewritten output. The original file is not overwritten.
OUTPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/rewritten/"
    "ABER_001_QAs_qwen3_rewritten.json"
)

TEMPERATURE = 0.2
SEED = 42
NUM_CTX = 32768
NUM_PREDICT = 12000


# ---------------------------------------------------------------------------
# OUTPUT SCHEMA
# ---------------------------------------------------------------------------

# The schema forces Qwen to return the laboratory-notebook Q&A structure
# instead of an unrelated JSON object.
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
            "enum": ["rewritten"]
        },
        "assessment_criterion": {"type": "string"},
        "core_assessment_question": {"type": "string"},
        "question_groups": {
            "type": "array",
            "minItems": 4,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "question_family": {"type": "string"},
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
# LOAD INPUT FILES
# ---------------------------------------------------------------------------

def load_json(path):
    """Load and return a JSON file."""

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


chunk = load_json(CHUNK_FILE)
current_qas = load_json(INPUT_QA_FILE)

# Both inputs must refer to the same source chunk.
if current_qas.get("chunk_id") != chunk.get("chunk_id"):
    raise ValueError("Q&A file and guidance chunk have different chunk_id values.")

if current_qas.get("source_id") != chunk.get("source_id"):
    raise ValueError("Q&A file and guidance chunk have different source_id values.")

chunk_text = json.dumps(chunk, indent=2, ensure_ascii=False)
qas_text = json.dumps(current_qas, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# BUILD THE SINGLE-PASS REWRITE PROMPT
# ---------------------------------------------------------------------------

prompt = f"""
You are performing one final quality-improvement pass over a generated dataset
of questions and reference answers for assessing scientific laboratory
notebook entries.

The ORIGINAL GUIDANCE CHUNK is the only source of truth.

Rewrite the CURRENT Q&A DATASET into one improved, complete version.

This is not an evaluation task.

Do not:
- produce a review;
- list suggested changes;
- ask for another revision;
- create an unrelated assessment;
- return markdown or commentary.

Return only the complete rewritten JSON dataset.

QUALITY REQUIREMENTS:

1. Preserve these fields exactly:
   - chunk_id
   - source_id
   - rubric_category
   - llm_assessability
   - source_evidence

2. Set generation_status to "rewritten".

3. Keep only question families directly supported by the source.

4. Return between four and six unique families.

5. Improvement is allowed when it directly turns a source recommendation into
   constructive feedback without adding new requirements.

6. Missing Information is allowed only when the source identifies a specific
   item or category of information that should be present.

7. For each family, create between 15 and 30 genuinely distinct questions.

8. Do not infer hidden facts from writing style, level of detail, hesitation,
   corrections, spontaneity, immediate reactions, or missing observations.

9. Do not introduce timestamps, signatures, dates, version history, or other
   mandatory indicators unless the source explicitly requires them.

10. Use the assessment states consistently:

    satisfactory:
    Clear positive visible evidence shows the criterion was met.

    partially_satisfactory:
    Some genuine supporting evidence is present, but it is incomplete or
    ambiguous.

    deficient:
    Positive visible evidence shows the criterion was not met.

    not_assessable:
    There is insufficient visible evidence to determine whether the criterion
    was met.

11. Missing evidence is not evidence of failure.

12. Each answer panel must contain exactly three answers for each state.

13. Do not make claims about authenticity, fabrication, honesty, misconduct,
    or whether the author can be trusted.

14. If llm_assessability is "Partial", assessment_limitation must be non-empty
    and explain what cannot reliably be determined from visible notebook
    content.

15. If llm_assessability is "Yes", assessment_limitation must be empty.

16. Preserve valid existing content where possible, but rewrite or replace
    content that violates these requirements.

ORIGINAL GUIDANCE CHUNK:

{chunk_text}

CURRENT Q&A DATASET:

{qas_text}
"""


# ---------------------------------------------------------------------------
# SEND THE REQUEST TO OLLAMA
# ---------------------------------------------------------------------------

payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": prompt}],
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

print(f"Rewriting Q&As for {chunk['chunk_id']}...")
print(f"Model: {MODEL}")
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
# PARSE AND VALIDATE QWEN'S OUTPUT
# ---------------------------------------------------------------------------

api_result = json.loads(response_bytes.decode("utf-8"))

if "message" not in api_result:
    raise ValueError("Ollama response does not contain a message field.")

try:
    rewritten_qas = json.loads(api_result["message"]["content"])

except json.JSONDecodeError as error:
    print("Qwen did not return valid JSON.")
    print(api_result["message"]["content"])
    raise ValueError("Unable to decode Qwen output.") from error

# Check unchanged provenance fields.
for field in [
    "chunk_id",
    "source_id",
    "rubric_category",
    "llm_assessability"
]:
    if rewritten_qas.get(field) != chunk.get(field):
        raise ValueError(f"Rewritten {field} does not match the source chunk.")

if rewritten_qas.get("source_evidence") != chunk.get("evidence"):
    raise ValueError("Qwen changed the original source evidence.")

if rewritten_qas.get("generation_status") != "rewritten":
    raise ValueError("generation_status must be 'rewritten'.")

question_groups = rewritten_qas["question_groups"]

if not (4 <= len(question_groups) <= 6):
    raise ValueError("Expected between 4 and 6 question families.")

family_names = [group["question_family"] for group in question_groups]

if len(family_names) != len(set(family_names)):
    raise ValueError("Duplicate question-family names were returned.")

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
            f"{family} has {len(variants)} questions; expected 15 to 30."
        )

    for state in states:
        answers = group["answer_panel"].get(state, [])

        if len(answers) != 3:
            raise ValueError(
                f"{family} has {len(answers)} {state} answers; expected 3."
            )

if (
    rewritten_qas["llm_assessability"] == "Partial"
    and not rewritten_qas["assessment_limitation"].strip()
):
    raise ValueError("Partial output has an empty assessment_limitation.")

if (
    rewritten_qas["llm_assessability"] == "Yes"
    and rewritten_qas["assessment_limitation"].strip()
):
    raise ValueError("Yes output should have an empty assessment_limitation.")


# ---------------------------------------------------------------------------
# REMOVE EXACT DUPLICATES AND ADD QUESTION IDS
# ---------------------------------------------------------------------------

seen_questions = set()
duplicates_removed = 0

for group in question_groups:
    unique_questions = []

    for question in group["wording_variants"]:
        cleaned = question.strip()
        normalised = cleaned.lower()

        if normalised in seen_questions:
            duplicates_removed += 1
            continue

        seen_questions.add(normalised)
        unique_questions.append(cleaned)

    group["wording_variants"] = unique_questions

# Do not silently keep a family with fewer than 15 unique questions.
for group in question_groups:
    if len(group["wording_variants"]) < 15:
        raise ValueError(
            f"{group['question_family']} has fewer than 15 unique questions "
            "after duplicate removal."
        )

question_number = 1

for group in question_groups:
    questions_with_ids = []

    for question in group["wording_variants"]:
        questions_with_ids.append(
            {
                "question_id": (
                    f"{chunk['chunk_id']}_Q{question_number:03d}"
                ),
                "question": question
            }
        )
        question_number += 1

    group["wording_variants"] = questions_with_ids


# ---------------------------------------------------------------------------
# ADD METADATA AND SAVE
# ---------------------------------------------------------------------------

rewritten_qas["original_generation_model"] = current_qas.get(
    "model",
    "unknown"
)
rewritten_qas["rewrite_model"] = MODEL
rewritten_qas["rewritten_from"] = INPUT_QA_FILE.name
rewritten_qas["rewrite_settings"] = {
    "temperature": TEMPERATURE,
    "seed": SEED,
    "num_ctx": NUM_CTX,
    "num_predict": NUM_PREDICT
}
rewritten_qas["exact_duplicates_removed"] = duplicates_removed
rewritten_qas["unique_question_count"] = question_number - 1

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        rewritten_qas,
        file,
        indent=2,
        ensure_ascii=False
    )

print()
print("Single-pass rewrite completed successfully.")
print(f"Families: {', '.join(family_names)}")
print(f"Exact duplicates removed: {duplicates_removed}")
print(f"Unique questions: {question_number - 1}")
print(f"Output saved to: {OUTPUT_FILE}")