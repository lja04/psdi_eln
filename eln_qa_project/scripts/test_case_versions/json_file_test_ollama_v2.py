'''
Name: json_file_test_ollama_v2.py
Date: 20th July 2026
Author: Leo Arogundade
Description: Generates laboratory notebook assessment questions from a JSON guidance chunk using an Ollama model.
'''

# Import Python's built-in JSON module.
# This lets us read JSON files and convert Python dictionaries into JSON.
import json

# Import Python's built-in HTTP request tool.
# We use this to send the prompt to the local Ollama server.
import urllib.request

# Import Path to make file paths easier to work with.
from pathlib import Path


# Choose the Ollama model.
MODEL = "qwen3:4b"

# Address of the Ollama chat API running on the same GPU node.
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# Path to the input chunk.
INPUT_FILE = Path.home() / "psdi_eln/eln_qa_project/scripts/ABER_001.json"

# Path where the generated Q&A pairs will be saved.
OUTPUT_FILE = Path.home() / "psdi_eln/eln_qa_project/scripts/ABER_001_QAs.json"


# Open the input JSON file and convert it into a Python dictionary.
with INPUT_FILE.open("r", encoding="utf-8") as file:
    chunk = json.load(file)


# Convert the chunk back into nicely formatted JSON text.
# This makes it easy to include the full chunk in the prompt.
chunk_text = json.dumps(
    chunk,
    indent=2,
    ensure_ascii=False
)


# Build the prompt sent to the model.
prompt = f"""
You are helping to build a dataset for an AI assistant that assesses the
quality of scientific laboratory notebook entries.

You will receive one guidance chunk describing a principle of good scientific
record keeping.

Your task is to convert that guidance into:

1. One clear assessment criterion.
2. One core assessment question.
3. Six meaningful question families.
4. Exactly 30 wording variants for each question family.
5. Shared assessment guidance explaining how an AI should judge an actual
   laboratory notebook entry.
6. A focused improvement hint.

IMPORTANT PURPOSE:

The questions must be suitable for asking about an actual laboratory notebook
entry.

Do not generate general knowledge or recall questions such as:

- "Why is recording dates important?"
- "What does the source recommend?"
- "What is the purpose of a laboratory notebook?"

Instead, generate inspection questions such as:

- "Has the experiment date been recorded?"
- "Is the recorded date unambiguous?"
- "What information is missing from the date?"
- "Does the entry include enough detail to reproduce the procedure?"

QUESTION FAMILIES:

Create exactly these six question families:

1. Presence
   Checks whether the required information or practice is visible in the
   notebook entry.

2. Completeness
   Checks whether enough relevant information has been included.

3. Clarity
   Checks whether the information is understandable, specific and unambiguous.

4. Evaluation
   Asks how well the notebook entry meets the assessment criterion.

5. Missing Information
   Identifies information that is absent, incomplete or insufficiently
   explained.

6. Improvement
   Asks what should be added, clarified or corrected to improve the entry.

For each family:

- Create one core family question.
- Create exactly 30 wording variants.
- All 30 variants must assess the same underlying family question.
- The variants should differ naturally in sentence structure and wording.
- Do not simply swap one or two words.
- Do not change the scientific meaning between variants.
- Do not introduce requirements that are not supported by the source chunk.
- Do not include hypothetical notebook examples.
- Do not answer the question as though a specific notebook entry has already
  been provided.
- Questions must refer to terms such as "the entry", "the record",
  "the notebook entry", "the experimental record" or "the documented work".
- Avoid repeatedly beginning questions with the same phrase.
- Avoid producing exact duplicates.
- Avoid yes-or-no wording for every variant. Include a mixture of:
    - yes-or-no checks;
    - open assessment questions;
    - identification questions;
    - judgement questions;
    - improvement questions.

ASSESSMENT GUIDANCE:

Create one shared assessment guidance block containing:

- satisfactory:
  What should be present for the entry to meet the criterion fully.

- partially_satisfactory:
  What an incomplete or only partly adequate entry would look like.

- deficient:
  What would indicate that the criterion has not been met.

- not_assessable:
  When the available notebook content does not provide enough evidence to make
  a judgement.

The guidance must not claim that information is missing merely because it is
not present in a short extract. Use "not assessable" where the relevant section
or context may not have been supplied.

ASSESSABILITY RULES:

Use the chunk's llm_assessability field.

If llm_assessability is "Yes":

- Generate the normal six question families.

If llm_assessability is "Partial":

- Generate conditional questions that acknowledge the limitation.
- Include an assessment_limitation field explaining what cannot reliably be
  determined from notebook text alone.
- Do not make unsupported accusations or assumptions.

If llm_assessability is "No":

- Set generation_status to "excluded".
- Explain briefly why the criterion cannot reliably be assessed from the
  content available to a text-based AI.
- Return empty question_groups.
- Do not force questions from an unassessable criterion.

GROUNDING RULES:

- Base every output field only on the supplied guidance chunk.
- Preserve the original chunk_id, source_id and rubric_category exactly.
- Use the core_recommendation as the main source of the assessment criterion.
- Use why_it_matters to create the significance statement.
- Preserve the supplied evidence as source_evidence.
- Do not add unrelated laboratory notebook requirements.
- Do not invent factual details.
- Do not create notebook examples.
- Do not generate answers tied to imaginary notebook entries.
- Do not accuse a researcher of misconduct, dishonesty or poor practice unless
  this could be directly established from visible evidence.

IMPROVEMENT HINT:

Create one concise improvement hint.

The hint should:

- tell the notebook author what should be added or clarified;
- be directly connected to the assessment criterion;
- avoid rewriting the complete notebook entry;
- avoid inventing the missing information;
- use constructive wording.

OUTPUT REQUIREMENTS:

Return only valid JSON.

Use exactly this structure:

{{
  "chunk_id": "original chunk ID",
  "source_id": "original source ID",
  "rubric_category": "original rubric category",
  "llm_assessability": "Yes, Partial or No",
  "generation_status": "generated or excluded",
  "assessment_criterion": "one concise criterion derived from the chunk",
  "core_assessment_question": "one main inspection question",
  "question_groups": [
    {{
      "question_family": "Presence",
      "family_purpose": "brief explanation of what this family assesses",
      "core_family_question": "the underlying question for this family",
      "wording_variants": [
        "variant 1",
        "variant 2",
        "variant 3"
      ]
    }}
  ],
  "assessment_guidance": {{
    "satisfactory": "description",
    "partially_satisfactory": "description",
    "deficient": "description",
    "not_assessable": "description"
  }},
  "assessment_limitation": "limitation for Partial or No chunks, otherwise an empty string",
  "why_it_matters": "significance derived from the source chunk",
  "improvement_hint": "one constructive hint",
  "source_evidence": "original supporting evidence"
}}

There must be exactly six objects in question_groups, in this order:

1. Presence
2. Completeness
3. Clarity
4. Evaluation
5. Missing Information
6. Improvement

Each question group must contain exactly 30 strings in wording_variants.

Before returning the result, internally check that:

- there are exactly six question groups;
- each group contains exactly 30 variants;
- all variants are questions;
- no exact duplicates appear within a group;
- the questions assess an experimental record rather than recall of the source;
- all questions remain grounded in the supplied chunk.

GUIDANCE CHUNK:

{chunk_text}
"""

# Define the exact JSON structure that the model must return.
output_schema = {
    "type": "object",
    "properties": {
        "chunk_id": {
            "type": "string"
        },
        "source_id": {
            "type": "string"
        },
        "rubric_category": {
            "type": "string"
        },
        "llm_assessability": {
            "type": "string",
            "enum": ["Yes", "Partial", "No"]
        },
        "generation_status": {
            "type": "string",
            "enum": ["generated", "excluded"]
        },
        "assessment_criterion": {
            "type": "string"
        },
        "core_assessment_question": {
            "type": "string"
        },
        "question_groups": {
            "type": "array",
            "minItems": 6,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "question_family": {
                        "type": "string",
                        "enum": [
                            "Presence",
                            "Completeness",
                            "Clarity",
                            "Evaluation",
                            "Missing Information",
                            "Improvement"
                        ]
                    },
                    "family_purpose": {
                        "type": "string"
                    },
                    "core_family_question": {
                        "type": "string"
                    },
                    "wording_variants": {
                        "type": "array",
                        "minItems": 30,
                        "maxItems": 30,
                        "items": {
                            "type": "string"
                        }
                    }
                },
                "required": [
                    "question_family",
                    "family_purpose",
                    "core_family_question",
                    "wording_variants"
                ],
                "additionalProperties": False
            }
        },
        "assessment_guidance": {
            "type": "object",
            "properties": {
                "satisfactory": {
                    "type": "string"
                },
                "partially_satisfactory": {
                    "type": "string"
                },
                "deficient": {
                    "type": "string"
                },
                "not_assessable": {
                    "type": "string"
                }
            },
            "required": [
                "satisfactory",
                "partially_satisfactory",
                "deficient",
                "not_assessable"
            ],
            "additionalProperties": False
        },
        "assessment_limitation": {
            "type": "string"
        },
        "why_it_matters": {
            "type": "string"
        },
        "improvement_hint": {
            "type": "string"
        },
        "source_evidence": {
            "type": "string"
        }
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
        "improvement_hint",
        "source_evidence"
    ],
    "additionalProperties": False
}


# Build the data sent to Ollama.
payload = {
    # Select the model.
    "model": MODEL,

    # Send the prompt as a user message.
    "messages": [
        {
            "role": "user",
            "content": prompt
        }
    ],

    # Wait for the complete response.
    "stream": False,

    # Disable Qwen's visible thinking output.
    "think": False,

    # Ask Ollama to return JSON.
    "format": output_schema,

    # Use conservative settings for more consistent dataset generation.
    "options": {
        "temperature": 0.2,
        "seed": 42,
        "num_ctx": 8192
    }
}


# Convert the Python payload dictionary into JSON bytes.
payload_bytes = json.dumps(payload).encode("utf-8")


# Prepare the HTTP request.
request = urllib.request.Request(
    url=OLLAMA_URL,
    data=payload_bytes,
    headers={"Content-Type": "application/json"},
    method="POST"
)


# Send the request to Ollama.
with urllib.request.urlopen(request, timeout=600) as response:
    # Read the response from Ollama.
    response_text = response.read().decode("utf-8")

    # Convert the API response into a Python dictionary.
    api_result = json.loads(response_text)


# Extract the model's answer.
model_output_text = api_result["message"]["content"]


# Convert the model's JSON answer into a Python dictionary.
generated_qas = json.loads(model_output_text)

# Check that the expected qa_pairs field was actually returned.
if "qa_pairs" not in generated_qas:
    print("The model did not return qa_pairs.")
    print("Raw model output:")
    print(model_output_text)
    raise ValueError("Invalid model output structure")


# Add provenance information that comes directly from the source chunk.
generated_qas["source_id"] = chunk["source_id"]
generated_qas["model"] = MODEL


# Make sure the output folder exists.
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


# Save the generated Q&A pairs as formatted JSON.
with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        generated_qas,
        file,
        indent=2,
        ensure_ascii=False
    )


# Print a confirmation message.
print(f"Generated Q&A pairs for {chunk['chunk_id']}")
print(f"Saved output to: {OUTPUT_FILE}")