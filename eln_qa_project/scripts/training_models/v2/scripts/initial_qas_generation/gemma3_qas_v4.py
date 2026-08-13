'''
Name: json_file_test_ollama_v5.py
Date: 21st July 2026
Author: Leo Arogundade
Description: Generates laboratory notebook assessment questions from a JSON guidance chunk using an Ollama model.
'''

# Import Python's built-in JSON tools.
import json

# Import Python's built-in HTTP request tools.
import urllib.error
import urllib.request

# Import the current date for generation metadata.
from datetime import date

# Import Path for working with file paths.
from pathlib import Path

# CONFIGURATION

# Ollama model used to generate the questions.
MODEL = "gemma3:12b"

# Ollama API address.
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# Folder containing this Python script.
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = Path("/home/la3g22/psdi_eln/eln_qa_project/qas")

# Input chunk file.
INPUT_FILE = Path("/home/la3g22/psdi_eln/eln_qa_project/scripts/test_case_versions/ABER_001.json")

# Output file.
OUTPUT_FILE = RESULTS_DIR / "ABER_001_QAs_gemma3_v4.json"

# Generation settings.
TEMPERATURE = 0.4
SEED = 42
NUM_CTX = 16384
NUM_PREDICT = 12000

# OUTPUT SCHEMA

# This schema controls the JSON structure returned by Ollama.
#
# The model must return:
# - one assessment criterion;
# - one core assessment question;
# - six suitable question families;
# - 30 wording variants per family;
# - shared assessment guidance;
# - improvement guidance.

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
            "enum": [
                "Yes",
                "Partial"
            ]
        },
        "generation_status": {
            "type": "string",
            "enum": [
                "generated"
            ]
        },
        "assessment_criterion": {
            "type": "string"
        },
        "core_assessment_question": {
            "type": "string"
        },

        "question_groups": {
            "type": "array",
            "minItems": 4,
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
                            "Improvement",
                            "Evidence",
                            "Uncertainty",
                            "Chronology",
                            "Traceability",
                            "Reproducibility",
                            "Consistency",
                            "Specificity",
                            "Identification",
                            "Transparency",
                            "Procedure",
                            "Data Quality",
                            "Interpretability"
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
                        "minItems": 15,
                        "maxItems": 30,
                        "items": {
                            "type": "string"
                        }
                    },

                    "answer_panel": {
                        "type": "object",
                        "properties": {
                            "satisfactory": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {
                                    "type": "string"
                                }
                            },

                            "partially_satisfactory": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {
                                    "type": "string"
                                }
                            },

                            "deficient": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {
                                    "type": "string"
                                }
                            },

                            "not_assessable": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {
                                    "type": "string"
                                }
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

        "response_guidance": {
            "type": "object",
            "properties": {
                "for_satisfactory": {
                    "type": "string"
                },
                "for_partial": {
                    "type": "string"
                },
                "for_deficient": {
                    "type": "string"
                },
                "for_not_assessable": {
                    "type": "string"
                }
            },

            "required": [
                "for_satisfactory",
                "for_partial",
                "for_deficient",
                "for_not_assessable"
            ],

            "additionalProperties": False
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
        "response_guidance",
        "source_evidence"
    ],

    "additionalProperties": False
}

# LOAD THE INPUT CHUNK

# Check that the input file exists before trying to open it.
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file was not found: {INPUT_FILE}"
    )


# Read the JSON chunk into a Python dictionary.
with INPUT_FILE.open("r", encoding="utf-8") as file:
    chunk = json.load(file)


# Check that the fields needed by the script are present.
required_chunk_fields = [
    "chunk_id",
    "source_id",
    "rubric_category",
    "core_recommendation",
    "why_it_matters",
    "evidence",
    "llm_assessability"
]

missing_chunk_fields = [
    field
    for field in required_chunk_fields
    if field not in chunk
]

if missing_chunk_fields:
    raise ValueError(
        "The input chunk is missing these fields: "
        f"{missing_chunk_fields}"
    )


# Chunks marked No should not be sent to Ollama.

# The current schema requires six question groups, so No chunks are
# skipped before generation rather than forcing unsuitable questions.

if chunk["llm_assessability"] == "No":
    print(
        f"Skipping {chunk['chunk_id']}: "
        "llm_assessability is No."
    )
    raise SystemExit


# Only Yes and Partial chunks should reach this point.

if chunk["llm_assessability"] not in ["Yes", "Partial"]:
    raise ValueError(
        "llm_assessability must be Yes, Partial, or No."
    )


# Convert the chunk into formatted JSON text for the prompt.

chunk_text = json.dumps(
    chunk,
    indent=2,
    ensure_ascii=False
)

# BUILD THE PROMPT (Co-pilot helped here)

prompt = f"""
You are helping to build a dataset for an AI assistant that assesses the
quality of scientific laboratory notebook entries.

You will receive one guidance chunk describing a principle of good scientific
record keeping.

Your task is to convert that guidance into:

1. One concise assessment criterion.
2. One core assessment question.
3. Between four and six suitable question families.
4. Between 15 and 30 candidate wording variants for each selected family.
5. A small panel of canonical reference answers for each question family.
6. Shared assessment guidance.
7. Constructive response guidance.

PURPOSE OF THE QUESTIONS:

The questions will eventually be applied to actual scientific laboratory
notebook entries.

The questions must therefore inspect the quality of an experimental record.

Do not generate general knowledge or source-recall questions such as:

- "What does the source recommend?"
- "Why is this laboratory practice important?"
- "What is the purpose of a laboratory notebook?"

Generate assessment questions such as:

- "Does the entry clearly state the experimental objective?"
- "Are all measurements accompanied by suitable units?"
- "What information is missing from the recorded method?"
- "Can the timing of recording be determined from the available evidence?"


STRICT GROUNDING:

The supplied guidance chunk may describe a narrow criterion.

Do not broaden the criterion beyond what is explicitly supported by:

- core_recommendation
- why_it_matters
- evidence

The purpose of this generation is not to assess general laboratory notebook
quality.

It is to assess only the specific criterion represented by the supplied chunk.

Do not introduce related laboratory notebook requirements simply because they
are generally good practice.

For every proposed question family, ask internally:

"Can this family be justified directly from the supplied source evidence?"

If not, do not include it.

Do not infer additional requirements, expected content, warning signs or good
practice indicators unless they are directly supported by the supplied chunk.


QUESTION FAMILY SELECTION:

Choose between four and six distinct question families.

Select only families that are directly supported by the supplied guidance
chunk.

Never invent additional families simply to reach the maximum.

For narrow or partially assessable criteria, prefer four or five genuinely
distinct families rather than forcing six.

Select the families from this allowed list:

- Presence
- Completeness
- Clarity
- Evaluation
- Missing Information
- Improvement
- Evidence
- Uncertainty
- Chronology
- Traceability
- Reproducibility
- Consistency
- Specificity
- Identification
- Transparency
- Procedure
- Data Quality
- Interpretability

Do not automatically use the same families for every chunk.

Each selected family must assess a meaningfully different aspect of the same
source criterion.

Do not select a family if it would create an artificial, irrelevant or
unsupported question.

Do not select Missing Information unless the source explicitly identifies a
specific item or category of information that should be present.

A recommendation about when recording occurs does not automatically define
particular missing content.

Do not select Presence merely to ask whether arbitrary indirect indicators are
present.

Prefer Evidence when the purpose is to determine whether visible evidence
supports the criterion.

The selected family names must be unique.

STRICT FAMILY EXCLUSION RULE:

Do not select a question family merely because it could theoretically relate
to the criterion.

The source must directly support the assessment dimension represented by that
family.

In particular:

- Do not select Missing Information unless the source identifies specific
  information or a category of information that should be recorded.

- Do not select Transparency unless the source concerns disclosure,
  alterations, corrections, provenance, audit trails or similar transparency
  requirements.

- Do not select Procedure unless the source criterion concerns how an
  experimental procedure should be documented or performed.

- Do not infer recording time from the amount of procedural detail,
  completeness of the method, writing style, corrections, missing
  observations or other indirect characteristics.

For criteria concerning contemporaneous recording, families such as Evidence,
Uncertainty, Evaluation and Improvement are usually more directly relevant.

However, select them only if justified by the supplied chunk.


REAL-TIME RECORDING RULE:

When the supplied chunk concerns whether information was recorded during
experimental work rather than written up later, assess only evidence relevant
to the timing of recording.

Do not assume that any of the following demonstrate contemporaneous recording:

- detailed writing
- informal writing style
- hesitation or uncertainty
- spontaneous wording
- corrections
- immediate reactions
- extensive observations
- changes in tone
- narrative flow
- apparent thought processes
- high levels of detail

These features may appear in either contemporaneous or retrospective records
and must not be treated as reliable evidence of recording time unless the
source explicitly states otherwise.

Similarly, do not assume that missing detail demonstrates delayed recording.

The absence of observations, reflections, detail, corrections or other
information is not evidence that the entry was written later.


VISIBLE-EVIDENCE RULES:

Questions must assess information or evidence that could be visible in the
experimental record supplied to the final assistant.

Do not assume that the final notebook text automatically reveals:

- when it was written
- where it was written
- whether the author was honest
- whether the author relied on memory
- whether data were first written somewhere else
- whether hidden edits were made
- whether the recorded procedure was actually followed

Where these matters cannot be established directly, ask whether the available
record provides evidence or whether the issue can be assessed.

Do not treat absence of evidence as proof that poor practice occurred.

The correct assessment may be that the available information is insufficient.


DEFICIENT VS NOT_ASSESSABLE:

This distinction is essential.

Use "deficient" only when the visible notebook record contains positive
evidence that the criterion was not met.

For a real-time recording criterion, deficient requires visible evidence such
as an explicit statement or clearly recorded information showing that the
entry was written or reconstructed after the experimental work.

Example:

"I wrote up yesterday's experiment this morning."

This may support a deficient assessment.

Do NOT classify an entry as deficient merely because there is no evidence of
when the entry was written.

If the available record contains no reliable evidence about recording time,
the correct outcome is "not_assessable".

Therefore:

evidence supporting the criterion
    -> satisfactory or partially_satisfactory

explicit evidence that the criterion was not met
    -> deficient

insufficient evidence
    -> not_assessable

Never treat not_assessable as a weaker form of deficient.


NO AUTHENTICITY OR MISCONDUCT JUDGEMENTS:

Do not generate questions or answers about:

- authenticity
- fabrication
- honesty
- dishonesty
- misconduct
- whether the author can be trusted
- whether the record is genuine
- whether the researcher deliberately altered information

The source criterion concerns record-keeping quality, not researcher integrity.

Avoid wording such as:

- "Is this authentic?"
- "Was this fabricated?"
- "Can the author be trusted?"
- "Does this appear genuine?"

Instead use wording such as:

- "Does the available evidence support this criterion?"
- "Can this criterion be assessed from the available record?"
- "What conclusion can be reached from the visible evidence?"


EVIDENCE-BASED LANGUAGE:

Prefer wording such as:

- provides evidence
- indicates
- suggests
- supports the conclusion
- allows assessment
- makes it possible to determine
- can be determined from the available record

Avoid wording such as:

- proves
- guarantees
- definitively confirms
- definitively verifies

Only use definitive wording when the supplied criterion can genuinely be
judged directly from visible notebook content.


NO UNSUPPORTED REQUIREMENTS:

Do not introduce a new mandatory requirement unless it appears in, or is
clearly supported by, the supplied guidance chunk.

Do not automatically require:

- timestamps
- signatures
- version history
- instrument identifiers
- sample identifiers
- units
- raw data
- dates
- exact times

Only require these when the supplied chunk supports them.

A possible form of evidence must not be presented as a mandatory requirement.


FAMILY-SPECIFIC GUIDANCE:

Evidence:

Evidence questions should ask whether the available record contains visible
evidence that supports or contradicts the source criterion.

Good examples:

- "Does the available record provide evidence that the criterion was met?"
- "What evidence, if any, supports this assessment?"
- "Does the entry support the conclusion that this practice occurred?"

Do not prescribe a specific form of evidence unless the source requires it.


Uncertainty:

Uncertainty questions should explicitly allow an outcome in which the
criterion cannot be determined.

Good examples:

- "Can this criterion be determined from the available evidence?"
- "Is there enough information to make a reliable assessment?"
- "What conclusion, if any, can be reached from the available record?"


Evaluation:

Evaluation questions should ask for an overall judgement about whether the
visible evidence supports the source criterion.

Keep the judgement restricted to the source criterion.

Good examples:

- "Overall, does the available evidence support this criterion?"
- "To what extent does the record support the conclusion that the criterion was
  met?"

Do not ask about authenticity, credibility, honesty or fabrication.


Improvement:

The Improvement family must ask what feedback or hint the AI assistant should
give to improve the entry or future recording practice.

It must not ask whether the notebook entry itself contains recommendations,
advice or guidance.

Correct examples:

- "What should the author clarify to improve this entry?"
- "What feedback would help the author meet this criterion?"
- "How could the record-keeping practice be improved?"

Incorrect examples:

- "Does the entry provide advice for future experiments?"
- "Does the entry contain recommendations for better record keeping?"

The improvement advice must remain grounded in the source.

Do not invent additional strategies such as:

- reminders
- checklists
- alarms
- dedicated recording periods
- software tools
- workflow systems

unless these are explicitly supported by the source.

Do not advise the user to alter an existing poor record so that it appears to
meet the criterion retrospectively.


WORDING VARIATION:

For each selected question family, create Between 15 and 30 wording variants.

Within each group of 15 to 30, include a mixture of:

- direct assessment checks
- open-ended assessment questions
- evidence-seeking questions
- questions that permit an uncertain or not-assessable outcome
- constructive or user-facing questions

The 15 - 30 variants must remain connected to the same family criterion.

They must not merely swap one or two words.

Vary:

- sentence structure
- vocabulary
- level of formality
- directness
- open and closed question forms
- whether the question asks for evidence, judgement or uncertainty

Avoid exact duplicates and near-identical formulations.

Do not create hypothetical notebook examples.

Do not answer the questions as though a specific notebook entry has already
been provided.


ANSWER PANEL:

For each selected question family, generate exactly three canonical reference
answers for each assessment outcome:

- satisfactory
- partially_satisfactory
- deficient
- not_assessable

These answers are shared across all wording variants in that question family.

Do not generate a separate answer for every wording variant.

The three answers within each assessment outcome should express the same
underlying judgement using meaningfully different wording.

The answers should be concise and suitable as reference answers for later
training and evaluation.

They must remain grounded in the supplied guidance chunk.

Do not invent details from a hypothetical laboratory notebook entry.

Because no specific ELN entry is being assessed at this stage, the answers
should describe the type of evidence or conclusion expected rather than refer
to invented experimental details.


ANSWER PANEL DEFINITIONS:

satisfactory:

Clear visible evidence supports the conclusion that the source criterion was
met.

For example:

"The available record clearly supports the conclusion that the criterion was
met."


partially_satisfactory:

Some genuine evidence supports the criterion, but that evidence is incomplete,
ambiguous or insufficient for a fully satisfactory judgement.

For example:

"The record contains some evidence supporting the criterion, but the available
information is not sufficient for a fully satisfactory assessment."


deficient:

Positive visible evidence shows that the source criterion was not met.

For example:

"The available record explicitly indicates that the criterion was not met."

Never write deficient answers that infer failure purely from missing evidence.


not_assessable:

The available record does not contain enough evidence to determine whether the
criterion was met.

For example:

"There is insufficient evidence to make a reliable assessment."

Do not treat not_assessable as evidence of failure.

CRITICAL ANSWER PANEL RULE:

The meaning of each assessment state must remain the same regardless of the
question family.

A question family's wording must never redefine the assessment states.

In particular:

DEFICIENT requires positive visible evidence that the source criterion was not
met.

Missing information, missing dates, missing detail, missing corrections,
missing procedural information or absence of evidence must NEVER by
themselves produce a deficient answer.

If the relevant evidence is absent, the answer must normally be
not_assessable.

Similarly, satisfactory requires positive evidence that the criterion was met.

The absence of evidence of a problem is not evidence that the criterion was
satisfied.

Therefore:

positive evidence criterion met
    -> satisfactory

some genuine but incomplete supporting evidence
    -> partially_satisfactory

positive evidence criterion failed
    -> deficient

insufficient evidence either way
    -> not_assessable


ANSWER CONSISTENCY CHECK:

Before returning each answer panel, check internally:

1. Does satisfactory require actual supporting evidence?
2. Does partially_satisfactory contain some genuine supporting evidence?
3. Does deficient require positive evidence that the criterion was not met?
4. Does not_assessable represent insufficient evidence rather than failure?
5. Have unsupported indicators been introduced?
6. Have authenticity, honesty or misconduct judgements been introduced?
7. Does every answer remain grounded only in the supplied source chunk?

If any answer fails these checks, rewrite it before returning the JSON.


ASSESSABILITY RULES:

If llm_assessability is "Yes":

- Generate between four and six suitable question families.
- Use only families directly supported by the supplied chunk.
- Phrase questions as direct assessments of visible notebook content.
- Set assessment_limitation to an empty string.

If llm_assessability is "Partial":

- Generate between four and six suitable question families.
- Prefer four or five families when the source criterion is narrow.
- Include questions that explicitly permit uncertainty.
- Do not imply that the criterion can always be judged from notebook text.
- Fill assessment_limitation with a clear explanation of what cannot be
  reliably determined.

MANDATORY ASSESSMENT LIMITATION RULE:

If llm_assessability is "Partial", assessment_limitation MUST contain a
non-empty explanation.

An empty string is invalid for Partial chunks.

Before returning the JSON, check:

If llm_assessability == "Partial" and assessment_limitation == "":
    rewrite assessment_limitation before returning the result.

The limitation must explain what cannot reliably be determined from visible
notebook content.

For a criterion concerning contemporaneous recording, an appropriate
limitation would explain that the exact timing of recording cannot always be
determined unless the visible record contains evidence relevant to when the
entry was created.

ASSESSMENT GUIDANCE RULES:

Create one shared assessment_guidance object.

It must distinguish clearly between:

satisfactory:
Visible evidence shows that the criterion has been met.

partially_satisfactory:
Some relevant evidence is present, but the criterion is incomplete, unclear or
only partly supported.

deficient:
Visible evidence shows that the criterion has not been met.

not_assessable:
The available record does not contain enough evidence to make a reliable
judgement.

Do not classify an entry as deficient merely because a short extract does not
contain the relevant evidence.

When the criterion concerns hidden behaviour or timing, a deficient judgement
must require explicit visible evidence of the problem.

ASSESSMENT LIMITATION:

If llm_assessability is "Partial", assessment_limitation MUST NOT be empty.

It must explain precisely why the criterion cannot always be determined from
visible notebook content.

Do not use a generic limitation.

For example, if the criterion concerns when information was recorded, explain
that recording time may not be determinable unless the visible record contains
relevant timing evidence.

If llm_assessability is "Yes", assessment_limitation must be an empty string.

RESPONSE GUIDANCE:

Create one response for each possible assessment outcome.

for_satisfactory:
State that the criterion should not be raised as an issue. It may optionally
be acknowledged briefly as a strength.

for_partial:
Explain what remains incomplete or unclear and provide a focused hint.

for_deficient:
Explain the visible problem and provide a focused improvement hint.

for_not_assessable:
Do not treat the criterion as failed. Explain the limitation only when it is
useful to the user.

The responses must be constructive and must not rewrite the complete notebook
entry.


GROUNDING RULES:

Base every generated field only on the supplied guidance chunk.

Preserve these fields exactly:

- chunk_id
- source_id
- rubric_category
- llm_assessability

Use core_recommendation as the main source of the assessment criterion.

Use why_it_matters to create the significance statement.

Copy the supplied evidence into source_evidence.

Do not add unrelated laboratory notebook requirements.

Do not invent factual or scientific details.

Do not accuse a researcher of dishonesty, misconduct or poor practice unless
this could be established directly from visible evidence.


OUTPUT REQUIREMENTS:

Return only valid JSON.

Use exactly this structure:

{{
  "chunk_id": "original chunk ID",
  "source_id": "original source ID",
  "rubric_category": "original rubric category",
  "llm_assessability": "Yes or Partial",
  "generation_status": "generated",
  "assessment_criterion": "one concise criterion",
  "core_assessment_question": "one main inspection question",
  "question_groups": [
    {{
      "question_family": "one allowed family",
      "family_purpose": "what this family assesses",
      "core_family_question": "the underlying family question",
      "wording_variants": [
        "question wording 1",
        "question wording 2"
      ],
      "answer_panel": {{
        "satisfactory": [
          "reference answer 1",
          "reference answer 2",
          "reference answer 3"
        ],
        "partially_satisfactory": [
          "reference answer 1",
          "reference answer 2",
          "reference answer 3"
        ],
        "deficient": [
          "reference answer 1",
          "reference answer 2",
          "reference answer 3"
        ],
        "not_assessable": [
          "reference answer 1",
          "reference answer 2",
          "reference answer 3"
        ]
      }}
    }}
  ],
  "assessment_guidance": {{
    "satisfactory": "guidance",
    "partially_satisfactory": "guidance",
    "deficient": "guidance",
    "not_assessable": "guidance"
  }},
  "assessment_limitation": "non-empty limitation for Partial; empty string only for Yes",
  "why_it_matters": "significance derived from the chunk",
  "response_guidance": {{
    "for_satisfactory": "Do not raise this criterion as an issue. Optionally acknowledge it briefly as a strength.",
    "for_partial": "Explain what remains unclear or incomplete and provide a focused hint.",
    "for_deficient": "Explain the visible problem and provide a focused improvement hint.",
    "for_not_assessable": "Do not assume the criterion failed. State that it cannot be assessed only when that limitation is useful to the user."
  }},
  "source_evidence": "original supporting evidence"
}}


FINAL INTERNAL CHECK:

Before returning the result, verify internally that:

- between four and six question groups are present
- all selected family names are unique
- every family is directly supported by the supplied chunk
- every group initially contains between 15 and 30 questions
- every variant is phrased as a question
- no exact duplicate questions are present
- no near-identical questions are intentionally repeated
- the questions assess an experimental record
- no unsupported requirements have been introduced
- no unsupported indicators have been treated as evidence
- deficient requires visible evidence that the criterion was not met
- insufficient evidence leads to not_assessable
- no authenticity, fabrication, honesty or misconduct judgements are present
- Improvement questions ask what feedback should be given rather than whether
  the entry contains improvement advice
- every answer panel contains exactly three answers for each of the four
  assessment outcomes


GUIDANCE CHUNK:

Do not advise the user to alter a delayed record so that it appears to have
been written contemporaneously.

If delayed recording is explicitly visible, the improvement guidance should
recommend better real-time recording in future.

Do not create a separate requirement to label reconstructed information unless
the supplied chunk explicitly supports that requirement.

Do not select Transparency merely because delayed recording might benefit from
being disclosed.

Select Transparency only when the supplied chunk explicitly concerns
disclosure, corrections, alterations, provenance or audit trails.

For real-time recording criteria, do not ask whether timestamps are present
unless the source chunk explicitly requires timestamps.

Ask only whether the available record contains evidence relevant to when the
information was recorded.

Do not present timestamps as required evidence.

Do not select Missing Information when the chunk does not identify a specific
piece or category of information that should be present.

A recommendation about when recording occurs does not automatically define
particular missing content.

Assessment guidance must describe only whether the source criterion is met.

Do not include requirements derived from the selected question families.

Do not require the notebook entry to contain feedback, improvement advice,
disclosure labels or other information unless the source chunk explicitly
requires it.

{chunk_text}
"""

# BUILD THE OLLAMA REQUEST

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

# Convert the request data into JSON bytes.
payload_bytes = json.dumps(payload).encode("utf-8")


# Create the HTTP request.
request = urllib.request.Request(
    url=OLLAMA_URL,
    data=payload_bytes,
    headers={
        "Content-Type": "application/json"
    },
    method="POST"
)

# SEND THE REQUEST

print(f"Generating assessment questions for {chunk['chunk_id']}...")
print(f"Model: {MODEL}")
print("This may take several minutes.")


try:
    with urllib.request.urlopen(
        request,
        timeout=1800
    ) as response:
        response_bytes = response.read()

except urllib.error.HTTPError as error:
    error_body = error.read().decode(
        "utf-8",
        errors="replace"
    )

    raise RuntimeError(
        f"Ollama returned HTTP error {error.code}:\n"
        f"{error_body}"
    ) from error

except urllib.error.URLError as error:
    raise RuntimeError(
        "Could not connect to Ollama. "
        "Make sure 'ollama serve' is running."
    ) from error


# Convert the Ollama API response into a Python dictionary.
response_text = response_bytes.decode("utf-8")
api_result = json.loads(response_text)


# Check that Ollama returned a message.
if "message" not in api_result:
    raise ValueError(
        "Ollama response does not contain a message field."
    )


# Extract the model's JSON response text.
model_output_text = api_result["message"]["content"]


# Convert the model output into a Python dictionary.
try:
    generated_qas = json.loads(model_output_text)

except json.JSONDecodeError as error:
    print("The model did not return valid JSON.")
    print("Raw model output:")
    print(model_output_text)

    raise ValueError(
        "Unable to decode the model output as JSON."
    ) from error

# VALIDATE THE GENERATED OUTPUT

required_output_fields = [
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
]


# Find missing top-level fields.
missing_output_fields = [
    field
    for field in required_output_fields
    if field not in generated_qas
]

if missing_output_fields:
    raise ValueError(
        "The generated output is missing these fields: "
        f"{missing_output_fields}"
    )


# Check that the provenance fields match the input chunk.
if generated_qas["chunk_id"] != chunk["chunk_id"]:
    raise ValueError(
        "Returned chunk_id does not match the input chunk."
    )

if generated_qas["source_id"] != chunk["source_id"]:
    raise ValueError(
        "Returned source_id does not match the input chunk."
    )

if generated_qas["rubric_category"] != chunk["rubric_category"]:
    raise ValueError(
        "Returned rubric_category does not match the input chunk."
    )

if (
    generated_qas["llm_assessability"]
    != chunk["llm_assessability"]
):
    raise ValueError(
        "Returned llm_assessability does not match the input chunk."
    )

# Check that Partial chunks contain an assessment limitation.
if (
    generated_qas["llm_assessability"] == "Partial"
    and not generated_qas["assessment_limitation"].strip()
):
    generated_qas["assessment_limitation_needs_review"] = True

    print(
        "Warning: Partial chunk has an empty assessment_limitation. "
        "It will be checked by the evaluator model."
    )
else:
    generated_qas["assessment_limitation_needs_review"] = False


# Fully assessable chunks should not contain a limitation.
if (
    generated_qas["llm_assessability"] == "Yes"
    and generated_qas["assessment_limitation"].strip()
):
    raise ValueError(
        "Yes chunks should have an empty assessment_limitation."
    )


# Retrieve the generated question groups.
question_groups = generated_qas["question_groups"]


# Check that exactly six groups were returned.
if not (4 <= len(question_groups) <= 6):
    raise ValueError(
        f"Expected between 4 and 6 question groups, "
        f"but received {len(question_groups)}."
    )


# Collect all family names.
family_names = [
    group["question_family"]
    for group in question_groups
]


# Check that the six family names are unique.
if len(family_names) != len(set(family_names)):
    raise ValueError(
        "Duplicate question families were returned."
    )


# Check that every family contains exactly 30 variants.
for group in question_groups:
    family = group["question_family"]
    variants = group["wording_variants"]

    if not (15 <= len(variants) <= 30):
        raise ValueError(
            f"{family} contains {len(variants)} questions. "
            "Expected between 15 and 30."
        )

# Check that every question family contains the required answer panel.
assessment_states = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]

for group in question_groups:

    family = group["question_family"]
    answer_panel = group["answer_panel"]

    for state in assessment_states:

        answers = answer_panel[state]

        if len(answers) != 3:
            raise ValueError(
                f"{family} contains {len(answers)} "
                f"{state} answers instead of 3."
            )

# REMOVE EXACT DUPLICATE QUESTIONS

# Keep track of questions already encountered.
seen_questions = set()

# Count how many exact duplicates are removed.
duplicates_removed = 0

# Process every question family separately.
for group in question_groups:
    unique_variants = []

    for question in group["wording_variants"]:
        # Normalise the question so differences in capitalisation and
        # surrounding spaces do not prevent duplicate detection.
        normalised_question = question.strip().lower()

        # Skip the question if an identical version has already appeared.
        if normalised_question in seen_questions:
            duplicates_removed += 1
            continue

        # Record the question as seen and keep the original wording.
        seen_questions.add(normalised_question)
        unique_variants.append(question)

    # Replace the original variants with the deduplicated list.
    group["wording_variants"] = unique_variants


# Report how many exact duplicates were removed.
print(f"Exact duplicate questions removed: {duplicates_removed}")

# Count how many unique questions remain after exact deduplication.
unique_question_count = sum(
    len(group["wording_variants"])
    for group in question_groups
)

print(f"Unique questions remaining: {unique_question_count}")

# ADD UNIQUE QUESTION IDS

# The model creates question strings.
# Python adds reliable and sequential IDs afterwards.
question_number = 1

for group in generated_qas["question_groups"]:
    questions_with_ids = []

    for question in group["wording_variants"]:
        question_id = (
            f"{chunk['chunk_id']}_Q"
            f"{question_number:03d}"
        )

        questions_with_ids.append(
            {
                "question_id": question_id,
                "question": question
            }
        )

        question_number += 1

    # Replace the list of strings with a list of question objects.
    group["wording_variants"] = questions_with_ids

# ADD GENERATION METADATA

# Add generation information in Python rather than asking the model
# to generate it.
generated_qas["model"] = MODEL

generated_qas["generation_date"] = date.today().isoformat()

generated_qas["generation_settings"] = {
    "temperature": TEMPERATURE,
    "seed": SEED,
    "num_ctx": NUM_CTX,
    "num_predict": NUM_PREDICT
}

# Store the total number of generated questions.

generated_question_count = sum(
    len(group["wording_variants"])
    for group in question_groups
)

unique_question_count = sum(
    len(group["wording_variants"])
    for group in question_groups
)

generated_qas["generated_question_count"] = generated_question_count
generated_qas["exact_duplicates_removed"] = duplicates_removed
generated_qas["unique_question_count"] = unique_question_count

# SAVE THE OUTPUT

# Make sure the output folder exists.
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Save the final result as formatted JSON.
with OUTPUT_FILE.open(
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        generated_qas,
        file,
        indent=2,
        ensure_ascii=False
    )

# PRINT THE RESULT

print()
print("Generation completed successfully.")
print(f"Chunk: {chunk['chunk_id']}")
print(f"Question families: {len(question_groups)}")
print(f"Total questions: {question_number - 1}")
print(f"Output saved to: {OUTPUT_FILE}")