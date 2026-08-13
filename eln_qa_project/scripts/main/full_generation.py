"""
Name: full_generation.py
Date: 5th August 2026
Author: Leo Arogundade

Description:
"""

import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date, datetime
from pathlib import Path

# Settings

if len(sys.argv) < 2:
    raise ValueError(
        "No input JSON file was supplied.\n"
        "Run the script as:\n"
        "python full_generation.py /path/to/input.json"
    )

MAX_CHUNKS = None
MAX_EXAMPLES_PER_CHUNK = None

INPUT_FILE = Path(sys.argv[1])

RUN_NAME = INPUT_FILE.stem

run_name_parts = RUN_NAME.rsplit("_", 1)

if (
    len(run_name_parts) == 2
    and run_name_parts[1].isdigit()
):
    SOURCE_FOLDER_NAME = run_name_parts[0]
else:
    SOURCE_FOLDER_NAME = RUN_NAME

QA_BASE_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/without_examples"
)

EXAMPLE_BASE_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/with_examples"
)

TRACKING_FOLDER = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/full_set/tracking"
)

QA_OUTPUT_FOLDER = (
    QA_BASE_FOLDER /
    SOURCE_FOLDER_NAME
)

EXAMPLE_OUTPUT_FOLDER = (
    EXAMPLE_BASE_FOLDER /
    SOURCE_FOLDER_NAME
)

PROGRESS_FILE = (
    TRACKING_FOLDER /
    f"{RUN_NAME}_generation_progress.json"
)

ERROR_FILE = (
    TRACKING_FOLDER /
    f"{RUN_NAME}_generation_errors.json"
)

MODEL = "gemma3:12b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

QA_TEMPERATURE = 0.4
EXAMPLE_TEMPERATURE = 0.7
TOP_P = 0.9
REPEAT_PENALTY = 1.1

RANDOM_SEED = 42
NUM_CTX = 16384
QA_NUM_PREDICT = 12000
EXAMPLE_NUM_PREDICT = 1200

QA_TIMEOUT_SECONDS = 1800
EXAMPLE_TIMEOUT_SECONDS = 600
MAX_RETRIES = 5

ASSESSMENT_STATES = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable",
]

ALLOWED_FAMILIES = [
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
    "Interpretability",
]

# Output Schema

QA_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "chunk_id": {"type": "string"},
        "source_id": {"type": "string"},
        "rubric_category": {"type": "string"},
        "llm_assessability": {
            "type": "string",
            "enum": ["Yes", "Partial"],
        },
        "generation_status": {
            "type": "string",
            "enum": ["generated"],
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
                    "question_family": {
                        "type": "string",
                        "enum": ALLOWED_FAMILIES,
                    },
                    "family_purpose": {"type": "string"},
                    "core_family_question": {"type": "string"},
                    "wording_variants": {
                        "type": "array",
                        "minItems": 15,
                        "maxItems": 30,
                        "items": {"type": "string"},
                    },
                    "answer_panel": {
                        "type": "object",
                        "properties": {
                            state: {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "string"},
                            }
                            for state in ASSESSMENT_STATES
                        },
                        "required": ASSESSMENT_STATES,
                        "additionalProperties": False,
                    },
                },
                "required": [
                    "question_family",
                    "family_purpose",
                    "core_family_question",
                    "wording_variants",
                    "answer_panel",
                ],
                "additionalProperties": False,
            },
        },
        "assessment_guidance": {
            "type": "object",
            "properties": {
                state: {"type": "string"}
                for state in ASSESSMENT_STATES
            },
            "required": ASSESSMENT_STATES,
            "additionalProperties": False,
        },
        "assessment_limitation": {"type": "string"},
        "why_it_matters": {"type": "string"},
        "response_guidance": {
            "type": "object",
            "properties": {
                "for_satisfactory": {"type": "string"},
                "for_partial": {"type": "string"},
                "for_deficient": {"type": "string"},
                "for_not_assessable": {"type": "string"},
            },
            "required": [
                "for_satisfactory",
                "for_partial",
                "for_deficient",
                "for_not_assessable",
            ],
            "additionalProperties": False,
        },
        "source_evidence": {"type": "string"},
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
        "source_evidence",
    ],
    "additionalProperties": False,
}

EXAMPLE_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "eln_entry": {"type": "string"},
        "target_answer": {"type": "string"},
    },
    "required": ["eln_entry", "target_answer"],
    "additionalProperties": False,
}

# Helpers

def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def print_header(text):
    line = "=" * 78
    print(f"\n{line}\n{text}\n{line}", flush=True)

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

        # Ensure Python passes the data to the operating system.
        file.flush()

    # Replace the final file only after the JSON write completes.
    temporary_path.replace(path)

def load_json(path, default=None):
    if not path.exists():
        return default

    try:
        with path.open("r", encoding="utf-8") as file:
            file_text = file.read().strip()

        if not file_text:
            return default

        return json.loads(file_text)

    except json.JSONDecodeError:
        return default

def word_count(text):
    return len(text.split())

def add_error(errors, stage, chunk_id, message, question_id=None):
    item = {
        "time": timestamp(),
        "stage": stage,
        "chunk_id": chunk_id,
        "message": str(message),
    }
    if question_id is not None:
        item["question_id"] = question_id
    errors.append(item)
    save_json(ERROR_FILE, errors)

def update_progress(progress, **changes):
    progress.update(changes)
    progress["last_updated"] = timestamp()
    save_json(PROGRESS_FILE, progress)

def call_ollama(
    prompt,
    schema,
    temperature,
    seed,
    timeout_seconds,
    num_predict,
):
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": False,
        "think": False,
        "format": schema,
        "options": {
            "temperature": temperature,
            "top_p": TOP_P,
            "repeat_penalty": REPEAT_PENALTY,
            "seed": seed,
            "num_ctx": NUM_CTX,
            "num_predict": num_predict,
        },
    }

    request = urllib.request.Request(
        url=OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout_seconds,
        ) as response:
            response_data = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama HTTP error {error.code}: {body}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure 'ollama serve' "
            "is running on the compute node."
        ) from error

    if "message" not in response_data:
        raise ValueError(
            "Ollama response does not contain a message field."
        )

    model_text = response_data["message"]["content"]

    try:
        return json.loads(model_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"The model did not return valid JSON. Raw output: {model_text}"
        ) from error

# Q&A Generation

def validate_input_chunk(chunk):
    required_fields = [
        "chunk_id",
        "source_id",
        "rubric_category",
        "core_recommendation",
        "why_it_matters",
        "evidence",
        "llm_assessability",
    ]

    missing = [field for field in required_fields if field not in chunk]
    if missing:
        raise ValueError(f"Missing chunk fields: {missing}")

    if chunk["llm_assessability"] not in ["Yes", "Partial", "No"]:
        raise ValueError(
            "llm_assessability must be Yes, Partial, or No."
        )

def build_qa_prompt(chunk):
    chunk_text = json.dumps(chunk, indent=2, ensure_ascii=False)

    allowed_family_text = "\n".join(
        f"- {family}" for family in ALLOWED_FAMILIES
    )

    return f"""
You are building a supervised training dataset for an AI assistant that
assesses scientific electronic laboratory notebook entries.

You will receive one narrow source-guidance chunk. Convert it into a grounded
assessment framework for that criterion only.

TASK

Create:

1. One concise assessment criterion.
2. One core assessment question.
3. Between four and six distinct and justified question families.
4. Between 15 and 30 meaningfully varied question wordings per family.
5. Exactly three canonical reference answers for each of four assessment
   states in every family.
6. Shared assessment guidance and constructive response guidance.

STRICT GROUNDING

Use only the supplied core_recommendation, why_it_matters and evidence.
Do not broaden the task into general laboratory-notebook quality.
Do not invent requirements that are merely common good practice.

The questions will be applied to an actual ELN entry. They must assess visible
record content rather than ask what the source says.

Do not create source-recall questions such as:

- What does the guidance recommend?
- Why is this practice important?

Instead create assessment questions such as:

- Does the entry provide the information required by this criterion?
- What evidence supports or contradicts the criterion?
- What relevant information is unclear or missing?
- What focused feedback should be given?

QUESTION FAMILY SELECTION

Choose only four to six families directly supported by the narrow criterion.
Do not force six families. Each selected family must assess a meaningfully
different dimension of the same criterion.

Allowed families:

{allowed_family_text}

Family names must be unique.

Do not select Missing Information unless the source identifies information or
a category of information that should be present.
Do not select Transparency unless the source concerns disclosure, corrections,
provenance, alterations or audit trails.
Do not select Procedure unless the source concerns recording or performing a
procedure.
Do not introduce timestamps, signatures, identifiers, units, raw data, version
history or other requirements unless the source supports them.

SPECIAL RULE FOR CONTEMPORANEOUS-RECORDING CRITERIA

If the supplied criterion concerns whether the notebook was completed
during experimental work rather than written up later:

- Do not select Chronology merely because experimental events can be
  placed in chronological order.
- Chronological ordering of experimental events does not establish
  when the notebook entry itself was written.
- Do not treat experiment timestamps as proof that the notebook text
  was entered at those times.
- Prefer families such as Evidence, Uncertainty, Evaluation and
  Improvement when they are directly justified by the source.
- Select another family only when it assesses a genuinely different
  aspect of when the record itself was created.

Chronology should be selected only when the source criterion explicitly
requires the notebook or experimental record to be presented in
chronological order.

VISIBLE-EVIDENCE RULE

The final assistant only sees the supplied ELN record. Do not assume it knows
hidden behaviour, author intention, honesty, where notes were first written,
or whether an experiment was actually conducted as described.

Absence of evidence is not positive evidence of failure.

ASSESSMENT STATES

The meanings below must remain identical in every question family:

satisfactory:
Clear visible evidence supports that the source criterion was met.

partially_satisfactory:
Some genuine evidence supports the criterion, but it is incomplete, ambiguous
or only partially meets the criterion.

 deficient:
Positive visible evidence shows that the source criterion was not met.
Do not use deficient merely because relevant information is absent.

not_assessable:
The available record does not contain enough evidence to determine whether the
criterion was met. Do not treat this as a weaker form of deficient.

Therefore:

positive evidence criterion met -> satisfactory
some genuine but incomplete support -> partially_satisfactory
positive evidence criterion failed -> deficient
insufficient evidence either way -> not_assessable

QUESTION-FAMILY PURPOSES

Evidence asks what visible evidence supports or contradicts the criterion.
Uncertainty asks whether a reliable assessment can be made.
Evaluation asks for an overall criterion-specific judgement.
Improvement asks what focused feedback should be given to the author.
Missing Information asks for source-supported information that is absent.
Other selected families must remain directly grounded in this source criterion.

IMPROVEMENT RULE

Improvement questions must ask what advice the AI should provide. They must not
ask whether the notebook itself contains advice. Advice must stay within the
source criterion and must not invent software, reminders, checklists or workflow
systems unless the source supports them.

WORDING VARIATION

Each family must contain 15 to 30 genuine variants. Vary sentence structure,
vocabulary, directness, formality, open/closed forms and evidence/uncertainty
framing. Do not merely replace one or two words. Every variant must be a
question and must not assume a specific fictional entry.

ANSWER PANELS

For every family, create exactly three concise answers for each state:

- satisfactory
- partially_satisfactory
- deficient
- not_assessable

These are generic reference answers shared by all question variants in that
family. Do not invent details from a fictional ELN entry.

The family wording must not change the meaning of the states.
Deficient must always require positive visible evidence of failure.
Not assessable must always mean insufficient evidence.

ASSESSABILITY

If llm_assessability is Yes:
- assessment_limitation must be an empty string.

If llm_assessability is Partial:
- assessment_limitation must be non-empty and explain precisely what cannot
  always be determined from the visible record.
- questions should permit uncertainty where appropriate.

RESPONSE GUIDANCE

for_satisfactory:
Do not raise the criterion as a problem; optionally acknowledge it as a strength.

for_partial:
Explain what remains incomplete or unclear and give one focused hint.

for_deficient:
Explain the visible failure and give one focused improvement hint.

for_not_assessable:
Do not assume failure. Explain the limitation only when useful.

PRESERVE EXACTLY

Copy these input values exactly into the output:

- chunk_id
- source_id
- rubric_category
- llm_assessability
- evidence into source_evidence

Use core_recommendation as the main basis of assessment_criterion.
Use why_it_matters as the basis of the significance statement.

FINAL CHECK BEFORE RETURNING

Confirm internally that:

- there are four to six unique families;
- every family is directly justified by the source;
- every family contains 15 to 30 question variants;
- every variant is a genuine question;
- every answer panel has exactly three answers per state;
- satisfactory requires positive support;
- deficient requires positive evidence of failure;
- insufficient evidence produces not_assessable;
- no unsupported laboratory-notebook requirements were introduced;
- no authenticity, misconduct or honesty judgement was introduced;
- Partial has a non-empty limitation and Yes has an empty limitation.

Return JSON only.

GUIDANCE CHUNK

{chunk_text}
"""

def validate_generated_qas(generated_qas, chunk):
    required_fields = [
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
        "source_evidence",
    ]

    missing = [
        field for field in required_fields
        if field not in generated_qas
    ]
    if missing:
        raise ValueError(f"Generated Q&As are missing fields: {missing}")

    for field in [
        "chunk_id",
        "source_id",
        "rubric_category",
        "llm_assessability",
    ]:
        if generated_qas[field] != chunk[field]:
            raise ValueError(
                f"Returned {field} does not match the input chunk."
            )

    limitation = generated_qas["assessment_limitation"].strip()

    if chunk["llm_assessability"] == "Partial" and not limitation:
        raise ValueError(
            "Partial chunk returned an empty assessment_limitation."
        )

    if chunk["llm_assessability"] == "Yes" and limitation:
        raise ValueError(
            "Yes chunk returned a non-empty assessment_limitation."
        )

    groups = generated_qas["question_groups"]
    if not 4 <= len(groups) <= 6:
        raise ValueError(
            f"Expected 4 to 6 question groups; received {len(groups)}."
        )

    family_names = [group["question_family"] for group in groups]
    if len(family_names) != len(set(family_names)):
        raise ValueError("Duplicate question families were returned.")

    for group in groups:
        family = group["question_family"]
        variants = group["wording_variants"]

        if not 15 <= len(variants) <= 30:
            raise ValueError(
                f"{family} contains {len(variants)} variants; "
                "expected 15 to 30."
            )

        for state in ASSESSMENT_STATES:
            answers = group["answer_panel"].get(state, [])
            if len(answers) != 3:
                raise ValueError(
                    f"{family} contains {len(answers)} {state} "
                    "answers instead of 3."
                )

def clean_and_number_questions(generated_qas, chunk):
    seen = set()
    duplicates_removed = 0
    question_number = 1

    for group in generated_qas["question_groups"]:
        cleaned = []

        for question in group["wording_variants"]:
            question = question.strip()
            normalised = " ".join(question.lower().split())

            if normalised in seen:
                duplicates_removed += 1
                continue

            seen.add(normalised)
            cleaned.append(
                {
                    "question_id": (
                        f"{chunk['chunk_id']}_Q{question_number:03d}"
                    ),
                    "question": question,
                }
            )
            question_number += 1

        group["wording_variants"] = cleaned

    generated_qas["model"] = MODEL
    generated_qas["generation_date"] = date.today().isoformat()
    generated_qas["generation_settings"] = {
        "temperature": QA_TEMPERATURE,
        "seed": RANDOM_SEED,
        "num_ctx": NUM_CTX,
        "num_predict": QA_NUM_PREDICT,
    }
    generated_qas["exact_duplicates_removed"] = duplicates_removed
    generated_qas["unique_question_count"] = question_number - 1
    generated_qas["generated_question_count"] = question_number - 1

    return generated_qas

def generate_qas_for_chunk(chunk, chunk_index, eligible_total):
    
    chunk_id = chunk["chunk_id"]

    chunk_folder = (
        QA_OUTPUT_FOLDER /
        chunk_id
    )

    chunk_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        chunk_folder /
        f"{chunk_id}_QAs_gemma3_v4.json"
    )

    if output_file.exists():
        print(
            f"[{timestamp()}] Q&A file already exists. Loading: "
            f"{output_file}",
            flush=True,
        )
        return load_json(output_file)

    print_header(
        f"STAGE 1: Q&A GENERATION\n"
        f"Eligible chunk {chunk_index}/{eligible_total}: {chunk_id}\n"
        f"{chunk.get('chunk_title', '')}"
    )

    prompt = build_qa_prompt(chunk)
    retry_feedback = ""

    for attempt in range(1, MAX_RETRIES + 1):
        attempt_prompt = prompt
        if retry_feedback:
            attempt_prompt += (
                "\n\nYour previous response was rejected because:\n"
                f"{retry_feedback}\n"
                "Correct this problem and return a complete new JSON object."
            )

        print(
            f"[{timestamp()}] Generating Q&As for {chunk_id}; "
            f"attempt {attempt}/{MAX_RETRIES}...",
            flush=True,
        )

        try:
            generated = call_ollama(
                prompt=attempt_prompt,
                schema=QA_OUTPUT_SCHEMA,
                temperature=QA_TEMPERATURE,
                seed=RANDOM_SEED + (chunk_index * 100) + attempt,
                timeout_seconds=QA_TIMEOUT_SECONDS,
                num_predict=QA_NUM_PREDICT,
            )

            validate_generated_qas(generated, chunk)
            generated = clean_and_number_questions(generated, chunk)
            save_json(output_file, generated)

            print(
                f"[{timestamp()}] Q&A generation complete for {chunk_id}.\n"
                f"Families: {len(generated['question_groups'])}\n"
                f"Questions: {generated['unique_question_count']}\n"
                f"Saved to: {output_file}",
                flush=True,
            )
            return generated

        except (RuntimeError, ValueError, KeyError) as error:
            retry_feedback = str(error)
            print(
                f"[{timestamp()}] Q&A attempt {attempt} failed: {error}",
                flush=True,
            )
            time.sleep(2)

    raise RuntimeError(
        f"Could not generate valid Q&As for {chunk_id} after "
        f"{MAX_RETRIES} attempts."
    )

# Example Generation

def create_state_plan(question_groups):
    state_plan = {}

    for family_number, group in enumerate(question_groups):
        for question_number, question_item in enumerate(
            group["wording_variants"]
        ):
            state_index = (
                question_number + family_number
            ) % len(ASSESSMENT_STATES)

            state_plan[question_item["question_id"]] = (
                ASSESSMENT_STATES[state_index]
            )

    return state_plan

def build_example_prompt(
    qa_data,
    question_family,
    family_purpose,
    question,
    assessment_state,
):
    state_guidance = qa_data["assessment_guidance"][assessment_state]

    criterion_text = qa_data["assessment_criterion"].lower()
    source_text = qa_data["source_evidence"].lower()

    # Detect whether this chunk is specifically about contemporaneous
    # or real-time recording.
    is_recording_time_criterion = any(
        phrase in criterion_text or phrase in source_text
        for phrase in [
            "during experimental work",
            "during the experiment",
            "written up later",
            "real-time recording",
            "contemporaneous",
            "as experiments are performed",
            "recorded as",
        ]
    )

    recording_time_rules = ""

    if is_recording_time_criterion:
        recording_time_rules = """
SPECIAL RULE FOR CONTEMPORANEOUS-RECORDING CRITERIA

This criterion concerns WHEN the notebook record itself was written.

Do not confuse:

- the time an experimental event occurred; and
- the time the notebook text was entered.

For example:

"10:00 reaction started, 10:15 colour changed"

does not by itself prove that those notes were entered at 10:00 and 10:15.
The whole entry could have been reconstructed later.

For this type of criterion:

SATISFACTORY
must contain visible evidence that the notebook text itself was entered
during the experimental work.

Suitable evidence may include:

- system-generated creation or edit times during the experiment;
- separate entries saved during the experimental run;
- explicit statements that an observation was entered immediately;
- visible audit history showing additions during the experiment.

Do not use ordinary event timestamps alone as proof.

PARTIALLY SATISFACTORY
must contain some genuine evidence of contemporaneous entry, but leave
a real ambiguity about part of the record.

For example:

- some sections have visible creation times but others do not;
- part of the entry was created during the experiment while the timing
  of another section is unknown.

DEFICIENT
must contain positive visible evidence that the notebook entry was created
after the experimental work.

Suitable evidence may include:

- "Entered the following morning from memory."
- "Copied into the ELN after the laboratory session."
- "Results reconstructed from instrument files two days later."
- visible edit history showing creation after the experiment.

Future planning, reflective language, uncertainty, troubleshooting,
corrections or chronological ordering do NOT by themselves prove delayed
recording.

NOT ASSESSABLE
must contain insufficient evidence to determine when the notebook text was
written.

The entry may contain experiment dates, event times, observations and
procedural steps, but must not contain evidence proving either
contemporaneous or retrospective creation.
"""

    return f"""
Create one realistic but fictional electronic laboratory notebook entry
and one scenario-specific target answer.

The output will be used as supervised training data for a model that
assesses scientific laboratory notebook entries.

ASSESSMENT CRITERION

{qa_data["assessment_criterion"]}

QUESTION FAMILY

{question_family}

PURPOSE OF THE QUESTION

{family_purpose}

QUESTION TO ANSWER

{question}

REQUIRED ASSESSMENT STATE

{assessment_state}

ASSESSMENT-STATE GUIDANCE

{state_guidance}

SOURCE GUIDANCE

{qa_data["source_evidence"]}


CORE GENERATION RULE

Generate an ELN entry that makes the required assessment state appropriate
for THIS specific assessment criterion.

Do not assume that every chunk concerns recording time.

The generated example must reflect the actual criterion above, such as:

- presence or absence of required information;
- completeness;
- chronology;
- hypothesis quality;
- analysis;
- conclusions;
- reproducibility;
- traceability;
- authorship;
- clarity;
- interpretation;
- or another criterion supported by the source.

Do not introduce unrelated laboratory-notebook requirements.


GENERAL STATE REQUIREMENTS

SATISFACTORY

Generate clear visible evidence that the assessment criterion is met.

The target answer must explain which visible evidence supports that conclusion.


PARTIALLY SATISFACTORY

Generate an entry where the criterion is genuinely only partly met.

There must be some positive evidence supporting the criterion, but something
relevant must remain incomplete, unclear, ambiguous or only partially fulfilled.

Do not create artificial uncertainty that is unrelated to the criterion.


DEFICIENT

Generate clear positive visible evidence that the criterion is not met.

Do not classify an entry as deficient merely because evidence is absent.

The entry itself must contain evidence of the relevant problem.


NOT ASSESSABLE

Generate an entry where there is not enough visible information to determine
whether the criterion is met.

Do not treat missing evidence as proof of failure.

The target answer must explain why a reliable judgement cannot be made.


{recording_time_rules}


QUESTION-FAMILY RULE

The target answer must perform the function requested by the question family.

Examples:

Evidence:
identify the visible evidence that supports or contradicts the criterion.

Uncertainty:
explain whether the criterion can be reliably assessed from the available entry.

Evaluation:
give an overall judgement about whether the criterion is met.

Missing Information:
identify criterion-relevant information that is missing or unclear.

Improvement:
give focused advice about how the author could better meet the criterion.

Chronology:
assess chronological organisation only when chronology is actually the source
criterion.

Traceability:
assess whether the relevant information supports traceability.

Reproducibility:
assess whether the entry contains enough criterion-relevant detail to support
reproduction.

Other families:
answer according to the supplied family purpose and criterion.


ELN ENTRY REQUIREMENTS

1. Generate one believable fictional ELN entry.

2. Make the entry appropriate for the supplied criterion and required state.

3. Use varied scientific contexts, for example:

   - chemistry;
   - spectroscopy;
   - chromatography;
   - microscopy;
   - electrochemistry;
   - materials testing;
   - computational modelling;
   - sample preparation;
   - instrument calibration;
   - synthesis;
   - physical measurements.

4. Vary the structure of entries. They may be:

   - short narrative notes;
   - bullet-style records;
   - sequential observations;
   - instrument logs;
   - table-like data notes;
   - computational run notes;
   - short method-and-result entries.

5. Do not repeatedly begin entries with the same wording, date, time,
   sample name or experimental structure.

6. Do not repeatedly use:

   - "Initial setup complete";
   - "Sample 001";
   - "2024-03-15 14:23";
   - "Conducted baseline measurement".

7. Do not mention the assessment-state label inside the ELN entry.

8. Do not make the scenario obviously artificial just to force the label.

9. Keep the ELN entry between 20 and 120 words.


TARGET ANSWER REQUIREMENTS

1. Directly answer the supplied question.

2. Match the required assessment state.

3. Refer only to evidence visible in the generated ELN entry.

4. Do not invent facts, events, edits, timestamps or missing information.

5. Discuss only the supplied assessment criterion.

6. Do not criticise unrelated notebook features.

7. For Improvement questions, provide actual criterion-specific feedback
   rather than merely restating the assessment.

8. For not_assessable, explain why the available entry is insufficient
   rather than treating the criterion as failed.

9. Keep the target answer between 10 and 70 words.


OUTPUT FORMAT

Return exactly this JSON structure:

{{
    "eln_entry": "The fictional ELN entry.",
    "target_answer": "The scenario-specific answer."
}}

Return JSON only.
"""

def validate_generated_example(generated):
    if not isinstance(generated, dict):
        return False, "The response is not a JSON object."

    if "eln_entry" not in generated:
        return False, "eln_entry is missing."

    if "target_answer" not in generated:
        return False, "target_answer is missing."

    eln_entry = generated["eln_entry"].strip()
    target_answer = generated["target_answer"].strip()

    if not eln_entry:
        return False, "eln_entry is empty."

    if not target_answer:
        return False, "target_answer is empty."

    eln_words = word_count(eln_entry)
    answer_words = word_count(target_answer)

    if not 20 <= eln_words <= 120:
        return (
            False,
            f"ELN entry has {eln_words} words; expected 20 to 120.",
        )

    if not 10 <= answer_words <= 70:
        return (
            False,
            f"Target answer has {answer_words} words; expected 10 to 70.",
        )

    if eln_entry == target_answer:
        return False, "ELN entry and target answer are identical."

    return True, ""

def generate_examples_for_chunk(qa_data,chunk_index,eligible_total,progress):

    chunk_id = qa_data["chunk_id"]

    chunk_folder = (
        EXAMPLE_OUTPUT_FOLDER /
        chunk_id
    )

    chunk_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        chunk_folder /
        f"{chunk_id}_QAs_gemma3_v4_with_examples.json"
    )

    generated_examples = load_json(output_file, default=[])
    if not isinstance(generated_examples, list):
        raise ValueError(
            f"Existing example file is not a list: {output_file}"
        )

    completed_question_ids = {
        item["question_id"] for item in generated_examples
    }

    state_plan = create_state_plan(qa_data["question_groups"])

    all_questions = []
    for group in qa_data["question_groups"]:
        for question_item in group["wording_variants"]:
            all_questions.append(
                (
                    group["question_family"],
                    group["family_purpose"],
                    question_item,
                )
            )

    if MAX_EXAMPLES_PER_CHUNK is not None:
        all_questions = all_questions[:MAX_EXAMPLES_PER_CHUNK]

    total_questions = len(all_questions)

    print_header(
        f"STAGE 2: EXAMPLE GENERATION\n"
        f"Eligible chunk {chunk_index}/{eligible_total}: {chunk_id}\n"
        f"Already complete: {len(completed_question_ids)}/{total_questions}"
    )

    print(
        "Planned assessment-state counts:",
        dict(Counter(
            state_plan[item[2]["question_id"]]
            for item in all_questions
        )),
        flush=True,
    )

    for question_position, (
        question_family,
        family_purpose,
        question_item,
    ) in enumerate(all_questions, start=1):

        question_id = question_item["question_id"]
        question = question_item["question"]

        if question_id in completed_question_ids:
            print(
                f"[{timestamp()}] [{chunk_id}] Example "
                f"{question_position}/{total_questions}: "
                f"{question_id} already completed; skipping.",
                flush=True,
            )
            continue

        assessment_state = state_plan[question_id]

        update_progress(
            progress,
            stage="example_generation",
            current_chunk=chunk_id,
            current_chunk_number=chunk_index,
            eligible_chunk_total=eligible_total,
            current_question=question_id,
            current_question_number=question_position,
            current_question_total=total_questions,
            current_assessment_state=assessment_state,
        )

        print(
            f"[{timestamp()}] [{chunk_id}] Generating example "
            f"{question_position}/{total_questions} | "
            f"{question_id} | {question_family} | "
            f"{assessment_state}",
            flush=True,
        )

        prompt = build_example_prompt(
            qa_data=qa_data,
            question_family=question_family,
            family_purpose=family_purpose,
            question=question,
            assessment_state=assessment_state,
        )

        accepted = None
        retry_feedback = ""

        for attempt in range(1, MAX_RETRIES + 1):
            attempt_prompt = prompt
            if retry_feedback:
                attempt_prompt += (
                    "\n\nYour previous response was rejected because:\n"
                    f"{retry_feedback}\n"
                    "Correct the problem and return a complete new JSON object."
                )

            try:
                generated = call_ollama(
                    prompt=attempt_prompt,
                    schema=EXAMPLE_OUTPUT_SCHEMA,
                    temperature=EXAMPLE_TEMPERATURE,
                    seed=(
                        RANDOM_SEED
                        + (chunk_index * 10000)
                        + (question_position * 10)
                        + attempt
                    ),
                    timeout_seconds=EXAMPLE_TIMEOUT_SECONDS,
                    num_predict=EXAMPLE_NUM_PREDICT,
                )

                valid, reason = validate_generated_example(generated)
                if valid:
                    accepted = generated
                    break

                retry_feedback = reason
                print(
                    f"[{timestamp()}] Validation failed for "
                    f"{question_id}, attempt {attempt}: {reason}",
                    flush=True,
                )

            except (RuntimeError, ValueError, KeyError) as error:
                retry_feedback = str(error)
                print(
                    f"[{timestamp()}] Generation failed for "
                    f"{question_id}, attempt {attempt}: {error}",
                    flush=True,
                )

            time.sleep(1)

        if accepted is None:
            raise RuntimeError(
                f"Could not generate a valid example for {question_id} "
                f"after {MAX_RETRIES} attempts."
            )

        example_number = len(generated_examples) + 1
        example_id = f"{chunk_id}_EX{example_number:03d}"

        # Retrieve the relevant answer panel for traceability.
        matching_group = next(
            group for group in qa_data["question_groups"]
            if group["question_family"] == question_family
        )
        state_answer_panel = matching_group[
            "answer_panel"
        ][assessment_state]

        example = {
            "example_id": example_id,
            "scenario_id": example_id,
            "chunk_id": chunk_id,
            "source_id": qa_data["source_id"],
            "question_id": question_id,
            "question_family": question_family,
            "family_purpose": family_purpose,
            "assessment_state": assessment_state,
            "eln_entry": accepted["eln_entry"].strip(),
            "question": question,
            "state_answer_panel": state_answer_panel,
            "target_answer": accepted["target_answer"].strip(),
            "generator_model": MODEL,
        }

        generated_examples.append(example)
        completed_question_ids.add(question_id)
        save_json(output_file, generated_examples)

        print(
            f"[{timestamp()}] Saved example {example_number}/"
            f"{total_questions} for {chunk_id}.",
            flush=True,
        )

    example_ids = [item["example_id"] for item in generated_examples]
    question_ids = [item["question_id"] for item in generated_examples]

    if len(example_ids) != len(set(example_ids)):
        raise ValueError(f"Duplicate example IDs found in {output_file}.")

    if len(question_ids) != len(set(question_ids)):
        raise ValueError(f"Duplicate question IDs found in {output_file}.")

    state_counts = Counter(
        item["assessment_state"] for item in generated_examples
    )

    print(
        f"[{timestamp()}] Example generation complete for {chunk_id}.\n"
        f"Examples: {len(generated_examples)}\n"
        f"State counts: {dict(state_counts)}\n"
        f"Saved to: {output_file}",
        flush=True,
    )

    return generated_examples

# Main Pipeline

def main():
    print_header(f"Q&A AND ELN EXAMPLE GENERATION PIPELINE: {RUN_NAME}")
    print(f"Run name: {RUN_NAME}", flush=True)

    print(f"Input file: {INPUT_FILE}", flush=True)
    print(f"Q&A output folder: {QA_OUTPUT_FOLDER}", flush=True)
    print(f"Example output folder: {EXAMPLE_OUTPUT_FOLDER}", flush=True)
    print(f"Model: {MODEL}", flush=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    chunks = load_json(INPUT_FILE)
    if not isinstance(chunks, list):
        raise ValueError("The input JSON must contain a list of chunks.")

    for chunk in chunks:
        validate_input_chunk(chunk)

    original_chunk_total = len(chunks)

    if MAX_CHUNKS is not None:
        chunks = chunks[:MAX_CHUNKS]

    eligible_chunks = [
        chunk for chunk in chunks
        if chunk["llm_assessability"] in ["Yes", "Partial"]
    ]

    skipped_chunks = [
        chunk for chunk in chunks
        if chunk["llm_assessability"] == "No"
    ]

    eligible_total = len(eligible_chunks)

    QA_OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
    )

    EXAMPLE_OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    TRACKING_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    progress = load_json(PROGRESS_FILE, default={})
    errors = load_json(ERROR_FILE, default=[])

    update_progress(
        progress,
        status="running",
        stage="starting",
        model=MODEL,
        input_file=str(INPUT_FILE),
        original_chunk_total=original_chunk_total,
        chunks_in_current_run=len(chunks),
        eligible_chunk_total=eligible_total,
        skipped_no_count=len(skipped_chunks),
        started_at=progress.get("started_at", timestamp()),
    )

    print(
        f"\nChunks in source file: {original_chunk_total}\n"
        f"Eligible Yes/Partial chunks: {eligible_total}\n"
        f"Skipped No chunks: {len(skipped_chunks)}",
        flush=True,
    )

    if skipped_chunks:
        print("\nSkipped chunks:", flush=True)
        for chunk in skipped_chunks:
            print(
                f"- {chunk['chunk_id']}: {chunk.get('chunk_title', '')}",
                flush=True,
            )

    completed_chunks = []
    failed_chunks = []

    for chunk_index, chunk in enumerate(eligible_chunks, start=1):
        chunk_id = chunk["chunk_id"]

        update_progress(
            progress,
            stage="qa_generation",
            current_chunk=chunk_id,
            current_chunk_number=chunk_index,
            eligible_chunk_total=eligible_total,
            completed_chunks=completed_chunks,
            failed_chunks=failed_chunks,
        )

        try:
            qa_data = generate_qas_for_chunk(
                chunk=chunk,
                chunk_index=chunk_index,
                eligible_total=eligible_total,
            )

            update_progress(
                progress,
                stage="example_generation",
                current_chunk=chunk_id,
            )

            generate_examples_for_chunk(
                qa_data=qa_data,
                chunk_index=chunk_index,
                eligible_total=eligible_total,
                progress=progress,
            )

            completed_chunks.append(chunk_id)

            update_progress(
                progress,
                stage="chunk_complete",
                current_chunk=chunk_id,
                completed_chunks=completed_chunks,
                failed_chunks=failed_chunks,
            )

            print_header(
                f"CHUNK COMPLETE: {chunk_id}\n"
                f"Overall eligible progress: "
                f"{len(completed_chunks)}/{eligible_total}"
            )

        except Exception as error:
            failed_chunks.append(chunk_id)
            add_error(
                errors=errors,
                stage=progress.get("stage", "unknown"),
                chunk_id=chunk_id,
                message=error,
                question_id=progress.get("current_question"),
            )

            update_progress(
                progress,
                status="running_with_errors",
                current_chunk=chunk_id,
                completed_chunks=completed_chunks,
                failed_chunks=failed_chunks,
                last_error=str(error),
            )

            print_header(
                f"CHUNK FAILED: {chunk_id}\n"
                f"Error: {error}\n"
                "The error was logged. The pipeline will continue."
            )

    final_status = "completed" if not failed_chunks else "completed_with_errors"

    update_progress(
        progress,
        status=final_status,
        stage="finished",
        current_chunk=None,
        current_question=None,
        completed_chunks=completed_chunks,
        failed_chunks=failed_chunks,
        completed_at=timestamp(),
    )

    print_header("PIPELINE FINISHED")
    print(f"Status: {final_status}", flush=True)
    print(
        f"Completed eligible chunks: {len(completed_chunks)}/"
        f"{eligible_total}",
        flush=True,
    )
    print(f"Failed chunks: {len(failed_chunks)}", flush=True)
    print(f"Progress file: {PROGRESS_FILE}", flush=True)
    print(f"Error file: {ERROR_FILE}", flush=True)

    if failed_chunks:
        print("Failed chunk IDs:", failed_chunks, flush=True)

if __name__ == "__main__":
    main()