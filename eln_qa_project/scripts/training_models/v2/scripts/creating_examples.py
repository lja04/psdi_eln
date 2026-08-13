"""
Name: generate_aber_001_examples.py
Date: 3rd August 2026
Author: Leo Arogundade
Description:
Uses Qwen3:8B through Ollama to generate one grounded artificial
ELN example and one scenario-specific target answer for every
question in the cleaned ABER_001 Q&A file.
"""

import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path


# -----------------------------
# SETTINGS
# -----------------------------

INPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/gemma3:12b/ABER_001_QAs_gemma3_v4.json"
)

OUTPUT_FILE = Path(
    "/home/la3g22/psdi_eln/eln_qa_project/qas/gemma3:12b/ABER_001_QAs_gemma3_v4_examples_v2.json"
)

MODEL = "gemma3:12b"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

TEMPERATURE = 0.7
RANDOM_SEED = 42
TIMEOUT_SECONDS = 600
MAX_RETRIES = 5


ASSESSMENT_STATES = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]


# -----------------------------
# REQUIRED MODEL OUTPUT
# -----------------------------

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "eln_entry": {
            "type": "string"
        },
        "target_answer": {
            "type": "string"
        }
    },
    "required": [
        "eln_entry",
        "target_answer"
    ]
}


# -----------------------------
# LOAD THE CLEANED Q&A FILE
# -----------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file was not found: {INPUT_FILE}"
    )

with INPUT_FILE.open("r", encoding="utf-8") as file:
    qa_data = json.load(file)


# -----------------------------
# ASSIGN BALANCED STATES
# -----------------------------

def create_state_plan(question_groups):
    """
    Assign one state to every question.

    The states rotate between questions and families so the final
    dataset contains 15 examples for each assessment state.
    """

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


state_plan = create_state_plan(
    qa_data["question_groups"]
)

print("Planned state counts:")
print(dict(Counter(state_plan.values())))


# -----------------------------
# BUILD THE GENERATION PROMPT
# -----------------------------

# -----------------------------
# BUILD THE GENERATION PROMPT
# -----------------------------

def build_prompt(
    question_family,
    family_purpose,
    question,
    assessment_state,
    state_answer_panel
):
    state_guidance = qa_data[
        "assessment_guidance"
    ][assessment_state]

    panel_text = "\n".join(
        f"- {answer}"
        for answer in state_answer_panel
    )

    return f"""
Create one realistic but fictional electronic laboratory notebook
entry and one scenario-specific answer.

The ELN entry will be used as training data for a model that assesses
the quality of laboratory notebook records.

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

DEFINITION OF THE REQUIRED STATE

{state_guidance}

SOURCE GUIDANCE

{qa_data["source_evidence"]}


IMPORTANT DISTINCTION

The time at which an experimental event occurred is not necessarily
the same as the time at which the notebook entry was written.

For example, an entry containing:

"10:00 reaction started, 10:15 colour changed"

could still have been reconstructed after the experiment.

Do not treat ordinary experiment times or a date at the beginning of
an entry as automatic proof of contemporaneous recording.


STATE REQUIREMENTS

SATISFACTORY

The ELN entry must contain clear visible evidence that the record
itself was created during the experimental work.

Suitable evidence may include:

- sequential notes entered as events occurred;
- immediate corrections or updates;
- a visible edit history or automatic creation times;
- observations followed by immediate decisions or troubleshooting;
- clearly identified additions made during the experiment.

Do not rely only on a single date or experiment start time.


PARTIALLY SATISFACTORY

The ELN entry must contain some relevant evidence suggesting that at
least part of the record was created during the experiment, but the
evidence must remain genuinely incomplete or ambiguous.

For example:

- some observations have clear entry times, but others do not;
- part of the record was entered during the experiment, while the
  timing of a later section is unclear;
- an immediate observation is visible, but it is unclear when the
  summary or interpretation was added.

The uncertainty must concern when the record was written. It must not
be based only on missing scientific detail.


DEFICIENT

The ELN entry must contain clear positive evidence that the record was
written after the experimental work.

Suitable evidence may include:

- a statement that the notes were added later;
- information reconstructed from memory;
- results copied from loose notes after the session;
- an entry created the next day;
- results compiled retrospectively;
- an edit history showing that the entry was created after the
  experiment.

The entry may still contain experiment dates or times. Those times do
not prove that the notebook entry itself was written contemporaneously.


NOT ASSESSABLE

The ELN entry must not contain enough evidence to determine whether it
was written during or after the experimental work.

The entry may contain:

- experimental observations;
- measurements;
- procedural steps;
- an experiment date;
- times associated with experimental events.

However, it must not contain:

- a visible entry creation time;
- a clear edit history;
- a statement that notes were entered during the experiment;
- a statement that notes were added later;
- any other evidence proving either contemporaneous or retrospective
  recording.


ELN ENTRY REQUIREMENTS

1. Generate one believable ELN entry that clearly follows the required
   assessment state.

2. Use varied scientific contexts. Examples include chemistry,
   spectroscopy, chromatography, microscopy, materials testing,
   electronics, computational experiments, sample preparation or
   instrument calibration.

3. Vary the structure of the entry. It may be:

   - a short narrative;
   - bullet-style notes;
   - a sequence of observations;
   - an instrument log;
   - a table-like record;
   - a computational run note.

4. Do not repeatedly begin entries with phrases such as:

   - "Initial setup complete";
   - "Sample 001 loaded";
   - "2024-03-15 14:23";
   - "Conducted baseline measurement".

5. Do not use the same date, time, sample name or experiment structure
   repeatedly.

6. Do not mention the required assessment-state label inside the ELN
   entry.

7. Keep the entry realistic rather than deliberately exaggerated.

8. Keep the ELN entry between 20 and 120 words.


TARGET ANSWER REQUIREMENTS

1. Directly answer the supplied question.

2. Give the conclusion required by the assessment state.

3. Refer only to evidence that is visibly present in the generated ELN
   entry.

4. Do not invent timestamps, edits, statements or events that are not
   present in the entry.

5. Discuss only whether the record was written contemporaneously.

6. Do not criticise unrelated issues such as:

   - missing equipment models;
   - missing reagent concentrations;
   - weak scientific conclusions;
   - lack of reproducibility details;
   - missing troubleshooting details;

   unless those details directly provide evidence about recording time.

7. For not_assessable examples, clearly explain that the available
   entry does not reveal when it was written.

8. Keep the target answer between 10 and 70 words.


OUTPUT FORMAT

Return a JSON object containing exactly:

{{
    "eln_entry": "The fictional ELN entry.",
    "target_answer": "The scenario-specific answer."
}}

Return JSON only. Do not include markdown or additional explanation.
"""


# -----------------------------
# CALL OLLAMA
# -----------------------------

def call_ollama(prompt, seed):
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
        "format": OUTPUT_SCHEMA,
        "options": {
        "temperature": TEMPERATURE,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "seed": seed
        }
    }

    request = urllib.request.Request(
        url=OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=TIMEOUT_SECONDS
    ) as response:
        response_data = json.loads(
            response.read().decode("utf-8")
        )

    if "message" not in response_data:
        raise ValueError(
            "Ollama response does not contain a message."
        )

    model_text = response_data[
        "message"
    ]["content"]

    

    return json.loads(model_text)


# -----------------------------
# VALIDATE GENERATED OUTPUT
# -----------------------------

def word_count(text):
    return len(text.split())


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

    eln_length = word_count(eln_entry)
    answer_length = word_count(target_answer)

    if not 20 <= eln_length <= 120:
        return (
            False,
            f"ELN entry contains {eln_length} words. "
            "It must contain between 20 and 120 words."
        )

    if not 10 <= answer_length <= 70:
        return (
            False,
            f"Target answer contains {answer_length} words. "
            "It must contain between 10 and 70 words."
        )

    if eln_entry == target_answer:
        return False, "The ELN entry and target answer are identical."

    return True, ""


# -----------------------------
# LOAD EXISTING PROGRESS
# -----------------------------

if OUTPUT_FILE.exists():

    with OUTPUT_FILE.open("r", encoding="utf-8") as file:
        generated_examples = json.load(file)

    print(
        f"Resuming with {len(generated_examples)} "
        "completed examples."
    )

else:
    generated_examples = []


completed_question_ids = {
    example["question_id"]
    for example in generated_examples
}

example_number = len(generated_examples) + 1


total_questions = sum(
    len(group["wording_variants"])
    for group in qa_data["question_groups"]
)


# -----------------------------
# GENERATE EXAMPLES
# -----------------------------

for group in qa_data["question_groups"]:

    question_family = group["question_family"]
    family_purpose = group["family_purpose"]

    for question_item in group["wording_variants"]:

        question_id = question_item["question_id"]
        question = question_item["question"]

        if question_id in completed_question_ids:
            print(f"Skipping completed question: {question_id}")
            continue

        assessment_state = state_plan[question_id]

        # Keep the relevant original answer panel for traceability.
        state_answer_panel = group[
            "answer_panel"
        ][assessment_state]

        prompt = build_prompt(
            question_family=question_family,
            family_purpose=family_purpose,
            question=question,
            assessment_state=assessment_state,
            state_answer_panel=state_answer_panel
        )

        accepted_result = None
        retry_feedback = ""

        for attempt in range(1, MAX_RETRIES + 1):

            attempt_prompt = prompt

            if retry_feedback:
                attempt_prompt += f"""

Your previous response was rejected because:
{retry_feedback}

Correct this problem in the new response.
"""

            try:
                generated = call_ollama(
                    prompt=attempt_prompt,
                    seed=RANDOM_SEED + example_number + attempt
                )

                valid, reason = validate_generated_example(
                    generated
                )

                if valid:
                    accepted_result = generated
                    break

                retry_feedback = reason

                print(
                    f"Validation failed for {question_id}, "
                    f"attempt {attempt}: {reason}"
                )

            except urllib.error.URLError as error:
                raise RuntimeError(
                    "Could not connect to Ollama. "
                    "Make sure 'ollama serve' is running."
                ) from error

            except (
                json.JSONDecodeError,
                KeyError,
                ValueError
            ) as error:

                retry_feedback = str(error)

                print(
                    f"Generation failed for {question_id}, "
                    f"attempt {attempt}: {error}"
                )

            time.sleep(1)

        if accepted_result is None:
            raise RuntimeError(
                f"Could not generate a valid example for "
                f"{question_id} after {MAX_RETRIES} attempts."
            )

        example_id = (
            f"{qa_data['chunk_id']}_EX"
            f"{example_number:03d}"
        )

        example = {
            "example_id": example_id,
            "scenario_id": example_id,
            "chunk_id": qa_data["chunk_id"],
            "source_id": qa_data["source_id"],
            "question_id": question_id,
            "question_family": question_family,
            "family_purpose": family_purpose,
            "assessment_state": assessment_state,
            "eln_entry": accepted_result[
                "eln_entry"
            ].strip(),
            "question": question,

            # Original generic answers are retained for reference only.
            "state_answer_panel": state_answer_panel,

            # This is the only answer used as the training target.
            "target_answer": accepted_result[
                "target_answer"
            ].strip(),

            "generator_model": MODEL
        }

        generated_examples.append(example)
        completed_question_ids.add(question_id)

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save after every completed example.
        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                generated_examples,
                file,
                indent=2,
                ensure_ascii=False
            )

        print(
            f"Generated {example_number}/{total_questions} "
            f"- {question_id} "
            f"- {assessment_state}"
        )

        example_number += 1


# -----------------------------
# FINAL CHECKS
# -----------------------------

example_ids = [
    example["example_id"]
    for example in generated_examples
]

question_ids = [
    example["question_id"]
    for example in generated_examples
]


if len(example_ids) != len(set(example_ids)):
    raise ValueError(
        "Duplicate example IDs were found."
    )

if len(question_ids) != len(set(question_ids)):
    raise ValueError(
        "A question ID was used more than once."
    )


state_counts = Counter(
    example["assessment_state"]
    for example in generated_examples
)


print()
print("Generation complete.")
print("Total examples:", len(generated_examples))
print("Assessment-state counts:", dict(state_counts))
print("Output file:", OUTPUT_FILE)