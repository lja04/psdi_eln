import json
import random
from pathlib import Path


# -----------------------------
# SETTINGS
# -----------------------------

INPUT_FILE = "/home/la3g22/psdi_eln/eln_qa_project/qas/final/ABER_001_QAs_final_cleaned.json"
OUTPUT_FOLDER = "/home/la3g22/psdi_eln/eln_qa_project/scripts/second_training_model_test/scripts/data"

TRAIN_RATIO = 0.8
RANDOM_SEED = 42


# -----------------------------
# LOAD THE CLEANED Q&A FILE
# -----------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)


# The four assessment states in the answer panels.
assessment_states = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]


train_examples = []
test_examples = []


# This makes the split repeatable.
random.seed(RANDOM_SEED)


# -----------------------------
# PROCESS EACH QUESTION FAMILY
# -----------------------------

for group in data["question_groups"]:

    question_family = group["question_family"]
    questions = group["wording_variants"]
    answer_panel = group["answer_panel"]

    # Make a copy before shuffling so the original data
    # inside the loaded JSON is not reordered.
    shuffled_questions = questions.copy()
    random.shuffle(shuffled_questions)

    # Each family contains 15 questions.
    # With an 80/20 split, 12 go to training and 3 to testing.
    split_position = int(len(shuffled_questions) * TRAIN_RATIO)

    train_questions = shuffled_questions[:split_position]
    test_questions = shuffled_questions[split_position:]

    print(
        question_family,
        "- Train questions:",
        len(train_questions),
        "| Test questions:",
        len(test_questions)
    )


    # -----------------------------
    # CREATE TRAINING EXAMPLES
    # -----------------------------

    for question_item in train_questions:

        question_id = question_item["question_id"]
        question_text = question_item["question"]

        for state in assessment_states:

            # Use the first two answers for training.
            training_answers = answer_panel[state][:2]

            # Create one training row for each answer.
            for answer_number, answer in enumerate(training_answers, start=1):

                example = {
                    "example_id": (
                        f"{question_id}_{state}_A{answer_number}"
                    ),
                    "chunk_id": data["chunk_id"],
                    "source_id": data["source_id"],
                    "question_id": question_id,
                    "question_family": question_family,
                    "assessment_state": state,
                    "question": question_text,
                    "answer": answer
                }

                train_examples.append(example)


    # -----------------------------
    # CREATE TESTING EXAMPLES
    # -----------------------------

    for question_item in test_questions:

        question_id = question_item["question_id"]
        question_text = question_item["question"]

        for state in assessment_states:

            # Keep all three answers as acceptable references.
            reference_answers = answer_panel[state]

            example = {
                "example_id": f"{question_id}_{state}",
                "chunk_id": data["chunk_id"],
                "source_id": data["source_id"],
                "question_id": question_id,
                "question_family": question_family,
                "assessment_state": state,
                "question": question_text,
                "reference_answers": reference_answers
            }

            test_examples.append(example)


# -----------------------------
# SHUFFLE THE FINAL EXAMPLES
# -----------------------------

random.shuffle(train_examples)
random.shuffle(test_examples)


# -----------------------------
# CHECK FOR QUESTION LEAKAGE
# -----------------------------

train_question_ids = {
    example["question_id"]
    for example in train_examples
}

test_question_ids = {
    example["question_id"]
    for example in test_examples
}

overlap = train_question_ids.intersection(test_question_ids)

if overlap:
    print("Warning: some question IDs appear in both sets:")
    print(overlap)
else:
    print("No question IDs appear in both train and test.")


# -----------------------------
# SAVE THE FILES
# -----------------------------

output_path = Path(OUTPUT_FOLDER)
output_path.mkdir(exist_ok=True)

with open(output_path / "train.json", "w", encoding="utf-8") as file:
    json.dump(
        train_examples,
        file,
        indent=2,
        ensure_ascii=False
    )

with open(output_path / "test.json", "w", encoding="utf-8") as file:
    json.dump(
        test_examples,
        file,
        indent=2,
        ensure_ascii=False
    )


# -----------------------------
# PRINT A SUMMARY
# -----------------------------

print()
print("Finished.")
print("Training examples:", len(train_examples))
print("Testing prompts:", len(test_examples))
print("Files saved in:", OUTPUT_FOLDER)