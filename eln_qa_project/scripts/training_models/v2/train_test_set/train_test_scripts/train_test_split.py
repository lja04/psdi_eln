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
# LOAD THE ORIGINAL JSON FILE
# -----------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)


# These are the four possible assessment labels.
assessment_states = [
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable"
]


# These lists will hold the final examples.
train_examples = []
test_examples = []


# Use a fixed seed so the split is the same every time.
random.seed(RANDOM_SEED)


# -----------------------------
# PROCESS EACH QUESTION FAMILY
# -----------------------------

for group in data["question_groups"]:

    question_family = group["question_family"]
    questions = group["wording_variants"]
    answer_panel = group["answer_panel"]

    # Shuffle the questions before splitting them.
    random.shuffle(questions)

    # Work out how many questions should go into training.
    split_position = int(len(questions) * TRAIN_RATIO)

    train_questions = questions[:split_position]
    test_questions = questions[split_position:]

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

    for question in train_questions:

        for state in assessment_states:

            # Use one of the first two answer versions for training.
            possible_answers = answer_panel[state][:-1]
            chosen_answer = random.choice(possible_answers)

            example = {
                "question_id": question["question_id"],
                "question_family": question_family,
                "assessment_state": state,
                "question": question["question"],
                "answer": chosen_answer
            }

            train_examples.append(example)


    # -----------------------------
    # CREATE TESTING EXAMPLES
    # -----------------------------

    for question in test_questions:

        for state in assessment_states:

            # Use the final answer version only for testing.
            chosen_answer = answer_panel[state][-1]

            example = {
                "question_id": question["question_id"],
                "question_family": question_family,
                "assessment_state": state,
                "question": question["question"],
                "answer": chosen_answer
            }

            test_examples.append(example)


# -----------------------------
# SAVE THE NEW DATASETS
# -----------------------------

output_path = Path(OUTPUT_FOLDER)
output_path.mkdir(exist_ok=True)

with open(output_path / "train.json", "w", encoding="utf-8") as file:
    json.dump(train_examples, file, indent=2, ensure_ascii=False)

with open(output_path / "test.json", "w", encoding="utf-8") as file:
    json.dump(test_examples, file, indent=2, ensure_ascii=False)


# -----------------------------
# PRINT A SUMMARY
# -----------------------------

print()
print("Finished.")
print("Training examples:", len(train_examples))
print("Testing examples:", len(test_examples))
print("Files saved in:", OUTPUT_FOLDER)