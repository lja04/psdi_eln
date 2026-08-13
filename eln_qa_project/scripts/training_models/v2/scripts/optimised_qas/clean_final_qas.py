import json
import re


# -----------------------------
# FILE NAMES
# -----------------------------

INPUT_FILE = "/home/la3g22/psdi_eln/eln_qa_project/qas/final/ABER_001_QAs_final.json"
OUTPUT_FILE = "/home/la3g22/psdi_eln/eln_qa_project/qas/final/ABER_001_QAs_final_cleaned.json"


# -----------------------------
# LOAD THE JSON FILE
# -----------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)


removed_prefixes = 0
question_ids = []


# -----------------------------
# CLEAN EACH QUESTION
# -----------------------------

for group in data["question_groups"]:

    for question_item in group["wording_variants"]:

        question_id = question_item["question_id"]
        question_text = question_item["question"]

        # Save the ID so we can check for duplicates later.
        question_ids.append(question_id)

        # Example prefix:
        # #ABER_001_Q001:
        #
        # re.escape() makes the question ID safe to use
        # inside the regular expression.
        prefix_pattern = rf"^\s*#?{re.escape(question_id)}\s*:\s*"

        # Remove the prefix only if it appears at the
        # beginning of the question.
        cleaned_question, number_removed = re.subn(
            prefix_pattern,
            "",
            question_text,
            count=1
        )

        # Remove unwanted spaces at the beginning and end.
        cleaned_question = cleaned_question.strip()

        # Put the cleaned text back into the JSON data.
        question_item["question"] = cleaned_question

        removed_prefixes += number_removed


# -----------------------------
# CHECK FOR DUPLICATE IDS
# -----------------------------

duplicate_ids = []

for question_id in question_ids:

    if question_ids.count(question_id) > 1:

        if question_id not in duplicate_ids:
            duplicate_ids.append(question_id)


if duplicate_ids:
    print("Warning: duplicate question IDs were found:")

    for question_id in duplicate_ids:
        print("-", question_id)

else:
    print("No duplicate question IDs found.")


# -----------------------------
# SAVE THE CLEANED FILE
# -----------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(data, file, indent=2, ensure_ascii=False)


# -----------------------------
# PRINT A SUMMARY
# -----------------------------

print("Question prefixes removed:", removed_prefixes)
print("Total questions checked:", len(question_ids))
print("Cleaned file saved as:", OUTPUT_FILE)