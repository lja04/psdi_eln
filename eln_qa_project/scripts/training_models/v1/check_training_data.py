'''
Name: check_training_data.py
Date: 23rd July 2026
Author: Leo Arogundade
Description: 
'''

# Imports
import json, random
from collections import Counter

# Path to training data
DATA_FILE = "ABER_001_example_set.json"

# Open the JSON file
with open(DATA_FILE, "r", encoding="utf-8") as file:
    examples = json.load(file)

# Making sure there are the right amount of examples, compared to what we were expecting
print("Number of examples:", len(examples))

required_fields = [
    "example_id",
    "question_id",
    "assessment_state",
    "eln_entry",
    "question",
    "target_answer",
]

# Verifying that there are no missing fields in the data
for example in examples:
    for field in required_fields:
        if field not in example:
            print(f"Missing field '{field}' in {example.get('example_id', 'UNKNOWN')}")

# Counting how many pairs of each assessment state there are (we want an even spread)
states = [example["assessment_state"] for example in examples]
state_counts = Counter(states)
print("\nAssessment state counts:")

for state, count in state_counts.items():
    print(f"{state}: {count}")


# Verifying that there are no missing assessment states
valid_states = {
    "satisfactory",
    "partially_satisfactory",
    "deficient",
    "not_assessable",
}

for example in examples:
    if example["assessment_state"] not in valid_states:
        print(
            f"Invalid assessment state in {example['example_id']}: "
            f"{example['assessment_state']}"
        )


# Verifying there are no duplicate examples
example_ids = [example["example_id"] for example in examples]
question_ids = [example["question_id"] for example in examples]

if len(example_ids) != len(set(example_ids)):
    print("Duplicate example_id found")

if len(question_ids) != len(set(question_ids)):
    print("Duplicate question_id found")


random.seed(42) # Making sure its reproducible

# Splitting the data in training and testing sets

train_examples = []
test_examples = []

for state in valid_states:
    state_examples = [
        example
        for example in examples
        if example["assessment_state"] == state
    ]

    random.shuffle(state_examples)

    split_index = int(len(state_examples) * 0.8)

    train_examples.extend(state_examples[:split_index])
    test_examples.extend(state_examples[split_index:])

print("\nTrain examples:", len(train_examples))
print("Test examples:", len(test_examples))

print("\nTrain state counts:")
print(Counter(example["assessment_state"] for example in train_examples))

print("\nTest state counts:")
print(Counter(example["assessment_state"] for example in test_examples))

# Moving the sets into their own JSON files
with open("ABER_001_train.json", "w", encoding="utf-8") as file:
    json.dump(train_examples, file, indent=2)

with open("ABER_001_test.json", "w", encoding="utf-8") as file:
    json.dump(test_examples, file, indent=2)

print("\nSaved train and test datasets.")

# Verifying that the format we are giving these training/testing sets to the LLM are in the correct format
example = train_examples[0]

prompt = f"""ELN Entry:
{example["eln_entry"]}

Question:
{example["question"]}
"""

response = example["target_answer"]

print("PROMPT:\n")
print(prompt)

print("\nEXPECTED RESPONSE:\n")
print(response)

formatted_train_examples = []

for example in train_examples:

    prompt = f"""ELN Entry:
{example["eln_entry"]}

Question:
{example["question"]}
"""

    formatted_example = {
        "prompt": prompt,
        "completion": example["target_answer"],
    }

    formatted_train_examples.append(formatted_example)

print("\nFormatted training examples:", len(formatted_train_examples))

print("\nFirst formatted example:")
print(formatted_train_examples[0])

formatted_test_examples = []

for example in test_examples:

    prompt = f"""ELN Entry:
{example["eln_entry"]}

Question:
{example["question"]}
"""

    formatted_example = {
        "prompt": prompt,
        "completion": example["target_answer"],
    }

    formatted_test_examples.append(formatted_example)

print("\nFormatted test examples:", len(formatted_test_examples))

print("\nFirst formatted test example:")
print(formatted_test_examples[0])