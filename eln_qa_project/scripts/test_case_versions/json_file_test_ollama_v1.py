'''
Name: json_file_test_ollama_v1.py
Date: 15th July 2026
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
Generate exactly three question-and-answer pairs from the source chunk below.

You must generate:
- one Scenario question;
- one Evaluation question;
- one Missing Information question.

Rules:
- Use only information present in the source chunk.
- Do not copy the source chunk as the output.
- Do not return the source metadata fields, except for chunk_id.
- Each question must test a different aspect of the guidance.
- Each answer must be concise and fully supported by the source.
- The evidence field must contain an exact quotation from either
  core_recommendation, why_it_matters, or evidence.
- Return exactly three objects in qa_pairs.

Source chunk:

{chunk_text}
"""

# Define the exact JSON structure that the model must return.
output_schema = {
    "type": "object",
    "properties": {
        "chunk_id": {
            "type": "string"
        },
        "qa_pairs": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "question_type": {
                        "type": "string",
                        "enum": [
                            "Scenario",
                            "Evaluation",
                            "Missing Information"
                        ]
                    },
                    "question": {
                        "type": "string"
                    },
                    "answer": {
                        "type": "string"
                    },
                    "evidence": {
                        "type": "string"
                    }
                },
                "required": [
                    "question_type",
                    "question",
                    "answer",
                    "evidence"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": [
        "chunk_id",
        "qa_pairs"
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