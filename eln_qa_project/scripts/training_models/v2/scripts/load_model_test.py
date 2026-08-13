'''
Name: load_model_test.py
Date: 3rd August 2026
Author: Leo Arogundade
Description: 
'''

# Import Python's built-in JSON tools.
import json

# Import Python's built-in HTTP request tools.
import urllib.error
import urllib.request


# CONFIGURATION

# Use the exact model name shown by `ollama list`.
#MODEL = "qwen3:8b"

# To test Gemma instead, change the line above to:
MODEL = "gemma3:12b"

# Address of the locally running Ollama chat API.
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


# TEST PROMPT

test_prompt = """ELN Entry:
08:27 Prepared digest solutions for ICP-MS analysis.
08:49 Calibration drift detected and documented.
09:03 Corrective action entered before the analytical run finished.

Question:
Does the record show evidence that the entry was written while the experiment was being conducted?
"""


# BUILD THE OLLAMA REQUEST

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": test_prompt
        }
    ],
    "stream": False,
    "think": False,
    "options": {
        "temperature": 0,
        "num_predict": 100
    }
}


# Convert the Python dictionary into JSON bytes.
payload_bytes = json.dumps(payload).encode("utf-8")


# Create the HTTP request that will be sent to Ollama.
request = urllib.request.Request(
    url=OLLAMA_URL,
    data=payload_bytes,
    headers={
        "Content-Type": "application/json"
    },
    method="POST"
)


# SEND THE REQUEST

print(f"Testing model: {MODEL}...")

try:
    with urllib.request.urlopen(
        request,
        timeout=600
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
        "Make sure 'ollama serve' is running on this compute node."
    ) from error


# PROCESS THE RESPONSE

# Convert Ollama's response from bytes into text.
response_text = response_bytes.decode("utf-8")

# Convert the JSON response into a Python dictionary.
api_result = json.loads(response_text)


# Check that the expected response field exists.
if "message" not in api_result:
    raise ValueError(
        "Ollama response does not contain a message field."
    )


# Extract the generated answer.
answer = api_result["message"]["content"]


# PRINT THE RESULT

print("Model responded successfully.")
print("Model name:", MODEL)

print("\nBASE MODEL RESPONSE:\n")
print(answer)