'''
Name: simple_test_ollama.py
Date: 15th July 2026
Author: Leo Arogundade
Description: A quick and easy prompt to understand the workflow of how to use ollama models on a GPU node, through a python script.
'''

# Imports
import json
import urllib.request

# The address of the Ollama chat API.
url = "http://127.0.0.1:11434/api/chat"

# Create the information that will be sent to Ollama.
payload = {
    "model": "llama3.2:1b", # Selecting which downloaded Ollama model should answer the prompt.

    # Supply the conversation to the model as a list of messages.
    "messages": [
        {
            "role": "user", # Identify this message as an instruction from the user
            "content": "What is 2 + 2? Answer with only the number." # The actual question or prompt sent to the model.
        }
    ],
    "stream": False # Wait for the entire answer before returning it to Python.
}

payload_as_text = json.dumps(payload) # Convert the Python dictionary into JSON text.

payload_as_bytes = payload_as_text.encode("utf-8") # Convert the JSON text into bytes because HTTP requests send bytes.


# Prepare the HTTP request that will be sent to Ollama.
request = urllib.request.Request(
    url=url, # Send the request to the Ollama API address defined above.
    data=payload_as_bytes, # Include the model name, messages and settings as JSON bytes.
    headers={"Content-Type": "application/json"}, # Tell Ollama that the request body contains JSON.
    method="POST" # POST is used because we are sending information to Ollama for processing.
)

with urllib.request.urlopen(request) as response: # Send the request to Ollama and store the returned response.
    response_as_bytes = response.read() # Read the raw response returned by Ollama as bytes.
    response_as_text = response_as_bytes.decode("utf-8") # Convert the response bytes into readable JSON text.
    result = json.loads(response_as_text) # Convert the JSON response text into a Python dictionary.

answer = result["message"]["content"] # Extract only the model's written answer from the full response dictionary.
print(answer) # Display the answer in the terminal.