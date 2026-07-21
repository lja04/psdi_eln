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
