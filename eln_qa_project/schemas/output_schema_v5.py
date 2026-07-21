output_schema = {
    "type": "object",
    "properties": {
        "chunk_id": {
            "type": "string"
        },
        "source_id": {
            "type": "string"
        },
        "rubric_category": {
            "type": "string"
        },
        "llm_assessability": {
            "type": "string",
            "enum": [
                "Yes",
                "Partial"
            ]
        },
        "generation_status": {
            "type": "string",
            "enum": [
                "generated"
            ]
        },
        "assessment_criterion": {
            "type": "string"
        },
        "core_assessment_question": {
            "type": "string"
        },
        "question_groups": {
            "type": "array",
            "minItems": 4,
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "question_family": {
                        "type": "string",
                        "enum": [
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
                            "Interpretability"
                        ]
                    },
                    "family_purpose": {
                        "type": "string"
                    },
                    "core_family_question": {
                        "type": "string"
                    },
                    "wording_variants": {
                        "type": "array",
                        "minItems": 30,
                        "maxItems": 30,
                        "items": {
                            "type": "string"
                        }
                    }
                },
                "required": [
                    "question_family",
                    "family_purpose",
                    "core_family_question",
                    "wording_variants"
                ],
                "additionalProperties": False
            }
        },
        "assessment_guidance": {
            "type": "object",
            "properties": {
                "satisfactory": {
                    "type": "string"
                },
                "partially_satisfactory": {
                    "type": "string"
                },
                "deficient": {
                    "type": "string"
                },
                "not_assessable": {
                    "type": "string"
                }
            },
            "required": [
                "satisfactory",
                "partially_satisfactory",
                "deficient",
                "not_assessable"
            ],
            "additionalProperties": False
        },
        "assessment_limitation": {
            "type": "string"
        },
        "why_it_matters": {
            "type": "string"
        },
        "response_guidance": {
            "type": "object",
            "properties": {
                "for_satisfactory": {
                    "type": "string"
                },
                "for_partial": {
                    "type": "string"
                },
                "for_deficient": {
                    "type": "string"
                },
                "for_not_assessable": {
                    "type": "string"
                }
            },
            "required": [
                "for_satisfactory",
                "for_partial",
                "for_deficient",
                "for_not_assessable"
            ],
            "additionalProperties": False
        },
        "source_evidence": {
            "type": "string"
        }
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
        "source_evidence"
    ],
    "additionalProperties": False
}