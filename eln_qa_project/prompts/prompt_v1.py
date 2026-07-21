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