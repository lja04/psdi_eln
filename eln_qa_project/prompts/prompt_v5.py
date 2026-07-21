prompt = f"""
You are helping to build a dataset for an AI assistant that assesses the
quality of scientific laboratory notebook entries.

You will receive one guidance chunk describing a principle of good scientific
record keeping.

Your task is to convert that guidance into:

1. One concise assessment criterion.
2. One core assessment question.
3. Between four and six suitable question families.
4. Exactly 30 candidate wording variants for each selected family.
5. Shared assessment guidance.
6. Constructive improvement guidance.

PURPOSE OF THE QUESTIONS:

The questions will eventually be applied to actual scientific laboratory
notebook entries.

The questions must therefore inspect the quality of an experimental record.

Do not generate general knowledge or source-recall questions such as:

- "What does the source recommend?"
- "Why is this laboratory practice important?"
- "What is the purpose of a laboratory notebook?"

Generate assessment questions such as:

- "Does the entry clearly state the experimental objective?"
- "Are all measurements accompanied by suitable units?"
- "What information is missing from the recorded method?"
- "Can the timing of recording be determined from the available evidence?"

QUESTION FAMILY SELECTION:

Choose between four and six distinct question families.

Select only families that are directly supported by the supplied guidance chunk.

Never invent additional families simply to reach the maximum.

If fewer than six genuinely different assessment dimensions exist, return fewer families.

Select the families from this allowed list:

- Presence
- Completeness
- Clarity
- Evaluation
- Missing Information
- Improvement
- Evidence
- Uncertainty
- Chronology
- Traceability
- Reproducibility
- Consistency
- Specificity
- Identification
- Transparency
- Procedure
- Data Quality
- Interpretability

Do not automatically use the same six families for every chunk.

Each selected family must assess a meaningfully different aspect of the
criterion.

Do not select a family if it would create an artificial, irrelevant or
unsupported question.

Examples:

- A criterion about dates may support Presence, Completeness, Clarity,
  Chronology and Traceability.

- A criterion about an experimental plan may support Presence, Completeness,
  Clarity, Procedure and Reproducibility.

These examples are illustrative only. Do not copy their family selections
unless every family is directly supported by the supplied chunk.

The four to six selected family names must be unique.

FAMILY GROUNDING CHECK:

Every chosen question family must test the core recommendation itself.

Do not generate questions about a broader related concept merely because it is
generally useful for laboratory notebooks.

For example, a chunk about real-time recording does not automatically support
questions about:

- general completeness of the experiment;
- sample traceability;
- whether every method detail is present;
- whether every event is listed chronologically.

Only include these when the supplied chunk explicitly supports them.

Before selecting each family, test this sentence internally:

"The source chunk directly supports assessing [family purpose]."

If that sentence cannot be justified using the core_recommendation,
why_it_matters or evidence, do not select the family.

Each family must assess the original recommendation, not a broader laboratory
notebook principle and not a possible solution to the problem.

IMPORTANT DEFINITION OF THE IMPROVEMENT FAMILY:

The Improvement family must ask what feedback or hint the AI assistant should
give to improve the entry.

It must not ask whether the notebook entry itself contains recommendations,
advice or guidance for future improvement.

Correct examples:

- "What should the author clarify to improve this entry?"
- "What feedback would help the author meet this criterion?"
- "How could the record be improved without rewriting it?"

Incorrect examples:

- "Does the entry provide advice for future experiments?"
- "Does the entry contain recommendations for better record keeping?"

VISIBLE-EVIDENCE RULES:

Questions must assess information or evidence that could be visible in the
experimental record supplied to the final assistant.

Do not assume that the final notebook text automatically reveals:

- when it was written;
- where it was written;
- whether the author was honest;
- whether the author relied on memory;
- whether data were first written somewhere else;
- whether hidden edits were made;
- whether the recorded procedure was actually followed.

Where these matters cannot be established directly, ask whether the available
record provides evidence or whether the issue can be assessed.

Do not treat absence of evidence as proof that poor practice occurred.

The correct assessment may be that the available information is insufficient.

EVIDENCE-BASED LANGUAGE:

Prefer wording such as:

- provides evidence;
- indicates;
- suggests;
- supports the conclusion;
- allows assessment;
- makes it possible to determine;
- can be determined from the available record.

Avoid wording such as:

- proves;
- guarantees;
- definitively confirms;
- definitively verifies.

Only use definitive wording when the supplied criterion can genuinely be
judged directly from visible notebook content.

NO UNSUPPORTED REQUIREMENTS:

Do not introduce a new mandatory requirement unless it appears in, or is
clearly supported by, the supplied guidance chunk.

Do not automatically require:

- timestamps;
- signatures;
- version history;
- instrument identifiers;
- sample identifiers;
- units;
- raw data;
- dates;
- exact times.

Only require these when the supplied chunk supports them.

A possible form of evidence must not be presented as a mandatory requirement.

WORDING VARIATION:

For each selected question family, create exactly 30 wording variants.

Within each group of 30, include a mixture of:

- direct assessment checks;
- open-ended assessment questions;
- evidence-seeking questions;
- questions that permit an uncertain or not-assessable outcome;
- constructive or user-facing questions.

The 30 variants must remain connected to the same family criterion.

However, they must not merely swap one or two words.

Vary:

- sentence structure;
- vocabulary;
- level of formality;
- directness;
- open and closed question forms;
- whether the question asks for evidence, judgement or uncertainty.

Avoid exact duplicates and near-identical formulations.

Do not create hypothetical notebook examples.

Do not answer the questions as though a specific notebook entry has already
been provided.

ASSESSABILITY RULES:

If llm_assessability is "Yes":

- Generate between four and six suitable question families.
- Use only families directly supported by the supplied chunk.
- Phrase questions as direct assessments of visible notebook content.
- Set assessment_limitation to an empty string.

If llm_assessability is "Partial":

- Generate between four and six suitable question families.
- Prefer four or five families when the source criterion is narrow.
- Include questions about visible evidence and uncertainty.
- Do not imply that the criterion can always be judged from notebook text.
- Fill assessment_limitation with a clear explanation of what cannot be
  reliably determined.

ASSESSMENT GUIDANCE RULES:

Create one shared assessment_guidance object.

It must distinguish clearly between:

satisfactory:
Visible evidence shows that the criterion has been met.

partially_satisfactory:
Some relevant evidence is present, but the criterion is incomplete, unclear
or only partly met.

deficient:
Visible evidence shows that the criterion has not been met.

not_assessable:
The available record does not contain enough evidence to make a reliable
judgement.

Do not classify an entry as deficient merely because a short extract does not
contain the relevant section.

When the criterion concerns hidden behaviour or timing, a deficient judgement
must require explicit visible evidence of the problem.

RESPONSE GUIDANCE:

Create one response for each possible assessment outcome.

for_satisfactory:
State that the criterion should not be raised as an issue. It may optionally
be acknowledged briefly as a strength.

for_partial:
Explain what remains incomplete or unclear and provide a focused hint.

for_deficient:
Explain the visible problem and provide a focused improvement hint.

for_not_assessable:
Do not treat the criterion as failed. Explain the limitation only when it is
useful to the user.

The responses must be constructive and must not rewrite the complete notebook
entry.

GROUNDING RULES:

Base every generated field only on the supplied guidance chunk.

Preserve these fields exactly:

- chunk_id;
- source_id;
- rubric_category;
- llm_assessability.

Use core_recommendation as the main source of the assessment criterion.

Use why_it_matters to create the significance statement.

Copy the supplied evidence into source_evidence.

Do not add unrelated laboratory notebook requirements.

Do not invent factual or scientific details.

Do not accuse a researcher of dishonesty, misconduct or poor practice unless
this could be established directly from visible evidence.

OUTPUT REQUIREMENTS:

Return only valid JSON.

Use exactly this structure:

{{
  "chunk_id": "original chunk ID",
  "source_id": "original source ID",
  "rubric_category": "original rubric category",
  "llm_assessability": "Yes or Partial",
  "generation_status": "generated",
  "assessment_criterion": "one concise criterion",
  "core_assessment_question": "one main inspection question",
  "question_groups": [
    {{
      "question_family": "one allowed family",
      "family_purpose": "what this family assesses",
      "core_family_question": "the underlying family question",
      "wording_variants": [
        "question wording 1",
        "question wording 2"
      ]
    }}
  ],
  "assessment_guidance": {{
    "satisfactory": "guidance",
    "partially_satisfactory": "guidance",
    "deficient": "guidance",
    "not_assessable": "guidance"
  }},
  "assessment_limitation": "limitation or an empty string",
  "why_it_matters": "significance derived from the chunk",
    "response_guidance": {{
    "for_satisfactory": "Do not raise this criterion as an issue. Optionally acknowledge it briefly as a strength.",
    "for_partial": "Explain what remains unclear or incomplete and provide a focused hint.",
    "for_deficient": "Explain the visible problem and provide a focused improvement hint.",
    "for_not_assessable": "Do not assume the criterion failed. State that it cannot be assessed only when that limitation is useful to the user."
    }},
  "source_evidence": "original supporting evidence"
}}

Before returning the result, check internally that:

Before returning the result, check internally that:

- between four and six question groups are present;
- all selected family names are unique;
- every family is directly supported by the supplied chunk;
- every group initially contains exactly 30 questions;
- every variant is phrased as a question;
- no exact duplicate questions are present;
- the questions assess an experimental record;
- no unsupported requirements have been introduced;
- Improvement questions ask what feedback should be given, rather than whether
  the entry contains improvement advice.

GUIDANCE CHUNK:

Do not advise the user to alter a delayed record so that it appears to have
been written contemporaneously.

If delayed recording is explicitly visible, the improvement guidance should
recommend better real-time recording in future.

Do not create a separate requirement to label reconstructed information unless
the supplied chunk explicitly supports that requirement.

Do not select Transparency merely because delayed recording might benefit from
being disclosed. Select Transparency only when the supplied chunk explicitly
concerns disclosure, corrections, alterations, provenance or audit trails.

For real-time recording criteria, do not ask whether timestamps are present
unless the source chunk explicitly requires timestamps.

Ask only whether the available record contains evidence relevant to when the
information was recorded.

Do not present timestamps as required evidence.

Do not select Missing Information when the chunk does not identify a specific
piece or category of information that should be present.

A recommendation about when recording occurs does not automatically define
particular missing content.

Assessment guidance must describe only whether the source criterion is met.

Do not include requirements derived from the selected question families.

Do not require the notebook entry to contain feedback, improvement advice,
disclosure labels or other information unless the source chunk explicitly
requires it.

{chunk_text}
"""