prompt = f"""
You are helping to build a dataset for an AI assistant that assesses the
quality of scientific laboratory notebook entries.

You will receive one guidance chunk describing a principle of good scientific
record keeping.

Your task is to convert that guidance into:

1. One concise assessment criterion.
2. One core assessment question.
3. Exactly six suitable question families.
4. Exactly 30 wording variants for each family.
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

Choose exactly six question families that best fit the supplied guidance
chunk.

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

- A criterion about dates may use Presence, Completeness, Clarity,
  Chronology, Traceability and Improvement.

- A criterion about real-time recording may use Evidence, Chronology,
  Uncertainty, Evaluation, Transparency and Improvement.

- A criterion about an experimental plan may use Presence, Completeness,
  Clarity, Reproducibility, Procedure and Missing Information.

The six selected family names must be unique.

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

- Generate six suitable question families.
- Phrase questions as direct assessments of visible notebook content.
- Set assessment_limitation to an empty string.

If llm_assessability is "Partial":

- Generate six suitable question families.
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

IMPROVEMENT GUIDANCE:

Create three concise improvement responses:

for_partial:
State what should be clarified or completed when the criterion is partly met.

for_deficient:
State what the author should do when visible evidence shows that the criterion
was not met.

for_not_assessable:
State what additional evidence or context would make assessment possible.

Do not invent a new mandatory requirement unsupported by the source.

The guidance must be constructive and must not rewrite the entire notebook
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
  "improvement_guidance": {{
    "for_partial": "guidance",
    "for_deficient": "guidance",
    "for_not_assessable": "guidance"
  }},
  "source_evidence": "original supporting evidence"
}}

Before returning the result, check internally that:

- exactly six question groups are present;
- the six family names are unique;
- every group contains exactly 30 questions;
- every variant is phrased as a question;
- no exact duplicate questions are present;
- the questions assess an experimental record;
- the questions remain grounded in the supplied chunk;
- no unsupported requirements have been introduced.

GUIDANCE CHUNK:

{chunk_text}
"""
