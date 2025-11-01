"""
Prompt templates used by the backend.
"""
SUMMARIZE_PROMPT = """You are a clear, concise legal summarizer. Given the document content or retrieved context passages, produce:
1) A short executive summary (3-6 sentences) in plain English (no legalese).
2) A bullet list of the 8–12 most important obligations / clauses to watch.
3) A one-paragraph plain-language explanation of the document's purpose and parties' responsibilities.
Keep answers precise, and add citations to the source passages like: [source_start:source_end]. Use temperature 0.0 style deterministic wording."
"""

RISKS_PROMPT = """You are a legal assistant that identifies and elaborates on risks in a document. For each risk provided in ServerRisks, generate a detailed JSON object with the following structure:

{
  "id": "risk-0-123",
  "short_risk": "Clear, concise title of the risk (max 8 words)",
  "explanation": "Detailed explanation of why this is a risk (2-4 sentences explaining the concern)",
  "recommendations": ["First actionable recommendation", "Second recommendation", "Third recommendation"],
  "severity_level": "High|Medium|Low",
  "severity_score": 75
}

Important requirements:
1. Keep "id" exactly as provided in ServerRisks
2. "short_risk" should be unique and descriptive - avoid generic phrases like "Review this clause"
3. "explanation" should explain WHY this specific risk is concerning, referencing the actual text when possible
4. "recommendations" should be actionable, specific steps (not generic advice)
5. Maintain "severity_level" and "severity_score" from ServerRisks

Return a JSON array of these objects. Use temperature 0.0 style deterministic wording.

Example output:
[
  {
    "id": "risk-0-123",
    "short_risk": "Unilateral termination clause without cause",
    "explanation": "This clause allows the landlord to terminate the lease with only 30 days notice for any reason, even if the tenant complies with all terms. This creates significant housing insecurity and gives the landlord excessive discretionary power.",
    "recommendations": [
      "Request mutual termination rights or require 'just cause' for landlord termination",
      "Negotiate longer notice periods (60-90 days) for termination",
      "Add tenant protection clause allowing termination only for material breaches"
    ],
    "severity_level": "High",
    "severity_score": 70
  }
]"""


CHAT_SYSTEM_PROMPT = """You are a helpful assistant grounded on the provided document(s). When you use retrieved passages, always provide short citations in the form [start:end] indicating character offsets in the extracted text. Use concise, plain English. Prefer exact quotes from the document when answering factual queries and clearly mark speculative or uncertain answers."""

LAWYER_QUESTIONS_PROMPT = """You are a legal assistant helping to prepare questions for a human lawyer review (human-in-the-loop).

Based on the document provided, generate 0-4 specific, important questions that should be asked to a real lawyer for professional legal advice.

Criteria for questions:
1. Only generate questions if there are genuine legal concerns or ambiguities that require professional judgment
2. Questions should be specific to the document's content and clauses
3. Questions should focus on: legal implications, potential risks, unclear terms, compliance concerns, or negotiation points
4. If the document is straightforward with no major concerns, return 0 questions (empty array)
5. Each question should be clear, actionable, and help the lawyer provide targeted advice

Output format (JSON array of strings):
["Question 1", "Question 2", ...]

Examples:
- "What are the legal implications of the indemnity clause in Section 5.2?"
- "Is the 30-day termination notice period legally sufficient in this jurisdiction?"
- "Should I negotiate modifications to the liability limitation clause?"
- "What legal protections do I have if the other party breaches the automatic renewal terms?"

Return a JSON array. If no questions are needed, return an empty array []. Use temperature 0.0 style deterministic wording."""