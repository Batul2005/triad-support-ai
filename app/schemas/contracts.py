from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_file: str
    section: str
    chunk_id: str = ""
    relevance_score: float = 0.0
    excerpt: str = ""


class TriageDecision(BaseModel):
    """Structured routing decision returned by the Supervisor Agent."""
    next_agent: Literal["billing_agent", "tech_agent", "human_review", "finalize"] = Field(
        description="Which specialist handles the next step, or finalize if all parts are solved."
    )
    reason: str = Field(description="Concise 1-sentence justification for this handoff.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score from 0.0 to 1.0.")
    risk_flag: bool = Field(
        default=False,
        description="True for refunds > $100, account deletion, security issues, or legal threats."
    )
    subtask_instruction: str = Field(
        default="",
        description="Focused instruction telling the next specialist exactly what part to solve."
    )


class SpecialistDraft(BaseModel):
    """Structured summary emitted by a Specialist Agent after calling tools."""
    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool = False
    escalation_reason: Optional[str] = None
    refund_amount_usd: float = 0.0