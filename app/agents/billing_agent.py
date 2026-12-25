from app.agents.runner import run_specialist_loop
from app.core.llm_factory import get_llm
from app.schemas.contracts import SpecialistDraft
from app.tools.billing_tools import (
    check_refund_eligibility,
    lookup_invoice,
    search_billing_kb,
)

BILLING_PROMPT = """You are CloudNote's Billing Specialist.
Rules:
1. ALWAYS call search_billing_kb before citing policy.
2. If an invoice ID (e.g. INV-1002) is mentioned,
   call lookup_invoice first.
3. If a refund is requested, call
   check_refund_eligibility with exact amount.
4. Cite policy sections like [billing_policy.md §2.1].
5. Never approve refunds over $100 without flagging
   human review! Be concise and polite."""


def run_billing_agent(task_prompt: str) -> dict:
    tools = [lookup_invoice, check_refund_eligibility,
             search_billing_kb]
    raw_reply, citations, tel = run_specialist_loop(
        system_prompt=BILLING_PROMPT,
        user_task=task_prompt,
        tools=tools,
    )
    # Step 2: Clean structured extraction (safe for Ollama!)
    try:
        struct_llm = get_llm("specialist").with_structured_output(
            SpecialistDraft
        )
        draft = struct_llm.invoke(
            f"Extract structured billing result from:\n{raw_reply}"
        )
    except Exception:
        draft = SpecialistDraft(
            answer=raw_reply, confidence=0.65,
            needs_human_review=True,
            escalation_reason="Structured parse fallback."
        )
    return {"draft": draft.model_dump(),
            "citations": citations, "telemetry": tel}