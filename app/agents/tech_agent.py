from app.agents.runner import run_specialist_loop
from app.core.llm_factory import get_llm
from app.schemas.contracts import SpecialistDraft
from app.tools.tech_tools import (
    check_service_status,
    lookup_past_tickets,
    search_tech_docs,
)

TECH_PROMPT = """You are CloudNote's Technical Specialist.
Rules:
1. ALWAYS call search_tech_docs for technical issues.
2. If the user mentions sync, login/SSO, or errors,
   call check_service_status ('sync' or 'auth').
3. Optionally call lookup_past_tickets for similar bugs.
4. Cite guide sections like [tech_troubleshooting.md §1.1].
5. If user asks for data deletion, security takeover,
   or ownership transfer, flag human review immediately!"""


def run_tech_agent(task_prompt: str) -> dict:
    tools = [check_service_status, search_tech_docs,
             lookup_past_tickets]
    raw_reply, citations, tel = run_specialist_loop(
        system_prompt=TECH_PROMPT,
        user_task=task_prompt,
        tools=tools,
    )
    try:
        struct_llm = get_llm("specialist").with_structured_output(
            SpecialistDraft
        )
        draft = struct_llm.invoke(
            f"Extract structured tech result from:\n{raw_reply}"
        )
    except Exception:
        draft = SpecialistDraft(
            answer=raw_reply, confidence=0.65,
            needs_human_review=True,
            escalation_reason="Structured parse fallback."
        )
    return {"draft": draft.model_dump(),
            "citations": citations, "telemetry": tel}