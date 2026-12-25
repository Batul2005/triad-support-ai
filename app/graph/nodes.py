import time
from langgraph.types import interrupt
from app.agents.billing_agent import run_billing_agent
from app.agents.tech_agent import run_tech_agent
from app.config import get_settings
from app.core.cost_tracker import compute_cost, compute_shadow_costs
from app.core.llm_factory import get_llm
from app.core.reliability import invoke_with_resilience
from app.db.database import get_db
from app.db.models import Escalation, HandoffLog, Ticket
from app.graph.state import GraphState
from app.memory.long_term_memory import load_customer_context
from app.memory.vector_store import save_resolved_ticket_memory
from app.schemas.contracts import TriageDecision


def _log_handoff(ticket_id: int, step_no: int, from_a: str, to_a: str,
                 reason: str, conf: float = 0.0, in_tok: int = 0,
                 out_tok: int = 0, latency_ms: int = 0, model_used: str = "") -> dict:
    """Persists EVERY agent handoff directly into PostgreSQL for audit & UI trace."""
    with get_db() as db:
        db.add(HandoffLog(
            ticket_id=ticket_id, step_no=step_no, from_agent=from_a, to_agent=to_a,
            reason=reason, confidence=conf, input_tokens=in_tok,
            output_tokens=out_tok, latency_ms=latency_ms, model_used=model_used,
        ))
    return {"step_no": step_no, "from": from_a, "to": to_a, "reason": reason, "confidence": conf}


def load_memory_node(state: GraphState) -> dict:
    ctx = load_customer_context(state["customer_email"], f"{state['subject']} {state['body']}")
    entry = _log_handoff(state["ticket_id"], 1, "system", "supervisor", "Loaded Postgres + Chroma memory.")
    return {"customer_context": ctx, "handoff_count": 1, "handoff_log": [entry]}


def supervisor_node(state: GraphState) -> dict:
    settings = get_settings()
    t0 = time.perf_counter()

    # Deterministic Safety Guardrail #1: Max-Handoff Loop Guard!
    if state.get("handoff_count", 0) >= settings.max_handoffs:
        reason = f"Hit max_handoffs={settings.max_handoffs}; escalating to prevent loop."
        entry = _log_handoff(state["ticket_id"], state["handoff_count"] + 1, "supervisor", "human_review", reason)
        return {"next_agent": "human_review", "needs_human_review": True, "escalation_reason": reason,
                "handoff_count": state["handoff_count"] + 1, "handoff_log": [entry]}

    # Deterministic Safety Guardrail #2: Specialist explicitly flagged escalation!
    if state.get("needs_human_review"):
        reason = state.get("escalation_reason") or "Specialist requested human review."
        entry = _log_handoff(state["ticket_id"], state["handoff_count"] + 1, "supervisor", "human_review", reason)
        return {"next_agent": "human_review", "handoff_count": state["handoff_count"] + 1, "handoff_log": [entry]}

    # Build Supervisor prompt showing completed work so multi-part emails get BOTH parts solved
    done = state.get("completed_agents", [])
    summaries = "\n".join([f"- {o['agent']}: {o['answer'][:280]}" for o in state.get("specialist_outputs", [])]) or "None yet."
    prompt = f"""You are CloudNote's Support Triage Supervisor.
Ticket Subject: {state['subject']}
Ticket Body: {state['body']}
Customer Context: {state.get('customer_context')}
Specialists Already Called: {done}
Specialist Findings So Far:
{summaries}

Rules:
- Route billing/invoice/refund issues to 'billing_agent' (if not already called).
- Route sync/login/503/bug/technical issues to 'tech_agent' (if not already called).
- Route security, data deletion, ownership transfer, or unclear high-risk emails to 'human_review' (risk_flag=True).
- Once ALL issues in the email have been addressed by specialists, choose 'finalize'."""

    primary = get_llm("supervisor").with_structured_output(TriageDecision)
    fallback = get_llm("supervisor", provider_override=settings.fallback_provider).with_structured_output(TriageDecision)
    decision: TriageDecision = invoke_with_resilience(
        primary_fn=lambda: primary.invoke(prompt),
        fallback_fn=lambda: fallback.invoke(prompt),
    )

    # Deterministic Guardrail #3: Low confidence or risk_flag ALWAYS escalates!
    target = decision.next_agent
    esc_reason = state.get("escalation_reason", "")
    if decision.risk_flag or decision.confidence < settings.confidence_threshold:
        target = "human_review"
        esc_reason = f"Guardrail triggered (conf={decision.confidence:.2f}, risk={decision.risk_flag}): {decision.reason}"

    step = state.get("handoff_count", 0) + 1
    latency_ms = int((time.perf_counter() - t0) * 1000)
    in_tok, out_tok = max(1, len(prompt) // 4), max(1, len(decision.model_dump_json()) // 4)
    entry = _log_handoff(state["ticket_id"], step, "supervisor", target, decision.reason,
                         decision.confidence, in_tok, out_tok, latency_ms,
                         f"{settings.llm_provider}:{settings.ollama_supervisor_model}")

    return {
        "next_agent": target,
        "subtask_instruction": decision.subtask_instruction or state["body"],
        "confidence": decision.confidence,
        "needs_human_review": (target == "human_review"),
        "escalation_reason": esc_reason,
        "handoff_count": step,
        "total_input_tokens": state.get("total_input_tokens", 0) + in_tok,
        "total_output_tokens": state.get("total_output_tokens", 0) + out_tok,
        "handoff_log": [entry],
    }


def _run_specialist(state: GraphState, agent_name: str, fn) -> dict:
    task = (f"Customer email: {state['customer_email']} | Plan: {state['customer_context'].get('plan')}\n"
            f"Invoices: {state['customer_context'].get('invoices')}\n"
            f"Focus Task: {state.get('subtask_instruction') or state['body']}")
    res = fn(task)
    draft, cites, tel = res["draft"], res["citations"], res["telemetry"]
    settings = get_settings()

    # Enforce hard $100 auto-refund policy in deterministic Python too (Defense in Depth!)
    needs_hr = draft.get("needs_human_review", False)
    esc_reason = draft.get("escalation_reason") or ""
    if draft.get("refund_amount_usd", 0) > settings.auto_refund_limit_usd:
        needs_hr = True
        esc_reason = f"Refund ${draft['refund_amount_usd']:.2f} exceeds ${settings.auto_refund_limit_usd:.2f} policy limit."

    step = state.get("handoff_count", 0) + 1
    entry = _log_handoff(state["ticket_id"], step, agent_name, "supervisor",
                         f"Completed with tools={tel['tools_called']}",
                         draft.get("confidence", 0.0), tel["input_tokens"],
                         tel["output_tokens"], tel["latency_ms"], tel["model_used"])
    return {
        "completed_agents": [agent_name],
        "specialist_outputs": [{"agent": agent_name, **draft}],
        "citations": cites,
        "needs_human_review": needs_hr or state.get("needs_human_review", False),
        "escalation_reason": esc_reason or state.get("escalation_reason", ""),
        "handoff_count": step,
        "total_input_tokens": state.get("total_input_tokens", 0) + tel["input_tokens"],
        "total_output_tokens": state.get("total_output_tokens", 0) + tel["output_tokens"],
        "handoff_log": [entry],
    }


def billing_node(state: GraphState) -> dict:
    return _run_specialist(state, "billing_agent", run_billing_agent)


def tech_node(state: GraphState) -> dict:
    return _run_specialist(state, "tech_agent", run_tech_agent)


def human_review_node(state: GraphState) -> dict:
    """
    PAUSES execution durably in PostgreSQL via LangGraph interrupt()!
    NOTE: Everything BEFORE interrupt() may re-run on resume, so keep DB write idempotent.
    """
    draft = "\n\n".join([f"[{o['agent']}] {o['answer']}" for o in state.get("specialist_outputs", [])])
    reason = state.get("escalation_reason") or "Low confidence or high-risk action."

    # Idempotent check: create Escalation row only if one doesn't already exist for this ticket
    with get_db() as db:
        ticket = db.query(Ticket).filter(Ticket.id == state["ticket_id"]).first()
        if ticket:
            ticket.status = "escalated"
        existing = db.query(Escalation).filter(
            Escalation.ticket_id == state["ticket_id"], Escalation.status == "pending"
        ).first()
        if not existing:
            db.add(Escalation(ticket_id=state["ticket_id"], reason=reason, proposed_reply=draft))

    # --- EXECUTION FREEZES HERE UNTIL HUMAN RESUMES WITH Command(resume=...) ---
    decision = interrupt({
        "ticket_id": state["ticket_id"],
        "reason": reason,
        "proposed_reply": draft,
        "options": ["approve", "edit", "reject"],
    })
    return {"human_decision": decision}


def finalize_node(state: GraphState) -> dict:
    """Saves final reply, citations, real + shadow cost, and embeds memory into ChromaDB."""
    human = state.get("human_decision") or {}
    if human:
        if human.get("decision") == "reject":
            reply = f"A support manager reviewed your request and could not approve it. Note: {human.get('note', '')}"
        elif human.get("decision") == "edit":
            reply = human.get("edited_reply", "")
        else:
            reply = human.get("edited_reply") or "\n\n".join(
                [o["answer"] for o in state.get("specialist_outputs", [])]
            )
    else:
        outputs = state.get("specialist_outputs", [])
        reply = "\n\n".join([f"**{o['agent'].replace('_',' ').title()}:**\n{o['answer']}" for o in outputs])

    # Deduplicate citations by chunk_id
    seen, unique_cites = set(), []
    for c in state.get("citations", []):
        cid = c.get("chunk_id") or c.get("excerpt", "")[:40]
        if cid not in seen:
            seen.add(cid)
            unique_cites.append(c)

    in_t = state.get("total_input_tokens", 0)
    out_t = state.get("total_output_tokens", 0)
    actual_cost = compute_cost(in_t, out_t, get_settings().llm_provider)
    shadows = compute_shadow_costs(in_t, out_t)

    with get_db() as db:
        t = db.query(Ticket).filter(Ticket.id == state["ticket_id"]).first()
        if t:
            t.status = "resolved"
            t.final_reply = reply
            t.citations_json = unique_cites
            t.confidence = state.get("confidence", 0.0)
            t.total_input_tokens = in_t
            t.total_output_tokens = out_t
            t.actual_cost_usd = actual_cost
            t.shadow_costs_json = shadows

    # Write resolved ticket back into ChromaDB so future tickets get smarter!
    save_resolved_ticket_memory(state["ticket_id"], state["subject"], reply[:500])
    return {"final_reply": reply}