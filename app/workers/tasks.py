import traceback
from datetime import datetime, timezone
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from app.config import get_settings
from app.db.database import get_db
from app.db.models import Escalation, FailedJob, Ticket
from app.graph.workflow import build_graph
from app.workers.celery_app import celery_app


def _record_dead_letter(ticket_id: int, task_name: str, exc: Exception, retries: int) -> None:
    """Dead-Letter Queue (DLQ): persist exhausted failures in Postgres for human triage."""
    with get_db() as db:
        db.add(FailedJob(
            ticket_id=ticket_id,
            task_name=task_name,
            error_message=str(exc),
            traceback_text=traceback.format_exc()[:4000],
            retries_attempted=retries,
        ))
        t = db.query(Ticket).filter(Ticket.id == ticket_id).first()
        if t:
            t.status = "failed"


@celery_app.task(bind=True, max_retries=3, default_retry_delay=5)
def process_ticket_task(self, ticket_id: int) -> dict:
    """Runs the LangGraph Triad workflow for a newly submitted ticket."""
    settings = get_settings()
    try:
        with get_db() as db:
            ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
            if not ticket:
                return {"error": f"Ticket {ticket_id} not found"}
            ticket.status = "running"
            email = ticket.customer.email
            subject = ticket.subject
            body = ticket.body
            thread_id = ticket.thread_id

        initial_state = {
            "ticket_id": ticket_id,
            "customer_email": email,
            "subject": subject,
            "body": body,
            "customer_context": {},
            "next_agent": "",
            "subtask_instruction": "",
            "handoff_count": 0,
            "completed_agents": [],
            "specialist_outputs": [],
            "citations": [],
            "needs_human_review": False,
            "escalation_reason": "",
            "human_decision": {},
            "final_reply": "",
            "confidence": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "handoff_log": [],
        }
        config = {"configurable": {"thread_id": thread_id}}

        with PostgresSaver.from_conn_string(settings.postgres_checkpoint_uri) as checkpointer:
            graph = build_graph(checkpointer=checkpointer)
            graph.invoke(initial_state, config=config)

            # Check if execution paused at interrupt()
            snapshot = graph.get_state(config)
            if snapshot.tasks and any(t.interrupts for t in snapshot.tasks):
                return {"ticket_id": ticket_id, "status": "escalated"}
            return {"ticket_id": ticket_id, "status": "resolved"}

    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5 * (2 ** self.request.retries))
        _record_dead_letter(ticket_id, "process_ticket_task", exc, self.request.retries)
        raise


@celery_app.task(bind=True, max_retries=2, default_retry_delay=3)
def resume_ticket_task(self, ticket_id: int, decision: str,
                       edited_reply: str = "", reviewer_note: str = "") -> dict:
    """Resumes a paused LangGraph checkpoint using Command(resume=...)."""
    settings = get_settings()
    try:
        with get_db() as db:
            ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
            if not ticket:
                return {"error": f"Ticket {ticket_id} not found"}
            thread_id = ticket.thread_id
            esc = db.query(Escalation).filter(
                Escalation.ticket_id == ticket_id, Escalation.status == "pending"
            ).first()
            if esc:
                esc.status = decision
                esc.reviewer_note = reviewer_note
                esc.resolved_at = datetime.now(timezone.utc)

        payload = {"decision": decision, "edited_reply": edited_reply, "note": reviewer_note}
        config = {"configurable": {"thread_id": thread_id}}

        with PostgresSaver.from_conn_string(settings.postgres_checkpoint_uri) as checkpointer:
            graph = build_graph(checkpointer=checkpointer)
            graph.invoke(Command(resume=payload), config=config)

        return {"ticket_id": ticket_id, "status": "resolved", "human_decision": decision}
    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=4)
        _record_dead_letter(ticket_id, "resume_ticket_task", exc, self.request.retries)
        raise