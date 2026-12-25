from sqlalchemy import select
from app.db.database import get_db
from app.db.models import Customer, Invoice, Ticket
from app.memory.vector_store import search_similar_tickets


def load_customer_context(email: str, query: str) -> dict:
    with get_db() as db:
        customer = db.execute(
            select(Customer).where(Customer.email == email)
        ).scalar_one_or_none()
        if not customer:
            return {"known": False, "plan": "Unknown",
                    "invoices": [], "past_tickets": [],
                    "similar_cases": search_similar_tickets(query)}

        invoices = [
            {"invoice_id": inv.invoice_id,
             "amount_usd": inv.amount_usd,
             "status": inv.status,
             "is_duplicate": inv.is_duplicate}
            for inv in customer.invoices
        ]
        recent = db.execute(
            select(Ticket)
            .where(Ticket.customer_id == customer.id)
            .order_by(Ticket.created_at.desc()).limit(3)
        ).scalars().all()
        past_summary = [f"#{t.id}: {t.subject} ({t.status})" for t in recent]

        return {
            "known": True,
            "customer_id": customer.id,
            "name": customer.name,
            "plan": customer.plan_tier,
            "invoices": invoices,
            "past_tickets": past_summary,
            "similar_cases": search_similar_tickets(query),
        }