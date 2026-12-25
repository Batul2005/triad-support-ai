import json
from langchain_core.tools import tool
from app.config import get_settings
from app.db.database import get_db
from app.db.models import Invoice
from app.memory.vector_store import search_kb


@tool
def lookup_invoice(invoice_id: str) -> str:
    """Look up a customer invoice in PostgreSQL by ID
    (for example INV-1002). Returns JSON."""
    with get_db() as db:
        inv = db.query(Invoice).filter(
            Invoice.invoice_id == invoice_id.strip().upper()
        ).first()
        if not inv:
            return json.dumps({"found": False,
                               "invoice_id": invoice_id})
        return json.dumps({
            "found": True,
            "invoice_id": inv.invoice_id,
            "amount_usd": inv.amount_usd,
            "status": inv.status,
            "is_duplicate": inv.is_duplicate,
            "description": inv.description,
        })


@tool
def check_refund_eligibility(
    amount_usd: float, is_duplicate: bool
) -> str:
    """Check whether a refund can be auto-drafted or
    MUST be escalated to a human manager."""
    limit = get_settings().auto_refund_limit_usd
    if amount_usd > limit:
        return json.dumps({
            "eligible_auto": False,
            "requires_human": True,
            "reason": f"Amount ${amount_usd:.2f} exceeds "
                      f"auto-limit ${limit:.2f} (§2.2)."
        })
    if is_duplicate:
        return json.dumps({
            "eligible_auto": True,
            "requires_human": False,
            "reason": "Duplicate charge <= $100 eligible "
                      "for auto-refund (§2.1)."
        })
    return json.dumps({
        "eligible_auto": False,
        "requires_human": True,
        "reason": "Non-duplicate refund needs human review."
    })


@tool
def search_billing_kb(query: str) -> str:
    """Search official CloudNote billing policy docs.
    Returns JSON array of chunks with citations."""
    hits = search_kb(query=query, domain="billing", top_k=3)
    return json.dumps(hits)