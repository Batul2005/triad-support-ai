from langgraph.checkpoint.postgres import PostgresSaver
from app.config import get_settings
from app.db.database import get_db, init_app_tables
from app.db.models import Customer, Invoice
from app.memory.vector_store import ingest_kb_directory


def run_seed():
    init_app_tables()
    settings = get_settings()

    # Initialize LangGraph checkpoint tables once!
    with PostgresSaver.from_conn_string(
        settings.postgres_checkpoint_uri
    ) as cp:
        cp.setup()

    with get_db() as db:
        if not db.query(Customer).first():
            alice = Customer(
                email="alice@acme.io", name="Alice Chen",
                plan_tier="Pro"
            )
            bob = Customer(
                email="bob@startup.dev", name="Bob Patel",
                plan_tier="Team Annual"
            )
            db.add_all([alice, bob])
            db.flush()
            db.add_all([
                Invoice(invoice_id="INV-1001", customer_id=alice.id,
                        amount_usd=49.0, status="paid"),
                Invoice(invoice_id="INV-1002", customer_id=alice.id,
                        amount_usd=49.0, status="duplicate",
                        is_duplicate=True),
                Invoice(invoice_id="INV-2001", customer_id=bob.id,
                        amount_usd=480.0, status="paid",
                        description="Team Annual Plan"),
            ])

    chunks = ingest_kb_directory("./kb_docs")
    print(f"Seed complete! Ingested {chunks} KB chunks.")


if __name__ == "__main__":
    run_seed()