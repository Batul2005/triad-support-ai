import json
from langchain_core.tools import tool
from app.memory.vector_store import search_kb, search_similar_tickets

# Realistic live service monitor snapshot (swap for real HTTP health API later!)
SERVICE_STATUS = {
    "sync": {
        "status": "degraded",
        "code": 503,
        "note": "High queue latency on Sync API cluster us-east; ETA 15 min."
    },
    "auth": {
        "status": "operational",
        "code": 200,
        "note": "Login & SSO operating normally."
    },
    "billing_api": {
        "status": "operational",
        "code": 200,
        "note": "Stripe webhook gateway healthy."
    },
}


@tool
def check_service_status(service_name: str) -> str:
    """Check live health status of a CloudNote service:
    'sync', 'auth', or 'billing_api'."""
    key = service_name.strip().lower()
    for name, info in SERVICE_STATUS.items():
        if name in key or key in name:
            return json.dumps({"service": name, **info})
    return json.dumps({"service": key, "status": "unknown",
                       "note": "Valid services: sync, auth, billing_api."})


@tool
def search_tech_docs(query: str) -> str:
    """Search official CloudNote technical troubleshooting
    guide. Returns JSON array with section citations."""
    hits = search_kb(query=query, domain="tech", top_k=3)
    return json.dumps(hits)


@tool
def lookup_past_tickets(query: str) -> str:
    """Search past resolved support tickets in ChromaDB
    for similar technical fixes."""
    hits = search_similar_tickets(query=query, top_k=2)
    return json.dumps(hits)