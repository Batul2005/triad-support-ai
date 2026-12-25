import operator
from typing import Annotated, Any, Dict, List, TypedDict


class GraphState(TypedDict):
    ticket_id: int
    customer_email: str
    subject: str
    body: str

    # Loaded from Postgres + ChromaDB
    customer_context: Dict[str, Any]

    # Supervisor routing control
    next_agent: str
    subtask_instruction: str
    handoff_count: int
    completed_agents: Annotated[List[str], operator.add]

    # Specialist findings (accumulated across multi-part emails!)
    specialist_outputs: Annotated[List[Dict[str, Any]], operator.add]
    citations: Annotated[List[Dict[str, Any]], operator.add]

    # Escalation & Final Output
    needs_human_review: bool
    escalation_reason: str
    human_decision: Dict[str, Any]
    final_reply: str
    confidence: float

    # Telemetry & Audit
    total_input_tokens: int
    total_output_tokens: int
    handoff_log: Annotated[List[Dict[str, Any]], operator.add]