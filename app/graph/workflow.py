from langgraph.graph import END, START, StateGraph
from app.graph.nodes import (
    billing_node, finalize_node, human_review_node,
    load_memory_node, supervisor_node, tech_node,
)
from app.graph.state import GraphState


def route_from_supervisor(state: GraphState) -> str:
    target = state.get("next_agent", "finalize")
    if target in ("billing_agent", "tech_agent", "human_review", "finalize"):
        return target
    return "finalize"


def build_graph(checkpointer=None):
    builder = StateGraph(GraphState)

    builder.add_node("load_memory", load_memory_node)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("billing_agent", billing_node)
    builder.add_node("tech_agent", tech_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "supervisor")

    builder.add_conditional_edges("supervisor", route_from_supervisor, {
        "billing_agent": "billing_agent",
        "tech_agent": "tech_agent",
        "human_review": "human_review",
        "finalize": "finalize",
    })

    # Crucial loop: specialists return to Supervisor to check for remaining sub-tasks!
    builder.add_edge("billing_agent", "supervisor")
    builder.add_edge("tech_agent", "supervisor")
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)