import json
import time
from typing import Any, Dict, List, Tuple
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from app.core.cost_tracker import extract_token_usage
from app.core.llm_factory import get_llm
from app.core.reliability import invoke_with_resilience
from app.config import get_settings


def run_specialist_loop(
    system_prompt: str,
    user_task: str,
    tools: list,
    max_tool_rounds: int = 3,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Runs a clean ReAct-style tool loop:
      1. LLM decides whether to call tools or write final reply
      2. Python executes requested tools & harvests KB citations
      3. Returns (final_text, citations_list, telemetry_dict)
    """
    t0 = time.perf_counter()
    settings = get_settings()
    primary_llm = get_llm("specialist").bind_tools(tools)
    fallback_llm = get_llm("specialist", provider_override=settings.fallback_provider).bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_task)]
    total_in, total_out = 0, 0
    citations: List[Dict[str, Any]] = []
    tools_called: List[str] = []

    final_text = ""
    for _ in range(max_tool_rounds):
        ai_msg = invoke_with_resilience(
            primary_fn=lambda: primary_llm.invoke(messages),
            fallback_fn=lambda: fallback_llm.invoke(messages),
        )
        i_tok, o_tok = extract_token_usage(ai_msg, user_task)
        total_in += i_tok
        total_out += o_tok
        messages.append(ai_msg)

        if not getattr(ai_msg, "tool_calls", None):
            final_text = str(ai_msg.content)
            break

        for tc in ai_msg.tool_calls:
            t_name = tc["name"]
            t_args = tc.get("args", {})
            tools_called.append(f"{t_name}({t_args})")
            tool_fn = tool_map.get(t_name)
            try:
                obs = tool_fn.invoke(t_args) if tool_fn else json.dumps({"error": f"Unknown tool {t_name}"})
            except Exception as exc:
                obs = json.dumps({"error": str(exc)})

            # Automatically collect provenance citations from KB search tools!
            if t_name in ("search_billing_kb", "search_tech_docs"):
                try:
                    parsed = json.loads(obs)
                    if isinstance(parsed, list):
                        citations.extend(parsed)
                except Exception:
                    pass

            messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))

    if not final_text:
        final_text = "Reached tool-call limit; please review tool findings manually."

    latency_ms = int((time.perf_counter() - t0) * 1000)
    telemetry = {
        "input_tokens": total_in,
        "output_tokens": total_out,
        "latency_ms": latency_ms,
        "tools_called": tools_called,
        "model_used": f"{settings.llm_provider}:{settings.ollama_specialist_model}",
    }
    return final_text, citations, telemetry