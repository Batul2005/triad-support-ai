from typing import Dict, Tuple

# Reference rates per 1,000,000 tokens (input, output) in USD — update anytime!
PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "ollama": (0.00, 0.00),                  # 100% Free local hardware!
    "gemini_free": (0.00, 0.00),             # Free tier (rate-limited)
    "gpt-4o-mini": (0.15, 0.60),             # Shadow benchmark: budget cloud router
    "gpt-4o": (2.50, 10.00),                 # Shadow benchmark: flagship OpenAI
    "claude-sonnet": (3.00, 15.00),          # Shadow benchmark: flagship Anthropic
}


def extract_token_usage(ai_message, prompt_text: str = "") -> Tuple[int, int]:
    """Reads real usage_metadata if present, otherwise estimates ~4 chars/token."""
    meta = getattr(ai_message, "usage_metadata", None) or {}
    in_tok = int(meta.get("input_tokens") or 0)
    out_tok = int(meta.get("output_tokens") or 0)
    if in_tok == 0 and prompt_text:
        in_tok = max(1, len(prompt_text) // 4)
    if out_tok == 0:
        content = str(getattr(ai_message, "content", "") or "")
        out_tok = max(1, len(content) // 4) if content else 0
    return in_tok, out_tok


def compute_cost(in_tokens: int, out_tokens: int, model_key: str) -> float:
    p_in, p_out = PRICING_PER_1M.get(model_key, (0.0, 0.0))
    return round((in_tokens / 1_000_000) * p_in + (out_tokens / 1_000_000) * p_out, 6)


def compute_shadow_costs(in_tokens: int, out_tokens: int) -> Dict[str, float]:
    """Estimates what this exact request would cost on major paid APIs."""
    return {
        "gpt-4o-mini": compute_cost(in_tokens, out_tokens, "gpt-4o-mini"),
        "gpt-4o": compute_cost(in_tokens, out_tokens, "gpt-4o"),
        "claude-sonnet": compute_cost(in_tokens, out_tokens, "claude-sonnet"),
    }