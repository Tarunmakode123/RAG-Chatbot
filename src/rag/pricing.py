"""Centralized tiered model pricing catalog and billable token cost calculator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ReasoningPricingTreatment = Literal[
    "output_rate",
    "included_in_output",
    "not_applicable",
    "unknown",
]

PricingTier = Literal["free", "standard"]


@dataclass(frozen=True)
class ModelPricing:
    """Authoritative per-model pricing specification for a specific billing tier."""

    provider: str
    model_name: str
    model_role: Literal["embedding", "generator"]
    pricing_tier: str
    input_price_per_1m: float | None
    output_price_per_1m: float | None
    reasoning_pricing_treatment: ReasoningPricingTreatment
    cached_input_price_per_1m: float | None
    effective_date: str
    currency: str = "USD"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_pricing_tier(pricing_tier: str | None) -> str:
    """Normalize tier aliases ('free', 'standard', 'standard_paid', 'paid') into canonical keys."""
    raw = (pricing_tier or "standard").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in {"free", "free_tier"}:
        return "free"
    if raw in {"standard", "standard_paid", "paid", "paid_tier"}:
        return "standard"
    return raw


# Standard Paid Tier pricing registry (verified against ai.google.dev pricing schedule).
MODEL_PRICING_CATALOG: dict[str, ModelPricing] = {
    "gemini-2.5-flash": ModelPricing(
        provider="google",
        model_name="gemini-2.5-flash",
        model_role="generator",
        pricing_tier="standard",
        input_price_per_1m=0.30,
        output_price_per_1m=2.50,
        # Gemini API exposes candidatesTokenCount (visible) and thoughtsTokenCount (reasoning)
        # separately and bills both once at the output token rate.
        reasoning_pricing_treatment="output_rate",
        cached_input_price_per_1m=0.03,
        effective_date="2025-06-17",
        currency="USD",
    ),
    "gemini-2.5-flash-lite": ModelPricing(
        provider="google",
        model_name="gemini-2.5-flash-lite",
        model_role="generator",
        pricing_tier="standard",
        input_price_per_1m=0.10,
        output_price_per_1m=0.40,
        reasoning_pricing_treatment="output_rate",
        cached_input_price_per_1m=0.01,
        effective_date="2025-07-22",
        currency="USD",
    ),
    "gemini-2.0-flash": ModelPricing(
        provider="google",
        model_name="gemini-2.0-flash",
        model_role="generator",
        pricing_tier="standard",
        input_price_per_1m=0.10,
        output_price_per_1m=0.40,
        reasoning_pricing_treatment="not_applicable",
        cached_input_price_per_1m=0.025,
        effective_date="2025-02-01",
        currency="USD",
    ),
    "gemini-embedding-001": ModelPricing(
        provider="google",
        model_name="gemini-embedding-001",
        model_role="embedding",
        pricing_tier="standard",
        input_price_per_1m=0.15,
        output_price_per_1m=None,
        reasoning_pricing_treatment="not_applicable",
        cached_input_price_per_1m=None,
        effective_date="2025-05-01",
        currency="USD",
    ),
}

# Free Tier pricing registry ($0.00 provider spend within Google AI Studio Free Tier limits).
FREE_MODEL_PRICING_CATALOG: dict[str, ModelPricing] = {
    model_key: ModelPricing(
        provider=spec.provider,
        model_name=spec.model_name,
        model_role=spec.model_role,
        pricing_tier="free",
        input_price_per_1m=0.0,
        output_price_per_1m=None if spec.model_role == "embedding" else 0.0,
        reasoning_pricing_treatment=spec.reasoning_pricing_treatment,
        cached_input_price_per_1m=None if spec.model_role == "embedding" else 0.0,
        effective_date=spec.effective_date,
        currency=spec.currency,
    )
    for model_key, spec in MODEL_PRICING_CATALOG.items()
}

TIERED_MODEL_PRICING_CATALOG: dict[str, dict[str, ModelPricing]] = {
    "free": FREE_MODEL_PRICING_CATALOG,
    "standard": MODEL_PRICING_CATALOG,
}


def get_pricing_catalog(pricing_tier: str | None = "standard") -> dict[str, ModelPricing]:
    """Return full model pricing catalog for the specified tier ('free' or 'standard')."""
    tier = normalize_pricing_tier(pricing_tier)
    return TIERED_MODEL_PRICING_CATALOG.get(tier, {})


def get_model_pricing(
    model_name: str | None,
    *,
    pricing_tier: str | None = "standard",
    catalog: dict[str, ModelPricing] | None = None,
) -> ModelPricing | None:
    """Return exact ModelPricing entry for model & tier, or None when unavailable."""
    if not model_name:
        return None
    registry = catalog if catalog is not None else get_pricing_catalog(pricing_tier)
    normalized = model_name.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized.split("/", 1)[1]
    return registry.get(normalized)


def _unavailable_cost_payload(
    *,
    pricing_available: bool,
    cost_status: str,
    resolved: ModelPricing | None,
    billable_embedding_tokens: int | None = None,
) -> dict[str, Any]:
    return {
        "pricing_available": pricing_available,
        "cost_status": cost_status,
        "currency": resolved.currency if resolved else None,
        "pricing_tier": resolved.pricing_tier if resolved else None,
        "effective_date": resolved.effective_date if resolved else None,
        "embedding_cost_usd": None,
        "non_cached_input_cost_usd": None,
        "cached_input_cost_usd": None,
        "generator_input_cost_usd": None,
        "generator_output_cost_usd": None,
        "total_cost_usd": None,
        "paid_tier_embedding_cost_usd": None,
        "paid_tier_non_cached_input_cost_usd": None,
        "paid_tier_cached_input_cost_usd": None,
        "paid_tier_generator_input_cost_usd": None,
        "paid_tier_generator_output_cost_usd": None,
        "paid_tier_estimated_cost_usd": None,
        "verified_billing_cost_usd": None,
        "billable_non_cached_input_tokens": None,
        "billable_cached_input_tokens": None,
        "billable_output_tokens": None,
        "billable_embedding_tokens": billable_embedding_tokens,
    }


def _compute_single_tier_cost(
    *,
    resolved: ModelPricing,
    api_call_type: Literal["embedding", "generator"],
    prompt_tokens: int | None,
    visible_output_tokens: int | None,
    reasoning_tokens: int | None,
    cached_content_tokens: int | None,
    embedding_tokens: int | None,
    tool_use_prompt_tokens: int | None,
) -> dict[str, Any]:
    """Calculate billable cost components for one resolved ModelPricing specification."""
    if api_call_type == "embedding":
        if resolved.input_price_per_1m is None or resolved.model_role != "embedding":
            return _unavailable_cost_payload(
                pricing_available=False,
                cost_status="pricing_unavailable",
                resolved=resolved,
                billable_embedding_tokens=embedding_tokens,
            )
        if embedding_tokens is None:
            return _unavailable_cost_payload(
                pricing_available=True,
                cost_status="incomplete_metadata",
                resolved=resolved,
                billable_embedding_tokens=None,
            )
        emb_cost = round((embedding_tokens / 1_000_000.0) * resolved.input_price_per_1m, 8)
        return {
            "pricing_available": True,
            "cost_status": "complete",
            "currency": resolved.currency,
            "pricing_tier": resolved.pricing_tier,
            "effective_date": resolved.effective_date,
            "embedding_cost_usd": emb_cost,
            "non_cached_input_cost_usd": 0.0,
            "cached_input_cost_usd": 0.0,
            "generator_input_cost_usd": 0.0,
            "generator_output_cost_usd": 0.0,
            "total_cost_usd": emb_cost,
            "verified_billing_cost_usd": None,
            "billable_non_cached_input_tokens": 0,
            "billable_cached_input_tokens": 0,
            "billable_output_tokens": 0,
            "billable_embedding_tokens": embedding_tokens,
        }

    # Generator pricing rules
    if resolved.input_price_per_1m is None or resolved.output_price_per_1m is None:
        return _unavailable_cost_payload(
            pricing_available=False,
            cost_status="pricing_unavailable",
            resolved=resolved,
        )

    if prompt_tokens is None or visible_output_tokens is None:
        res = _unavailable_cost_payload(
            pricing_available=True,
            cost_status="incomplete_metadata",
            resolved=resolved,
            billable_embedding_tokens=0,
        )
        res["embedding_cost_usd"] = 0.0
        return res

    # Cached tokens sit inside promptTokenCount in Gemini usageMetadata; separate cleanly.
    total_input_incl_tools = prompt_tokens + (tool_use_prompt_tokens or 0)
    cached_tok = max(0, cached_content_tokens or 0)
    if cached_tok > 0 and resolved.cached_input_price_per_1m is not None:
        non_cached_tok = max(0, total_input_incl_tools - cached_tok)
        cached_cost = (cached_tok / 1_000_000.0) * resolved.cached_input_price_per_1m
        non_cached_cost = (non_cached_tok / 1_000_000.0) * resolved.input_price_per_1m
        billable_cached = cached_tok
    else:
        non_cached_tok = total_input_incl_tools
        cached_cost = 0.0
        non_cached_cost = (non_cached_tok / 1_000_000.0) * resolved.input_price_per_1m
        billable_cached = 0

    gen_input_cost = non_cached_cost + cached_cost

    # Reasoning token billing treatment (never double-charge).
    incomplete_reasoning = False
    if resolved.reasoning_pricing_treatment == "included_in_output":
        billable_output = visible_output_tokens
    elif resolved.reasoning_pricing_treatment == "output_rate":
        if reasoning_tokens is None:
            billable_output = visible_output_tokens
            incomplete_reasoning = True
        else:
            billable_output = visible_output_tokens + reasoning_tokens
    else:
        billable_output = visible_output_tokens

    gen_output_cost = (billable_output / 1_000_000.0) * resolved.output_price_per_1m
    total_cost = round(gen_input_cost + gen_output_cost, 8)

    return {
        "pricing_available": True,
        "cost_status": (
            "partial_missing_reasoning"
            if incomplete_reasoning
            and (resolved.input_price_per_1m > 0 or resolved.output_price_per_1m > 0)
            else "complete"
        ),
        "currency": resolved.currency,
        "pricing_tier": resolved.pricing_tier,
        "effective_date": resolved.effective_date,
        "embedding_cost_usd": 0.0,
        "non_cached_input_cost_usd": round(non_cached_cost, 8),
        "cached_input_cost_usd": round(cached_cost, 8),
        "generator_input_cost_usd": round(gen_input_cost, 8),
        "generator_output_cost_usd": round(gen_output_cost, 8),
        "total_cost_usd": total_cost,
        "verified_billing_cost_usd": None,
        "billable_non_cached_input_tokens": non_cached_tok,
        "billable_cached_input_tokens": billable_cached,
        "billable_output_tokens": billable_output,
        "billable_embedding_tokens": 0,
    }


def calculate_api_call_cost(
    *,
    model_name: str | None,
    api_call_type: Literal["embedding", "generator"],
    prompt_tokens: int | None = None,
    visible_output_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    cached_content_tokens: int | None = None,
    embedding_tokens: int | None = None,
    tool_use_prompt_tokens: int | None = None,
    pricing_tier: str | None = "standard",
    pricing: ModelPricing | None = None,
    catalog: dict[str, ModelPricing] | None = None,
) -> dict[str, Any]:
    """Calculate active-tier cost alongside separate Standard Paid counterfactual estimate."""
    resolved = (
        pricing
        if pricing is not None
        else get_model_pricing(model_name, pricing_tier=pricing_tier, catalog=catalog)
    )
    if resolved is None:
        return _unavailable_cost_payload(
            pricing_available=False,
            cost_status="pricing_unavailable",
            resolved=None,
        )

    active = _compute_single_tier_cost(
        resolved=resolved,
        api_call_type=api_call_type,
        prompt_tokens=prompt_tokens,
        visible_output_tokens=visible_output_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_content_tokens=cached_content_tokens,
        embedding_tokens=embedding_tokens,
        tool_use_prompt_tokens=tool_use_prompt_tokens,
    )

    if pricing is not None or catalog is not None or resolved.pricing_tier == "standard":
        paid = active
    else:
        paid_spec = get_model_pricing(model_name, pricing_tier="standard")
        paid = (
            _compute_single_tier_cost(
                resolved=paid_spec,
                api_call_type=api_call_type,
                prompt_tokens=prompt_tokens,
                visible_output_tokens=visible_output_tokens,
                reasoning_tokens=reasoning_tokens,
                cached_content_tokens=cached_content_tokens,
                embedding_tokens=embedding_tokens,
                tool_use_prompt_tokens=tool_use_prompt_tokens,
            )
            if paid_spec is not None
            else _unavailable_cost_payload(
                pricing_available=False,
                cost_status="pricing_unavailable",
                resolved=None,
            )
        )

    active["paid_tier_embedding_cost_usd"] = paid.get("embedding_cost_usd")
    active["paid_tier_non_cached_input_cost_usd"] = paid.get("non_cached_input_cost_usd")
    active["paid_tier_cached_input_cost_usd"] = paid.get("cached_input_cost_usd")
    active["paid_tier_generator_input_cost_usd"] = paid.get("generator_input_cost_usd")
    active["paid_tier_generator_output_cost_usd"] = paid.get("generator_output_cost_usd")
    active["paid_tier_estimated_cost_usd"] = paid.get("total_cost_usd")
    return active
