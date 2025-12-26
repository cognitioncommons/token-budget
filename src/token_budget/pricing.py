"""
LLM pricing data and cost estimation.

Prices are in USD per 1 million tokens.
Last updated: December 2024
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelPricing:
    """Pricing for a specific model."""
    input_per_million: float
    output_per_million: float
    context_window: int
    provider: str

    def cost_for_tokens(self, input_tokens: int, output_tokens: int = 0) -> float:
        """Calculate cost for given token counts."""
        input_cost = (input_tokens / 1_000_000) * self.input_per_million
        output_cost = (output_tokens / 1_000_000) * self.output_per_million
        return input_cost + output_cost


# Pricing data: USD per 1M tokens
# Sources: Official provider pricing pages as of December 2024
MODELS: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-4o": ModelPricing(2.50, 10.00, 128_000, "openai"),
    "gpt-4o-mini": ModelPricing(0.15, 0.60, 128_000, "openai"),
    "gpt-4-turbo": ModelPricing(10.00, 30.00, 128_000, "openai"),
    "gpt-4": ModelPricing(30.00, 60.00, 8_192, "openai"),
    "gpt-3.5-turbo": ModelPricing(0.50, 1.50, 16_385, "openai"),
    "o1": ModelPricing(15.00, 60.00, 200_000, "openai"),
    "o1-mini": ModelPricing(3.00, 12.00, 128_000, "openai"),

    # Anthropic
    "claude-3-opus": ModelPricing(15.00, 75.00, 200_000, "anthropic"),
    "claude-3-sonnet": ModelPricing(3.00, 15.00, 200_000, "anthropic"),
    "claude-3-haiku": ModelPricing(0.25, 1.25, 200_000, "anthropic"),
    "claude-3.5-sonnet": ModelPricing(3.00, 15.00, 200_000, "anthropic"),
    "claude-3.5-haiku": ModelPricing(0.80, 4.00, 200_000, "anthropic"),

    # Google
    "gemini-1.5-pro": ModelPricing(1.25, 5.00, 2_000_000, "google"),
    "gemini-1.5-flash": ModelPricing(0.075, 0.30, 1_000_000, "google"),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40, 1_000_000, "google"),

    # Mistral
    "mistral-large": ModelPricing(2.00, 6.00, 128_000, "mistral"),
    "mistral-small": ModelPricing(0.20, 0.60, 128_000, "mistral"),
    "mistral-nemo": ModelPricing(0.15, 0.15, 128_000, "mistral"),
    "codestral": ModelPricing(0.20, 0.60, 256_000, "mistral"),

    # Cohere
    "command-r-plus": ModelPricing(2.50, 10.00, 128_000, "cohere"),
    "command-r": ModelPricing(0.15, 0.60, 128_000, "cohere"),

    # Meta (via various providers - approximate)
    "llama-3.1-405b": ModelPricing(3.00, 3.00, 128_000, "meta"),
    "llama-3.1-70b": ModelPricing(0.80, 0.80, 128_000, "meta"),
    "llama-3.1-8b": ModelPricing(0.10, 0.10, 128_000, "meta"),

    # DeepSeek
    "deepseek-v3": ModelPricing(0.27, 1.10, 64_000, "deepseek"),
    "deepseek-chat": ModelPricing(0.14, 0.28, 64_000, "deepseek"),
}

# Provider groupings
PROVIDERS = {
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo", "o1", "o1-mini"],
    "anthropic": ["claude-3-opus", "claude-3-sonnet", "claude-3-haiku", "claude-3.5-sonnet", "claude-3.5-haiku"],
    "google": ["gemini-1.5-pro", "gemini-1.5-flash", "gemini-2.0-flash"],
    "mistral": ["mistral-large", "mistral-small", "mistral-nemo", "codestral"],
    "cohere": ["command-r-plus", "command-r"],
    "meta": ["llama-3.1-405b", "llama-3.1-70b", "llama-3.1-8b"],
    "deepseek": ["deepseek-v3", "deepseek-chat"],
}


def get_price(model: str) -> Optional[ModelPricing]:
    """Get pricing for a model."""
    # Normalize model name
    model_lower = model.lower().replace("_", "-")

    # Direct match
    if model_lower in MODELS:
        return MODELS[model_lower]

    # Partial match
    for name, pricing in MODELS.items():
        if model_lower in name or name in model_lower:
            return pricing

    return None


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int = 0,
) -> Optional[float]:
    """Estimate cost for a given model and token counts."""
    pricing = get_price(model)
    if pricing is None:
        return None
    return pricing.cost_for_tokens(input_tokens, output_tokens)


def list_models(provider: Optional[str] = None) -> list[str]:
    """List available models, optionally filtered by provider."""
    if provider:
        return PROVIDERS.get(provider.lower(), [])
    return list(MODELS.keys())
