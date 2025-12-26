"""
Token counting for different LLM providers.

Uses tiktoken for accurate OpenAI counts, with approximations for other providers.
"""

import json
from typing import Optional, Union
from functools import lru_cache

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


# Tokenizer mappings
# Note: o200k_base requires tiktoken >= 0.7.0
# Fall back to cl100k_base for compatibility
def _get_available_encoding(preferred: str, fallback: str = "cl100k_base") -> str:
    """Get encoding, falling back if preferred isn't available."""
    if not HAS_TIKTOKEN:
        return fallback
    try:
        tiktoken.get_encoding(preferred)
        return preferred
    except ValueError:
        return fallback

TIKTOKEN_MODELS = {
    # GPT-4 family
    "gpt-4": "cl100k_base",
    "gpt-4o": "cl100k_base",  # o200k_base if tiktoken >= 0.7
    "gpt-4o-mini": "cl100k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
    "o1": "cl100k_base",
    "o1-mini": "cl100k_base",
    # Embeddings
    "text-embedding-ada-002": "cl100k_base",
    "text-embedding-3-small": "cl100k_base",
    "text-embedding-3-large": "cl100k_base",
}

# Approximate chars per token for non-tiktoken models
# These are rough approximations - actual values vary by content
CHARS_PER_TOKEN = {
    "anthropic": 3.5,  # Claude models
    "google": 4.0,     # Gemini models
    "mistral": 3.8,    # Mistral models
    "cohere": 4.0,     # Command models
    "meta": 3.8,       # Llama models
    "deepseek": 3.5,   # DeepSeek models
    "default": 4.0,    # Conservative estimate
}


@lru_cache(maxsize=10)
def get_tokenizer(model: str) -> Optional[str]:
    """Get the tiktoken encoding name for a model."""
    model_lower = model.lower()

    # Direct match
    if model_lower in TIKTOKEN_MODELS:
        return TIKTOKEN_MODELS[model_lower]

    # Partial match for model families
    if "gpt-4o" in model_lower:
        return "o200k_base"
    if "gpt-4" in model_lower or "gpt-3.5" in model_lower:
        return "cl100k_base"
    if "o1" in model_lower:
        return "o200k_base"

    return None


def count_tokens_tiktoken(text: str, model: str) -> int:
    """Count tokens using tiktoken."""
    if not HAS_TIKTOKEN:
        raise ImportError("tiktoken is required for accurate OpenAI token counting")

    encoding_name = get_tokenizer(model)
    if encoding_name is None:
        # Try to get encoding for the model directly
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
    else:
        encoding = tiktoken.get_encoding(encoding_name)

    return len(encoding.encode(text))


def count_tokens_approx(text: str, provider: str = "default") -> int:
    """Approximate token count based on character ratio."""
    chars_per_token = CHARS_PER_TOKEN.get(provider, CHARS_PER_TOKEN["default"])
    return int(len(text) / chars_per_token)


def count_tokens(
    text: str,
    model: str = "gpt-4o",
    provider: Optional[str] = None,
) -> int:
    """
    Count tokens in text for a given model.

    For OpenAI models, uses tiktoken for accurate counts.
    For other providers, uses character-based approximation.

    Args:
        text: The text to count tokens for
        model: Model name (e.g., "gpt-4o", "claude-3-sonnet")
        provider: Override provider for approximation

    Returns:
        Token count (exact for OpenAI, approximate for others)
    """
    model_lower = model.lower()

    # Determine provider
    if provider is None:
        if any(x in model_lower for x in ["gpt", "o1", "davinci", "curie", "babbage", "ada"]):
            provider = "openai"
        elif "claude" in model_lower:
            provider = "anthropic"
        elif "gemini" in model_lower:
            provider = "google"
        elif "mistral" in model_lower or "codestral" in model_lower:
            provider = "mistral"
        elif "command" in model_lower:
            provider = "cohere"
        elif "llama" in model_lower:
            provider = "meta"
        elif "deepseek" in model_lower:
            provider = "deepseek"
        else:
            provider = "default"

    # Use tiktoken for OpenAI models
    if provider == "openai" and HAS_TIKTOKEN:
        return count_tokens_tiktoken(text, model)

    # Approximation for other providers
    return count_tokens_approx(text, provider)


def count_conversation_tokens(
    messages: list[dict],
    model: str = "gpt-4o",
) -> tuple[int, int]:
    """
    Count tokens in a conversation (list of messages).

    Returns:
        Tuple of (input_tokens, output_tokens)
    """
    input_tokens = 0
    output_tokens = 0

    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")

        # Handle content that might be a list (for multimodal)
        if isinstance(content, list):
            text_content = " ".join(
                item.get("text", "") for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )
        else:
            text_content = str(content)

        tokens = count_tokens(text_content, model)

        if role == "assistant":
            output_tokens += tokens
        else:
            input_tokens += tokens

        # Add overhead for message structure (approximate)
        input_tokens += 4  # role, content markers

    return input_tokens, output_tokens


def count_file_tokens(
    filepath: str,
    model: str = "gpt-4o",
) -> int:
    """Count tokens in a file."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Check if it's a conversation JSON
    if filepath.endswith(".json"):
        try:
            data = json.loads(content)
            if isinstance(data, list) and all(isinstance(m, dict) for m in data):
                if all("role" in m or "content" in m for m in data):
                    input_tok, output_tok = count_conversation_tokens(data, model)
                    return input_tok + output_tok
        except json.JSONDecodeError:
            pass

    return count_tokens(content, model)
