"""Tests for token-budget CLI."""

import json
import pytest
from click.testing import CliRunner

from token_budget.cli import main
from token_budget.tokenizers import count_tokens, count_conversation_tokens
from token_budget.pricing import get_price, estimate_cost, MODELS


@pytest.fixture
def runner():
    return CliRunner()


class TestTokenCounting:
    def test_count_tokens_basic(self):
        """Test basic token counting."""
        tokens = count_tokens("Hello, world!", model="gpt-4o")
        assert tokens > 0
        assert tokens < 10  # Should be around 4 tokens

    def test_count_tokens_empty(self):
        """Test empty string."""
        tokens = count_tokens("", model="gpt-4o")
        assert tokens == 0

    def test_count_tokens_different_models(self):
        """Test that different models may give different counts."""
        text = "Hello, world!"
        gpt4_tokens = count_tokens(text, model="gpt-4o")
        claude_tokens = count_tokens(text, model="claude-3-sonnet")
        # Both should be reasonable counts
        assert 1 <= gpt4_tokens <= 10
        assert 1 <= claude_tokens <= 10

    def test_count_conversation_tokens(self):
        """Test conversation token counting."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there! How can I help you?"},
            {"role": "user", "content": "What is 2+2?"},
        ]
        input_tokens, output_tokens = count_conversation_tokens(messages)
        assert input_tokens > 0
        assert output_tokens > 0


class TestPricing:
    def test_get_price_known_model(self):
        """Test getting price for known model."""
        pricing = get_price("gpt-4o")
        assert pricing is not None
        assert pricing.input_per_million > 0
        assert pricing.output_per_million > 0

    def test_get_price_unknown_model(self):
        """Test getting price for unknown model."""
        pricing = get_price("unknown-model-xyz")
        assert pricing is None

    def test_estimate_cost(self):
        """Test cost estimation."""
        cost = estimate_cost("gpt-4o", input_tokens=1000, output_tokens=500)
        assert cost is not None
        assert cost > 0

    def test_all_models_have_pricing(self):
        """Test that all listed models have valid pricing."""
        for model_name, pricing in MODELS.items():
            assert pricing.input_per_million >= 0
            assert pricing.output_per_million >= 0
            assert pricing.context_window > 0
            assert pricing.provider is not None


class TestCLI:
    def test_help(self, runner):
        """Test help output."""
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Calculate and compare token costs" in result.output

    def test_basic_text(self, runner):
        """Test basic text input."""
        result = runner.invoke(main, ["Hello, world!"])
        assert result.exit_code == 0
        assert "Token Budget" in result.output

    def test_json_output(self, runner):
        """Test JSON output."""
        result = runner.invoke(main, ["--json-output", "Hello"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert isinstance(data, list)
        assert len(data) > 0
        assert "model" in data[0]
        assert "input_tokens" in data[0]

    def test_models_command(self, runner):
        """Test models listing."""
        result = runner.invoke(main, ["models"])
        assert result.exit_code == 0
        assert "gpt-4o" in result.output

    def test_providers_command(self, runner):
        """Test providers listing."""
        result = runner.invoke(main, ["providers"])
        assert result.exit_code == 0
        assert "openai" in result.output
        assert "anthropic" in result.output

    def test_provider_filter(self, runner):
        """Test provider filtering."""
        result = runner.invoke(main, ["--provider", "anthropic", "Hello"])
        assert result.exit_code == 0
        assert "claude" in result.output.lower()

    def test_stdin_input(self, runner):
        """Test reading from stdin."""
        result = runner.invoke(main, ["-"], input="Hello from stdin")
        assert result.exit_code == 0


class TestConversationCommand:
    def test_conversation_file(self, runner, tmp_path):
        """Test conversation analysis."""
        # Create a test conversation file
        conv_file = tmp_path / "conversation.json"
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How can I help?"},
        ]
        conv_file.write_text(json.dumps(messages))

        result = runner.invoke(main, ["conversation", str(conv_file)])
        assert result.exit_code == 0
        assert "Messages" in result.output
        assert "2" in result.output  # 2 messages
