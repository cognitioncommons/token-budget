# token-budget

Calculate and compare token costs across LLM providers.

A simple CLI tool to count tokens and estimate costs for text across different LLM providers including OpenAI, Anthropic, Google, Mistral, and more.

## Installation

```bash
pip install token-budget
```

Or install from source:

```bash
git clone https://github.com/cognitioncommons/token-budget.git
cd token-budget
pip install -e .
```

## Usage

### Basic token counting

```bash
# Count tokens for a string
token-budget count "What is the meaning of life?"

# Count tokens from a file
token-budget count --file document.txt

# Read from stdin
echo "Hello, world!" | token-budget count -
cat myfile.txt | token-budget count -
```

### Compare providers

```bash
# Compare costs across OpenAI models
token-budget count --provider openai "Hello world"

# Compare multiple providers
token-budget count --provider openai --provider anthropic "Hello world"

# Specify a particular model
token-budget count --model claude-3.5-sonnet "Hello world"
```

### Analyze conversations

```bash
# Analyze a conversation JSON file
token-budget conversation messages.json

# The file should be a list of messages:
# [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}]
```

### List models and pricing

```bash
# List all available models
token-budget models

# Filter by provider
token-budget models --provider anthropic

# List providers
token-budget providers
```

### Output as JSON

```bash
token-budget count --json-output "Hello world"
```

## Example Output

```
┌─────────────────────────────────────────┐
│           Token Budget                   │
│                                          │
│ gpt-4o (openai)                          │
│                                          │
│ Input tokens:  8                         │
│ Output tokens: 0                         │
│ Total tokens:  8                         │
│                                          │
│ Estimated cost: $0.000020                │
│ Context window: 128K                     │
└─────────────────────────────────────────┘
```

Comparison mode:

```
┌──────────────────────────────────────────────────────────────────────┐
│                       Token Budget Comparison                         │
├─────────────────┬──────────┬────────┬──────────┬──────────┬──────────┤
│ Model           │ Provider │ Tokens │ Cost     │ $/M In   │ $/M Out  │
├─────────────────┼──────────┼────────┼──────────┼──────────┼──────────┤
│ gpt-4o-mini     │ openai   │ 8      │ $0.0000  │ $0.15    │ $0.60    │
│ gpt-4o          │ openai   │ 8      │ $0.0000  │ $2.50    │ $10.00   │
│ gpt-4-turbo     │ openai   │ 8      │ $0.0001  │ $10.00   │ $30.00   │
│ gpt-4           │ openai   │ 8      │ $0.0002  │ $30.00   │ $60.00   │
└─────────────────┴──────────┴────────┴──────────┴──────────┴──────────┘
```

## Supported Providers

| Provider   | Models                                           |
|------------|--------------------------------------------------|
| OpenAI     | gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-4, o1, o1-mini |
| Anthropic  | claude-3-opus, claude-3-sonnet, claude-3-haiku, claude-3.5-sonnet |
| Google     | gemini-1.5-pro, gemini-1.5-flash, gemini-2.0-flash |
| Mistral    | mistral-large, mistral-small, mistral-nemo, codestral |
| Cohere     | command-r-plus, command-r                        |
| Meta       | llama-3.1-405b, llama-3.1-70b, llama-3.1-8b      |
| DeepSeek   | deepseek-v3, deepseek-chat                       |

## Token Counting Accuracy

- **OpenAI models**: Uses `tiktoken` for exact token counts
- **Other providers**: Uses character-based approximation (typically within 10% of actual)

## Python API

```python
from token_budget import count_tokens, estimate_cost, PROVIDERS

# Count tokens
tokens = count_tokens("Hello, world!", model="gpt-4o")
print(f"Tokens: {tokens}")

# Estimate cost
cost = estimate_cost("gpt-4o", input_tokens=1000, output_tokens=500)
print(f"Cost: ${cost:.4f}")

# List providers
print(PROVIDERS.keys())
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an issue or submit a PR.

---

A [Cognition Commons](https://cognitioncommons.org) project.
