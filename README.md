# grok-eval

Lightweight prompt, JSON-schema, and latency regression harness for **xAI Grok** models.

## Features

- Evaluate one or multiple Grok models (`--models grok-4 grok-3`) against a JSON suite
- Native `POST /v1/responses` support including strict `json_schema` constraints
- Deterministic assertions: `contains`, `not_contains`, `regex`, and `json_keys`
- Markdown summary tables and machine-readable JSON output (`--strict` for CI gating)

## Install

```bash
git clone https://github.com/luozhi0208-png/grok-eval.git
cd grok-eval
pip install -r requirements.txt
pip install -e .
export XAI_API_KEY="xai-..."
```

## Usage

```bash
grok-eval examples/suite.json --models grok-4 grok-3 --format markdown
grok-eval examples/suite.json --models grok-4 --strict
```

## Testing

```bash
python -m unittest discover -v
```

## License

MIT
