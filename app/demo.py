"""CLI demo; run python -m app.demo --input examples/json.json."""
from src.inference.generator import main

if __name__ == '__main__':
    main(require_adapter=True)
