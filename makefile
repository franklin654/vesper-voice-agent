.RECIPEPREFIX := >
.PHONY: test eval eval-mechanics eval-router eval-audio eval-agent lint fmt docs docs-serve docs-check

test:
> uv run pytest -q
> uv run python -m vesper.eval run --suite mechanics --backend langchain
> uv run python -m vesper.eval run --suite router --backend router

eval:
> uv run python -m vesper.eval run --suite smoke

eval-mechanics:
> uv run python -m vesper.eval run --suite mechanics --backend langchain

eval-router:
> uv run python -m vesper.eval run --suite router --backend router

eval-audio:
> uv run python -m vesper.eval.audio_eval

eval-agent:
> uv run python -m vesper.eval run --suite mechanics --backend langchain
> uv run python -m vesper.eval run --suite behaviour --backend langchain

lint: docs-check
> uv run ruff check .
> uv run ruff format --check .

fmt:
> uv run ruff format .

docs:
> uv run mkdocs build --strict

docs-serve:
> uv run mkdocs serve

docs-check:
> uv run ruff check --select D --ignore D417 .
> uv run interrogate src/vesper
> uv run mkdocs build --strict
