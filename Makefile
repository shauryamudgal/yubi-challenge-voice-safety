.PHONY: run test bench serve verify docker docker-build docker-run

run:
	uv run --offline python -m voice_guard.cli run

test:
	uv lock --check
	uv run --offline pytest -v
	uv run --offline ruff check src tests

bench:
	uv run --offline python -m voice_guard.benchmarks.runner

serve:
	uv run --offline python -m voice_guard.cli serve

verify:
	uv run --offline python -m voice_guard.cli verify

docker-build:
	docker build -t vigilvoice:latest .

docker-run: docker-build
	mkdir -p artifacts
	docker run --rm --network none -v "$(CURDIR)/artifacts:/app/artifacts" vigilvoice:latest

docker: docker-run
