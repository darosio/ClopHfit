SHELL := /bin/bash

# Allow overriding the uv binary if needed (e.g., UV=uvx)
UV ?= uv
UV_RUN := $(UV) run

# Tool shims that always run inside the project env
PYTHON      := $(UV_RUN) python
COVERAGE    := $(UV_RUN) coverage
MYPY        := $(UV_RUN) mypy
PRECOMMIT   := $(UV_RUN) pre-commit
SPHINXBUILD := $(UV_RUN) sphinx-build
XDOCTEST    := $(UV_RUN) python -m xdoctest

# SPHINXOPTS ?= -W
SPHINXOPTS ?=
DOCS_SRC   := docs
DOCS_OUT   := docs/_build
ARGS       ?=

.PHONY: docs docs-clean docs-serve lint test cov type xdoc all ch bump release-check clean

# The release targets print their own progress; keep make's echo out of the way.
.SILENT: ch bump release-check


# Documentation
docs:  ## Build docs
	$(SPHINXBUILD) $(SPHINXOPTS) $(DOCS_SRC) $(DOCS_OUT)

docs-clean:  ## Cleans the documentation build directory
	rm -rf $(DOCS_OUT)

docs-serve:  ## Serves the documentation locally
	$(PYTHON) -m http.server 8000 -d $(DOCS_OUT)


# Development setup
init:  ## Installs pre-commit hooks for version control.
	$(PRECOMMIT) install


# Code quality
lint:  ## Lints the codebase using pre-commit.
	$(PRECOMMIT) run --all-files --show-diff-on-failure $(ARGS)


# Testing
test:  ## Runs tests using pytest and coverage
	$(COVERAGE) run -p -m pytest -v $(ARGS)

cov:  ## Generates a coverage report in multiple formats (report, xml).
	$(COVERAGE) combine
	$(COVERAGE) report
	$(COVERAGE) xml

type:  ## Checks the type annotations of Python files using mypy.
	$(MYPY) src tests docs/conf.py

xdoc:  ## Runs xdoctest on the project.
	$(XDOCTEST) clophfit all

test-all: test type xdoc cov  ## Runs all tests: testing, type checking, xdoctesting, and generating coverage reports.


# Release management
ch:  ## Updates CHANGELOG.md with condensed release notes.
	set -euo pipefail; \
	git cliff --bump --unreleased -o RELEASE.md; \
	$(UV) run python scripts/update_changelog.py --raw RELEASE.md --changelog CHANGELOG.md; \
	rm -f RELEASE.md; \
	echo "CHANGELOG.md updated."

release-check:  ## Verifies every version file agrees on VERSION (e.g. VERSION=v1.2.3).
	@set -eu; \
	: "$${VERSION:?usage: make release-check VERSION=v1.2.3}"; \
	EXPECT=$${VERSION#v}; \
	FAIL=0; \
	PYPROJECT=$$($(UV) version --short); \
	if [ "$$PYPROJECT" != "$$EXPECT" ]; then \
		echo "pyproject.toml says $$PYPROJECT, expected $$EXPECT" >&2; FAIL=1; \
	fi; \
	TOP=$$(grep -m1 -oE '^## \[[0-9]+\.[0-9]+\.[0-9]+\]' CHANGELOG.md | tr -cd '0-9.' || true); \
	if [ "$$TOP" != "$$EXPECT" ]; then \
		echo "CHANGELOG.md's newest section is $${TOP:-missing}, expected $$EXPECT" >&2; FAIL=1; \
	fi; \
	if [ -f CITATION.cff ]; then \
		CITATION=$$(sed -nE 's/^version: *"?v?([^"]*)"?.*/\1/p' CITATION.cff | sed -n '1p'); \
		if [ "$$CITATION" != "$$EXPECT" ]; then \
			echo "CITATION.cff says $${CITATION:-missing}, expected $$EXPECT" >&2; FAIL=1; \
		fi; \
	fi; \
	if [ "$$FAIL" -ne 0 ]; then \
		echo "The version files disagree; nothing was tagged." >&2; exit 1; \
	fi; \
	echo "pyproject.toml, CHANGELOG.md and CITATION.cff all say $$EXPECT"

bump:  ## Bumps version, updates changelog, commits and tags.
	@if ! git diff --quiet || ! git diff --cached --quiet; then \
		echo "Error: working tree is dirty. Commit or stash changes first." >&2; exit 1; \
	fi
	set -euo pipefail; \
	if git rev-parse --abbrev-ref '@{upstream}' >/dev/null 2>&1; then \
		BEHIND=$$(git rev-list --count 'HEAD..@{upstream}'); \
		if [ "$$BEHIND" -gt 0 ]; then \
			echo "Error: this branch is $$BEHIND commit(s) behind its upstream." >&2; \
			echo "A release cut from here would miss them; pull first." >&2; \
			exit 1; \
		fi; \
	fi; \
	CURRENT=$$($(UV) version --short); \
	NEXT_VERSION=$$(git cliff --bumped-version); \
	if ! printf '%s' "$$CURRENT" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$$'; then \
		echo "Error: pyproject.toml's version is '$$CURRENT', which I cannot compare." >&2; \
		exit 1; \
	fi; \
	if ! printf '%s' "$$NEXT_VERSION" | grep -qE '^v[0-9]+\.[0-9]+\.[0-9]+$$'; then \
		echo "Error: git cliff answered '$$NEXT_VERSION', which is not a vX.Y.Z tag." >&2; \
		exit 1; \
	fi; \
	if ! $(PYTHON) -c 'import sys; key = lambda v: tuple(int(p) for p in v.lstrip("v").split("-")[0].split(".")); sys.exit(0 if key(sys.argv[2]) > key(sys.argv[1]) else 1)' "$$CURRENT" "$$NEXT_VERSION"; then \
		echo "Error: git cliff proposes $$NEXT_VERSION, which is not newer than $$CURRENT." >&2; \
		echo "That usually means the newest tag is not reachable from this branch, so" >&2; \
		echo "git cliff keeps proposing a version that was already released. Tags on HEAD:" >&2; \
		git tag --merged HEAD --sort=-v:refname | sed -n '1,5p' | sed 's/^/  /' >&2; \
		exit 1; \
	fi; \
	if git rev-parse -q --verify "refs/tags/$$NEXT_VERSION" >/dev/null; then \
		echo "Error: tag $$NEXT_VERSION already exists locally; tags are immutable." >&2; \
		exit 1; \
	fi; \
	if [ -n "$$(git ls-remote --tags origin "refs/tags/$$NEXT_VERSION" 2>/dev/null || true)" ]; then \
		echo "Error: tag $$NEXT_VERSION already exists on origin; bump past it instead." >&2; \
		exit 1; \
	fi; \
	echo "Bumping $$CURRENT -> $$NEXT_VERSION"; \
	$(UV) version "$$NEXT_VERSION"; \
	$(UV) lock; \
	$(MAKE) ch; \
	if [ -f CITATION.cff ]; then \
		sed -E -i.bak "s|^version: .*|version: \"$$NEXT_VERSION\"|; s|^date-released: .*|date-released: \"$$(date +%Y-%m-%d)\"|" CITATION.cff; \
		rm -f CITATION.cff.bak; \
		echo "CITATION.cff set to $$NEXT_VERSION"; \
	fi; \
	if ! $(MAKE) release-check VERSION="$$NEXT_VERSION"; then \
		echo "Restoring the version files; nothing was committed or tagged." >&2; \
		git checkout -- pyproject.toml uv.lock CHANGELOG.md; \
		if [ -f CITATION.cff ]; then git checkout -- CITATION.cff; fi; \
		exit 1; \
	fi; \
	git add pyproject.toml uv.lock CHANGELOG.md; \
	if [ -f CITATION.cff ]; then git add CITATION.cff; fi; \
	git commit -m "chore: release $$NEXT_VERSION"; \
	git tag -a "$$NEXT_VERSION" -m "Release $$NEXT_VERSION"; \
	echo; \
	echo "Tagged $$NEXT_VERSION. Nothing has been pushed."; \
	echo "The Release workflow triggers on the tag, and git does not push tags"; \
	echo "by default, so push both or no release runs:"; \
	echo; \
	echo "    git push origin $$(git rev-parse --abbrev-ref HEAD) $$NEXT_VERSION"


# Project cleanup
clean:  ## Project cleanup
	rm -rf ./build .coverage ./__pycache__ ./.mypy_cache ./.ruff_cache ./.pytest_cache ./docs/_build ./tests/__pycache__ ./dist ./src/clophfit/__pycache__


# Help target to show all available commands
help: ## Show this help message.
	@echo "Available targets:"
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
