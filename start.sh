#!/bin/sh
# Container entrypoint: build the knowledge base from the private context
# source, then start the API. If the build fails the container exits, so a
# deploy never goes live with an empty or stale knowledge base.
set -eu

python -m src.scripts.context

exec uvicorn src.main:app --host 0.0.0.0 --port "${PORT:-8000}"
