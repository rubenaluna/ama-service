# AMA service

A small retrieval-augmented "Ask Me Anything" API for my personal site. Visitors ask a question; the service retrieves the most relevant passages from a private context file and has Claude answer in the first person, streamed back as server-sent events.

```
question ─▶ Chroma (local embeddings) ─▶ top-k passages ─▶ Claude (Haiku 5.5) ─▶ SSE tokens
                 ▲
     private S3 object, indexed in memory at startup (never committed)
```

## How it works

- **Private context.** The knowledge base is one Markdown file in S3 (`CONTEXT_S3_URI`), or a local file (`CONTEXT_FILE_PATH`) in development. It is never stored in this repo.
- **Structure-aware chunking.** `src/scripts/context.py` splits on Markdown headings and packs whole bullets/paragraphs into chunks of at most 180 words. Each chunk is prefixed with its heading path (`Professional Experience > Worlds — UI Team Lead`) so it stands alone when retrieved.
- **Retrieval.** Chroma's built-in local embedding model (all-MiniLM-L6-v2 via ONNX) embeds chunks and questions. No embedding API or key is involved, and the model is baked into the image. The index is rebuilt in memory on every cold start, so updating the S3 file and restarting is the whole "reindex" story.
- **Generation.** `src/inference/inference.py` sends the retrieved passages plus the question to Claude (`claude-haiku-5-5` by default, override with `ANTHROPIC_MODEL`) and streams the reply. The system prompt grounds answers in the context, declines off-topic questions, and treats the context and question as data rather than instructions.
- **Transport.** `POST /ask` with `{"question": "..."}` returns `text/event-stream` with `token`, `done` and `error` events. `GET /health` is the readiness check.

## Safeguards (the endpoint is public)

- CORS only for `ALLOWED_ORIGINS` (default `https://rubenluna.com,https://www.rubenluna.com`).
- Questions capped at `MAX_QUESTION_CHARS` (500); answers capped at `MAX_TOKENS` (500).
- Per-client and global rate limits (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`, `GLOBAL_LIMIT_PER_DAY`). These are in-memory and per container, so treat them as a best-effort brake. The hard caps are the Lambda's reserved concurrency and a spend limit on the Anthropic workspace.
- Errors are logged server-side; clients only see a generic message.

## Configuration

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | Claude API key (a Lambda secret/env var, never committed) |
| `CONTEXT_S3_URI` | `s3://bucket/key` of the private context file |
| `CONTEXT_FILE_PATH` | Local context file for development (used if no S3 URI) |
| `ANTHROPIC_MODEL`, `MAX_TOKENS`, `TOP_K` | Model, answer length and number of retrieved chunks (default 6) |
| `ALLOWED_ORIGINS`, `MAX_QUESTION_CHARS`, `RATE_LIMIT_*`, `GLOBAL_LIMIT_PER_DAY` | Safeguards above |

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
export ANTHROPIC_API_KEY=...            # or put it in .env
export CONTEXT_FILE_PATH=./context.md   # keep this file out of git
ALLOWED_ORIGINS=http://localhost:5173 uvicorn src.main:app --port 8080

curl -N -X POST localhost:8080/ask -H 'content-type: application/json' \
  -d '{"question":"What do you do at Pienso?"}'
```

## Tests

```bash
python -m pytest
```

Tests use a fake embedder and a fake Claude stream, so they need no network, keys or model download.

## Deploy

The image (`Dockerfile`) runs on AWS Lambda behind a Function URL with response streaming, using the [Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter) so the same ASGI app runs locally and on Lambda. `.github/workflows/deploy.yaml` runs the tests, pushes the image to ECR and updates the function on every push to `main`.

The workflow needs these to exist first, or the deploy step fails:

- a Lambda function `ama-service` (container image, 1024 MB, Function URL with `RESPONSE_STREAM`, reserved concurrency set low)
- function env vars `CONTEXT_S3_URI`, `ANTHROPIC_API_KEY` (or a secret reference), `ALLOWED_ORIGINS`; the execution role needs `s3:GetObject` on the context object
- the GitHub repository secret `AWS_ROLE_TO_ASSUME` (an OIDC role allowed to push to ECR and call `lambda:UpdateFunctionCode`)

## Layout

```
src/main.py                 Starlette app: /ask (SSE), /health, CORS, rate limiting
src/inference/inference.py  retrieve + stream answer from Claude
src/scripts/context.py      read source (S3/file), chunk Markdown, build Chroma collection
tests/                      chunking, retrieval, API behaviour, safeguards
```
