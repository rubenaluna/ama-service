# AMA service

A small retrieval-augmented "Ask Me Anything" GraphQL API for my personal site. A visitor asks a question; the service retrieves the most relevant passages from a private context file and has Claude answer in the first person, streaming the reply token by token.

```
question ─▶ thinking (follow-ups only) ─▶ Chroma (local embeddings) ─▶ top-k passages ─▶ prompt | Claude (Haiku 5.5) ─▶ streamed tokens
                                                ▲
                    private S3 object, indexed in memory at startup (never committed)
```

## How it works

- **Private context.** The knowledge base is one Markdown file in S3 (`CONTEXT_S3_URI`), or a local file (`CONTEXT_FILE_PATH`) in development. It is never stored in this repo.
- **Structure-aware chunking.** `src/scripts/context.py` splits on Markdown headings and packs whole bullets/paragraphs into chunks of at most 180 words. Each chunk is prefixed with its heading path (`Professional Experience > Worlds — UI Team Lead`) so it stands alone when retrieved.
- **Retrieval.** Chroma's built-in local embedding model (all-MiniLM-L6-v2 via ONNX) embeds chunks and questions. No embedding API or key is involved, and the model is baked into the image. The index is rebuilt in memory on every start, so updating the S3 file and restarting is the whole "reindex" story.
- **Built on LangChain.** The model calls are `langchain-anthropic` `ChatAnthropic` instances composed with LCEL (`prompt | model | parser`), and retrieval is a LangChain `BaseRetriever` over the in-memory Chroma collection. The pipeline in `src/inference/inference.py` is what you read to see how a question becomes an answer. Only `langchain-core` and `langchain-anthropic` are used. LangSmith tracing ships with `langchain-core` but stays off unless `LANGSMITH_TRACING` is set.
- **Follow-ups (thinking).** `src/thinking/thinking.py` handles multi-turn chat. The website sends the last few messages as `history`. For a follow-up ("tell me more about that"), a small Claude call (a LangChain chain with a built-in fallback) rewrites the latest message into a standalone search query, or leaves it unchanged if it already makes sense. The first question in a chat skips this step. The rewrite is only used to search the index; the answer is still written from the visitor's own words, and if the rewrite fails or times out we fall back to the previous question plus the new one.
- **Generation.** `src/inference/inference.py` sends the retrieved passages plus the question to Claude (`claude-haiku-5-5` by default, override with `ANTHROPIC_MODEL`) and streams the reply. The system prompt grounds answers in the context, declines off-topic questions, and treats the context and question as data rather than instructions.
- **API.** GraphQL at `/graphql`:
  - `subscription { ask(question: "...") }` streams the answer over a websocket (`graphql-transport-ws`).
  - `query { ask(question: "...") }` returns the whole answer over HTTP.
  - Both take an optional `history: [{role: USER|ASSISTANT, text}]` with earlier messages from the chat. It is bounded and treated as data, never as instructions.
  - `GET /health` is the readiness check.

## Safeguards (the endpoint is public)

- Origin allow-list (`ALLOWED_ORIGINS`, default `https://rubenluna.com,https://www.rubenluna.com`) enforced for HTTP (CORS) and websocket connections. The deployed box also allows `http://localhost:5173` (the Vite dev server) so the website can be developed against the live service; remove it from `deploy/deploy.sh` to lock that down.
- Questions capped at `MAX_QUESTION_CHARS` (500); answers capped at `MAX_TOKENS` (500). GraphQL debug mode is off.
- Per-client and global rate limits (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`, `GLOBAL_LIMIT_PER_DAY`). They are in memory and per process, so treat them as a best-effort brake; the hard cap is a spend limit on the Anthropic workspace.
- Errors are logged server-side; clients only see a generic message.
- Each question and its answer is logged (`Chat question=... answer=...`), without the client address. Read them on the box with `docker logs <container> | grep "Chat question"`. Deploys keep only the live and previous containers, so older logs are removed.

## Configuration

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | Claude API key (a secret, never committed) |
| `CONTEXT_S3_URI` | `s3://bucket/key` of the private context file |
| `CONTEXT_FILE_PATH` | Local context file for development (used if no S3 URI) |
| `ANTHROPIC_MODEL`, `MAX_TOKENS`, `TOP_K` | Model, answer length and number of retrieved chunks (default 6) |
| `THINKING_MODEL`, `THINKING_TIMEOUT_SECONDS` | Model (default: the answer model) and timeout (default 5s) for the follow-up rewrite |
| `MAX_HISTORY_MESSAGES`, `MAX_HISTORY_MESSAGE_CHARS`, `MAX_HISTORY_TOTAL_CHARS` | Bounds on client-supplied chat history (6 messages, 600 chars each, 2000 total) |
| `ALLOWED_ORIGINS`, `MAX_QUESTION_CHARS`, `RATE_LIMIT_*`, `GLOBAL_LIMIT_PER_DAY` | Safeguards above |

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
export ANTHROPIC_API_KEY=...            # or put it in .env
export CONTEXT_FILE_PATH=./context.md   # keep this file out of git
ALLOWED_ORIGINS=http://localhost:5173 uvicorn src.main:app --port 8000

curl -s localhost:8000/graphql -H 'content-type: application/json' \
  -d '{"query":"{ ask(question: \"What do you do at Pienso?\") }"}'
```

## Tests

```bash
python -m pytest
```

Tests use a fake embedder and a fake LangChain chat model (`tests/fakes.py`), so they need no network, keys or model download. They cover chunking, retrieval, the GraphQL query and websocket subscription, follow-up rewriting, and the safeguards.

## Deploy

On every push to `main`, `.github/workflows/deploy.yaml` runs the tests, builds the image, pushes it to ECR and rolls it out on the shared app box (see [rubenaluna/deploy](https://github.com/rubenaluna/deploy)) at `https://ama.rubenluna.com`. It authenticates with GitHub OIDC as the role `gha-ama-service`, so there are no stored AWS keys.

How this service runs on the box is the settings block at the top of [`deploy/deploy.sh`](deploy/deploy.sh): its domain, port, health path, environment variables and the Secrets Manager id of the Anthropic key (`app/anthropic-api-key`). Change a setting by editing that block and pushing. `deploy/deploy.sh rollback`, run on the box, returns to the previous version. Caddy on the box terminates TLS, which browsers need for `wss://`.

## Layout

```
src/main.py                 ASGI app: /graphql (HTTP + websocket), /health, CORS
src/api/api.py              GraphQL schema and resolvers
src/safeguards.py           input validation, history limits, origin check, rate limiting
src/thinking/thinking.py    turn follow-up messages into standalone search queries
src/inference/inference.py  LangChain pipeline: retriever + prompt | Claude, streamed
src/scripts/context.py      read source (S3/file), chunk Markdown, build Chroma collection
tests/                      chunking, retrieval, API behaviour, safeguards
```
