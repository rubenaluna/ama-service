# AMA Service

AMA (Ask Me Anything) Service is a lightweight GraphQL application that streams answers to questions about you. It combines OpenAI-powered generation with a Chroma vector store so responses can be grounded in a curated knowledge base.

## Project Highlights

- Real-time GraphQL subscription API built with Ariadne and Starlette.
- Retrieval-Augmented Generation (RAG) using a persistent Chroma database.
- OpenAI `gpt-4o-mini` for streaming chat completions and `text-embedding-3-small` for embeddings.
- Optional loader utility that ingests context from a local file and persists embeddings for inference.
- Simple Docker image and Uvicorn entrypoint for local or containerized deployments.

## Repository Layout

- `src/main.py` – ASGI entrypoint that wires the GraphQL schema.
- `src/api/api.py` – GraphQL subscription implementation that streams model output.
- `src/inference/inference.py` – Embedding, retrieval, and chat completion logic.
- `src/scripts/context.py` – Local helper that ingests a plain-text file and stores embeddings in Chroma.
- `chroma/` – On-disk vector store created by Chroma (generated after running the loader). It contains personal context and is git-ignored; never commit it.
- `Dockerfile` – Container definition targeting Python 3.11 slim.

## Prerequisites

- Python 3.11+
- `pip` (or `uv`, `pipx`, etc.)
- OpenAI API access with billing enabled

## Environment Variables

| Variable            | Required | Description                                                            |
| ------------------- | -------- | ---------------------------------------------------------------------- |
| `OPENAI_API_KEY`    | Yes      | API key used for both embedding and chat completion requests.          |
| `CONTEXT_S3_URI`    | Loader   | `s3://bucket/key` of the private context file (used in deployment).    |
| `CONTEXT_FILE_PATH` | Loader   | Local file to use instead of S3 (local development).                   |
| `PORT`              | Optional | Port exposed by the ASGI app (defaults to `8000`).                     |

When `CONTEXT_S3_URI` is used, AWS credentials come from the standard sources (environment variables, config files, or the ECS task role). The role needs `s3:GetObject` on that object. If both `CONTEXT_S3_URI` and `CONTEXT_FILE_PATH` are set, S3 wins.

## Local Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Populate a `.env` file (or export variables) with the values in the table above.

## Building the Knowledge Base

The knowledge base is a Chroma collection named `context`, built from a plain-text or Markdown file about you. **That file is personal data and is never committed to this repo** (`chroma/` is git-ignored and excluded from the Docker image).

```bash
source .venv/bin/activate
# local development: point at a file on your machine
CONTEXT_FILE_PATH=/path/to/context.md python -m src.scripts.context
# or read it from a private S3 object
CONTEXT_S3_URI=s3://my-private-bucket/context.md python -m src.scripts.context
```

The loader splits the text into overlapping 500-word chunks, embeds them with OpenAI, and **replaces** the collection, so it is safe to re-run whenever the source changes.

In deployment this happens automatically: the container's entrypoint (`start.sh`) runs the loader against `CONTEXT_S3_URI` and then starts the API. If the load fails (missing object, no permission, empty file) the container exits instead of serving an empty knowledge base. To update your answers, edit the file in S3 and redeploy (or restart the service).

## Running the API (Local)

```bash
source .venv/bin/activate
uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

By default the service enables debug logging and loads environment variables via `python-dotenv` (`.env` in the project root).

## GraphQL Usage

The service exposes a single subscription `ask(question: String!): String!`. You can connect with a GraphQL IDE that supports subscriptions (e.g., Altair, GraphiQL with websockets, or Apollo Sandbox).

Example operation:

```graphql
subscription AskMe {
  ask(question: "What projects have you been working on lately?")
}
```

Each chunk streamed by the OpenAI API is forwarded to the client; the final empty string completes the subscription.

## Docker

Build and run the container, pointing it at a local context file:

```bash
docker build -t ama-service .
docker run --rm -p 8000:8000 \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  -e CONTEXT_FILE_PATH=/data/context.md \
  -v "/path/to/context.md:/data/context.md:ro" \
  ama-service
```

On startup the container builds the knowledge base (see above) and then serves the API. The vector store lives inside the container and is rebuilt on every start. To use S3 instead, set `CONTEXT_S3_URI` and provide AWS credentials.

## Deployment (AWS ECS)

`.github/workflows/deploy.yaml` builds the image, pushes it to ECR and updates the ECS service on every push to `main`. Before the first deploy:

- Upload your context file to a **private** S3 bucket and set `CONTEXT_S3_URI` in `ecs-task-def.json` (it ships with a placeholder).
- Grant the task role `s3:GetObject` on that object.

## Troubleshooting

- **Missing context**: Run `python -m src.scripts.context` (locally) or check the container logs (deployed); the container exits at startup if the loader fails.
- **OpenAI errors**: Verify billing status and model availability; throttling or permission issues surface in the logs.

## Contributing

Issues and pull requests are welcome. When proposing changes, include steps to reproduce, updated documentation if needed, and note any additional environment requirements.
