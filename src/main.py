"""ASGI app: GraphQL (queries over HTTP, subscriptions over websocket) at /graphql."""

import logging
from contextlib import asynccontextmanager

from ariadne.asgi import GraphQL
from ariadne.asgi.handlers import GraphQLTransportWSHandler
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s:%(name)s:%(levelname)s: %(message)s"
)

from src import safeguards  # noqa: E402  (after load_dotenv: reads env)
from src.api.api import schema  # noqa: E402
from src.inference import inference  # noqa: E402

graphql_app = GraphQL(
    schema,
    websocket_handler=GraphQLTransportWSHandler(),
    context_value=lambda request, _data=None: {"request": request},
    debug=False,
)


async def health(request):
    return JSONResponse({"status": "ok"})


@asynccontextmanager
async def lifespan(app: Starlette):
    inference.init_index()
    yield


app = Starlette(
    routes=[
        Route("/health", health),
        # Explicit routes (not Mount): a Mount only matches "/graphql/", and
        # websocket clients cannot follow the redirect.
        Route("/graphql", graphql_app, methods=["GET", "POST", "OPTIONS"]),
        WebSocketRoute("/graphql", graphql_app),
    ],
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=safeguards.ALLOWED_ORIGINS,
            allow_methods=["POST", "OPTIONS"],
            allow_headers=["Content-Type"],
        )
    ],
    lifespan=lifespan,
)
