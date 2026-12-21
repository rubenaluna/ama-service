"""GraphQL schema: ``Subscription.ask`` streams an answer, ``Query.ask`` returns it whole."""

import logging

from ariadne import QueryType, SubscriptionType, gql, make_executable_schema
from graphql import GraphQLError

from src import safeguards
from src.inference import inference

logger = logging.getLogger(__name__)

type_defs = gql(
    """
    enum Role {
      USER
      ASSISTANT
    }
    input Turn {
      role: Role!
      text: String!
    }
    type Query {
      ask(question: String!, history: [Turn!]): String!
    }
    type Subscription {
      ask(question: String!, history: [Turn!]): String!
    }
    """
)

query = QueryType()
subscription = SubscriptionType()

GENERIC_ERROR = "Something went wrong. Please try again."


@query.field("ask")
async def resolve_query_ask(_, info, question: str, history=None):
    question = safeguards.check_request(info.context["request"], question)
    history = safeguards.clean_history(history)
    try:
        return "".join([chunk async for chunk in inference.infer(question, history)])
    except Exception:
        logger.exception("Inference failed")
        raise GraphQLError(GENERIC_ERROR)


@subscription.source("ask")
async def ask_source(_, info, question: str, history=None):
    question = safeguards.check_request(info.context["request"], question)
    history = safeguards.clean_history(history)
    try:
        async for chunk in inference.infer(question, history):
            yield chunk
    except Exception:
        logger.exception("Inference failed")
        raise GraphQLError(GENERIC_ERROR)


@subscription.field("ask")
def ask_field(event, info, question: str, history=None):
    return event


schema = make_executable_schema(type_defs, query, subscription)
