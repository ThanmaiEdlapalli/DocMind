
import logging
import re

from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)

MAX_SUBQUESTIONS = 5
MAX_QUERY_LENGTH = 4000


def decompose_query(query: str, chat_model) -> list[str]:
    """
    Decompose a complex user question into independent
    retrieval questions.

    Falls back to the original query if decomposition fails.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    query = query.strip()

    if len(query) > MAX_QUERY_LENGTH:
        logger.warning("Query exceeds decomposition length limit.")
        return [query]

    if chat_model is None:
        return [query]

    system_prompt = """
    You are a question decomposition assistant.

    Break the user's question into smaller, independent
    questions that can be answered using document retrieval.

    Rules:
    1. Preserve the original meaning.
    2. Include every important part of the question.
    3. Avoid unnecessary questions.
    4. Do not answer the questions.
    5. Return only a numbered list of questions.
    6. Return at most five questions.
    """

    try:
        response = chat_model.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ])

        response_content = response.content

        if not isinstance(response_content, str):
            logger.warning("Unexpected decomposition response type.")
            return [query]

        questions = []

        for line in response_content.splitlines():

            line = line.strip()

            if not line:
                continue

            # Remove numbered-list prefixes.
            line = re.sub(
                r"^\s*(?:\d+[\.\)]|[-*])\s*",
                "",
                line,
            ).strip()

            if not line:
                continue

            # Remove duplicates, ignoring case.
            if line.casefold() not in {
                question.casefold()
                for question in questions
            }:
                questions.append(line)

            if len(questions) >= MAX_SUBQUESTIONS:
                break

        if not questions:
            return [query]

        return questions

    except Exception:
        logger.exception("Query decomposition failed.")
        return [query]
