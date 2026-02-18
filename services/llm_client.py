from typing import List, Dict, Iterable

import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage


load_dotenv()


def get_chat_model() -> ChatAnthropic:
    """
    Return a configured Anthropic chat model instance.
    You can later tweak model name, temperature, etc.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set in environment or .env file")

    return ChatAnthropic(
        model="claude-sonnet-4-5-20250929",
        temperature=0.5,
        max_tokens=512,
        api_key=api_key,
    )


def chat_with_history(history: List[Dict[str, str]], user_message: str) -> str:
    """
    Simple helper that:
    - converts our Streamlit-style history into LangChain messages
    - calls Anthropic chat model
    - returns the assistant text response
    """
    llm = get_chat_model()

    lc_messages = []
    for msg in history:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))

    lc_messages.append(HumanMessage(content=user_message))

    response = llm.invoke(lc_messages)
    return response.content


def chat_with_history_stream(
    history: List[Dict[str, str]], user_message: str
) -> Iterable[str]:
    """
    Stream the assistant response chunk-by-chunk (for typing effect in the UI).
    Yields text chunks that can be appended to a buffer.
    """
    llm = get_chat_model()

    lc_messages = []
    for msg in history:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))

    lc_messages.append(HumanMessage(content=user_message))

    for chunk in llm.stream(lc_messages):
        # chunk.content is usually a string or list of content blocks
        if isinstance(chunk.content, str):
            yield chunk.content
        else:
            # Fallback: join any textual parts
            text_parts = []
            for part in chunk.content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict) and "text" in part:
                    text_parts.append(part["text"])
            if text_parts:
                yield "".join(text_parts)

