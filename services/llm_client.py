"""
Chat Engine
============
Orchestrates the travel assistant conversation flow:
1. Decide which external data (if any) to fetch (two-layer routing)
2. Fetch external data from APIs
3. Route to the right prompt strategy (CoT for destinations, standard for others)
4. Call the LLM and return the response

Design decisions:
- Two-layer routing: fast keyword check → LLM classifier fallback
- Two-pass CoT for destination recommendations (reasoning → synthesis)
- External data injected as trusted context, not as tool calls
- Streaming support for real-time UI updates
"""

import json
import re
from typing import List, Dict, Iterable, Optional

import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field

from prompts import (
    SYSTEM_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    COT_DESTINATION_REASONING_PROMPT,
    COT_DESTINATION_SYNTHESIS_PROMPT,
    HALLUCINATION_GUARD,
    CLARIFICATION_PROMPT,
    FALLBACK_NO_EXTERNAL_DATA,
)
from services.external_data import get_weather

load_dotenv()


# ---------------------------------------------------------------------------
# Model initialization
# ---------------------------------------------------------------------------

def get_chat_model() -> ChatAnthropic:
    """Main chat model for generating user-facing responses."""
    return ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0.7,
        max_tokens=1024,
        timeout=30,
        max_retries=2,
    )


def get_router_model() -> ChatAnthropic:
    """Lightweight model for intent classification and routing."""
    return ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        temperature=0,
        max_tokens=256,
        timeout=15,
        max_retries=2,
    )


# ---------------------------------------------------------------------------
# Tool decision schema (structured output from LLM)
# ---------------------------------------------------------------------------

class ToolDecision(BaseModel):
    """Structured output for the LLM-based intent classifier."""
    intent: str = Field(
        description="One of: destination_recommendation, packing, attractions, logistics, followup, off_topic, unclear"
    )
    use_weather: bool = Field(
        description="True if weather data should be fetched"
    )
    destination: Optional[str] = Field(
        default=None,
        description="The city or country mentioned, or null if none"
    )


# ---------------------------------------------------------------------------
# Two-layer routing: keywords → LLM fallback
# ---------------------------------------------------------------------------

WEATHER_KEYWORDS = [
    "weather", "forecast", "temperature", "rain", "snow",
    "what should i wear", "what to wear", "packing", "pack",
    "cold", "hot", "humid", "umbrella", "jacket",
]

OFF_TOPIC_KEYWORDS = [
    "recipe", "code", "math", "homework", "programming",
]


def decide_tool_usage(user_message: str, conversation_history: List[Dict]) -> Dict:
    """
    Two-layer decision method for external data routing:
    
    Layer 1 — Fast keyword heuristics:
      Catches obvious cases instantly without an LLM call.
      
    Layer 2 — LLM-based classification:
      For ambiguous messages, uses a small LLM call with structured
      output to determine intent and required data sources.
      
    Returns dict with: intent, use_weather, destination
    """
    message_lower = user_message.lower()

    # Layer 1: Keyword-based fast path
    use_weather = any(kw in message_lower for kw in WEATHER_KEYWORDS)
    is_off_topic = any(kw in message_lower for kw in OFF_TOPIC_KEYWORDS)

    if is_off_topic:
        return {
            "intent": "off_topic",
            "use_weather": False,
            "destination": None,
        }

    if use_weather:
        destination = extract_destination_from_text(user_message)
        # If no destination found in current message, check history
        if not destination:
            destination = extract_destination_from_history(conversation_history)
        return {
            "intent": "packing",
            "use_weather": True,
            "destination": destination,
        }

    # Layer 2: LLM-based classification for ambiguous messages
    try:
        return classify_with_llm(user_message, conversation_history)
    except Exception:
        # Worst case: fall back to no tools — the LLM can still answer
        return {
            "intent": "followup",
            "use_weather": False,
            "destination": None,
        }


def classify_with_llm(user_message: str, conversation_history: List[Dict]) -> Dict:
    """Use LLM with structured output to classify intent and data needs."""
    router = get_router_model()

    # Build a short summary of recent conversation for context
    recent_context = ""
    if conversation_history:
        last_messages = conversation_history[-4:]  # last 2 exchanges
        recent_context = "\n".join(
            f"{m['role']}: {m['content'][:200]}" for m in last_messages
        )

    messages = [
        SystemMessage(content=INTENT_CLASSIFICATION_PROMPT),
        HumanMessage(content=(
            f"Conversation context:\n{recent_context}\n\n"
            f"Latest user message: {user_message}"
        )),
    ]

    structured_router = router.with_structured_output(ToolDecision)
    decision: ToolDecision = structured_router.invoke(messages)

    return {
        "intent": decision.intent,
        "use_weather": decision.use_weather,
        "destination": decision.destination,
    }


# ---------------------------------------------------------------------------
# Destination extraction helpers
# ---------------------------------------------------------------------------

def extract_destination_from_text(text: str) -> Optional[str]:
    """
    Simple regex to find a capitalized place name after 'in' or 'to'.
    Not perfect, but the LLM classifier handles the rest.
    """
    match = re.search(r"\b(?:in|to|for|about)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)", text)
    return match.group(1) if match else None


def extract_destination_from_history(history: List[Dict]) -> Optional[str]:
    """Scan recent conversation history for a destination mention."""
    for msg in reversed(history[-6:]):
        dest = extract_destination_from_text(msg.get("content", ""))
        if dest:
            return dest
    return None


# ---------------------------------------------------------------------------
# External data fetching
# ---------------------------------------------------------------------------

def fetch_external_data(tool_decision: Dict) -> str:
    """
    Based on the routing decision, fetch relevant external data
    and return it as a prompt-ready string block.
    """
    chunks = []
    destination = tool_decision.get("destination")

    if tool_decision["use_weather"] and destination:
        weather = get_weather(destination)
        chunks.append(weather)

    if not chunks and tool_decision["use_weather"]:
        # We wanted external data but couldn't get it
        chunks.append(FALLBACK_NO_EXTERNAL_DATA)

    return "\n\n".join(chunks)


# ---------------------------------------------------------------------------
# Build LangChain message list from conversation history
# ---------------------------------------------------------------------------

def build_messages(
    history: List[Dict],
    user_message: str,
    external_data: str = "",
    extra_system: str = "",
) -> List:
    """Convert conversation history + current message into LangChain message format."""
    system_content = SYSTEM_PROMPT
    if extra_system:
        system_content += f"\n\n{extra_system}"

    messages = [SystemMessage(content=system_content)]

    # Add conversation history
    for msg in history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))

    # Inject external data as a separate context message (if any)
    if external_data:
        messages.append(HumanMessage(
            content=f"Here is trusted external data — use it if relevant:\n\n{external_data}"
        ))

    # Add the actual user message
    messages.append(HumanMessage(content=user_message))

    return messages


# ---------------------------------------------------------------------------
# Chain-of-Thought flow for destination recommendations (two-pass)
# ---------------------------------------------------------------------------

def destination_cot_flow(
    history: List[Dict],
    user_message: str,
    external_data: str = "",
) -> str:
    """
    Two-pass Chain-of-Thought for destination recommendations:
    
    Pass 1 (Reasoning): LLM produces structured step-by-step analysis.
      - This is NOT shown to the user
      - Can be logged for debugging and demo transcripts
      
    Pass 2 (Synthesis): LLM reads the analysis and writes a polished,
      user-facing response.
    
    Why two passes?
      - More reliable than "think step by step but don't show it"
      - Reasoning is inspectable for debugging
      - Synthesis focuses purely on communication quality
    """
    llm = get_chat_model()

    # --- Pass 1: Reasoning ---
    external_block = f"\n\nExternal data:\n{external_data}" if external_data else ""
    reasoning_prompt = COT_DESTINATION_REASONING_PROMPT.format(
        external_data_block=external_block
    )

    # Include conversation context so reasoning accounts for prior constraints
    reasoning_messages = [SystemMessage(content=reasoning_prompt)]
    for msg in history:
        if msg["role"] == "user":
            reasoning_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            reasoning_messages.append(AIMessage(content=msg["content"]))
    reasoning_messages.append(HumanMessage(content=user_message))

    reasoning_response = llm.invoke(reasoning_messages)
    reasoning_output = reasoning_response.content

    # --- Pass 2: Synthesis ---
    synthesis_prompt = COT_DESTINATION_SYNTHESIS_PROMPT.format(
        reasoning_output=reasoning_output
    )

    synthesis_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=synthesis_prompt),
    ]

    synthesis_response = llm.invoke(synthesis_messages)
    return synthesis_response.content


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def chat_stream(history: List[Dict], user_message: str) -> Iterable[str]:
    """
    Streaming version — yields text chunks for real-time UI display.
    Note: CoT destination flow is not streamed (it needs two passes).
    For destination queries, we return the full response after both passes.
    """
    # Step 1 & 2: Same routing and data fetching
    tool_decision = decide_tool_usage(user_message, history)
    external_data = fetch_external_data(tool_decision)
    intent = tool_decision["intent"]

    # CoT flow can't be easily streamed (needs two passes), so yield at once
    if intent == "destination_recommendation":
        result = destination_cot_flow(history, user_message, external_data)
        yield result
        return

    # Standard streaming for all other intents
    extra = CLARIFICATION_PROMPT if intent == "unclear" else HALLUCINATION_GUARD
    messages = build_messages(history, user_message, external_data, extra_system=extra)

    llm = get_chat_model()
    for chunk in llm.stream(messages):
        if isinstance(chunk.content, str):
            yield chunk.content
        elif isinstance(chunk.content, list):
            for part in chunk.content:
                if isinstance(part, str):
                    yield part
                elif isinstance(part, dict) and "text" in part:
                    yield part["text"]