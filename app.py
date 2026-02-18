import streamlit as st

from services.llm_client import chat_stream
from test_cases import TEST_CASES


st.set_page_config(page_title="Travel Assistant (Navan Demo)", page_icon="✈️")

# ── Sidebar: test case buttons ────────────────────────────────────────

with st.sidebar:
    st.header("Test Scenarios")
    st.caption(
        "Click a button to send a pre-built query. "
        "Use them in order within a category to test follow-ups and context."
    )

    if st.button("Clear conversation", type="secondary", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pop("pending_test_message", None)
        st.rerun()

    st.divider()

    for category, cases in TEST_CASES.items():
        st.subheader(category)
        for label, message in cases:
            if st.button(label, key=f"test_{label}", use_container_width=True):
                st.session_state.pending_test_message = message
                st.rerun()


# ── Main chat area ────────────────────────────────────────────────────

st.title("Travel Assistant")
st.caption(
    "AI-powered travel planning assistant · Anthropic + LangChain · "
    "Real-time weather via Open-Meteo"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Accept input from either the chat box or a test-case button
prompt = st.chat_input("Where are you planning to travel?")

if prompt is None and "pending_test_message" in st.session_state:
    prompt = st.session_state.pop("pending_test_message")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_reply = ""

        try:
            # Show a thinking indicator until the first token arrives
            with placeholder.status("Thinking...", expanded=False) as thinking:
                stream = iter(chat_stream(st.session_state.messages, prompt))
                first_chunk = next(stream)  # blocks until routing + first token
                thinking.update(label="Thinking...", state="complete")

            # First token arrived — switch to streaming markdown
            full_reply = first_chunk
            placeholder.markdown(full_reply)

            for chunk in stream:
                full_reply += chunk
                placeholder.markdown(full_reply)

        except StopIteration:
            # Model returned an empty response
            full_reply = "I didn't get a response. Could you try rephrasing?"
            placeholder.markdown(full_reply)
        except Exception as e:
            full_reply = (
                "There was an error talking to the LLM. "
                "Please check your Anthropic API key and balance, then try again.\n\n"
                f"Details: `{e}`"
            )
            placeholder.markdown(full_reply)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_reply}
    )