import streamlit as st

from services.llm_client import chat_with_history_stream


st.set_page_config(page_title="Travel Assistant (Navan Demo)", page_icon="✈️")

st.title("Travel Assistant ✈️")
st.write(
    "Initial demo of the interface. The assistant uses Anthropic via LangChain, keeps chat history, and streams responses."
)


if "messages" not in st.session_state:
    st.session_state.messages = []


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


if prompt := st.chat_input("Where are you planning to travel?"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_reply = ""

        try:
            with st.spinner("Thinking about your trip..."):
                for chunk in chat_with_history_stream(
                    st.session_state.messages, prompt
                ):
                    full_reply += chunk
                    placeholder.markdown(full_reply)
        except Exception as e:
            full_reply = (
                "There was an error talking to the LLM. "
                "Please check your Anthropic API key and try again.\n\n"
                f"Details: {e}"
            )
            placeholder.markdown(full_reply)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_reply}
    )

