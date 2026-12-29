import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"


st.set_page_config(page_title="Multi-Tenant-RAG", layout="centered")
st.title("🚀 Multi Tenant Enterprise Knowledge Engine")
st.header("A Place for research")
# 1. Sidebar for tenant selection & retrieval settings
with st.sidebar:
    tenant_id = st.text_input("Tenant ID", value="tenant_a").strip()
    top_k = st.slider("Top-K Sources", min_value=1, max_value=10, value=3)


# 2. Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 3. Accept user input and send to FastAPI backend
if prompt := st.chat_input("Aska a question about your documents"):
    if not tenant_id:
        st.error("Please enter a Tenant ID in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Send POST request to FastAPI /query endpoint
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/query",
                    json={"tenant_id": tenant_id, "question": prompt, "top_k": top_k},
                    timeout=60,
                )
                response.raise_for_status()
                data = response.json()

                answer = data.get("answer", "No response returned.")
                st.markdown(answer)

                # Show retrieved sources in an expander
                sources = data.get("sources", [])
                if sources:
                    with st.expander("View Retrieved Sources"):
                        for i, src in enumerate(sources, 1):
                            st.markdown(
                                f"**{i}. {src.get('file_name', 'Unknown')}** "
                                f"(Score: `{src.get('score')}`)\n\n"
                                f"> {src.get('text_preview', '')}..."
                            )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to FastAPI. Make sure Uvicorn is running on port 8000."
                )
            except requests.exceptions.HTTPError as err:
                st.error(f"API Error ({response.status_code}): {response.text}")
