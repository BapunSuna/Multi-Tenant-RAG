import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Multi-Tenant RAG", layout="centered")
st.title("Multi-Tenant Enterprise Knowledge Engine")
st.header("A platform for Research")


def render_sources(sources: list[dict]) -> None:
    """Render retrieved source chunks inside a collapsible expander."""
    if not sources:
        return
    with st.expander("View Retrieved Sources"):
        for i, src in enumerate(sources, 1):
            st.markdown(
                f"**{i}. {src.get('file_name', 'Unknown')}** "
                f"(Score: `{src.get('score')}`)\n\n"
                f"> {src.get('text_preview', '')}..."
            )


# 1. Sidebar for Tenant Settings & PDF Ingestion
with st.sidebar:
    st.header("Tenant Settings")
    tenant_id = st.text_input("Tenant ID", value="tenant_a").strip()
    top_k = st.slider("Top-K Sources", min_value=1, max_value=10, value=3)

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Upload PDF for Tenant")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file and st.button("Ingest Document", type="primary"):
        if not tenant_id:
            st.error("Please enter a Tenant ID first.")
        else:
            with st.spinner(f"Ingesting '{uploaded_file.name}' for '{tenant_id}'..."):
                try:
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    }
                    resp = requests.post(
                        f"{API_BASE_URL}/ingest",
                        data={"tenant_id": tenant_id},
                        files=files,
                        timeout=600,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.success(data.get("message", "Document ingested successfully!"))
                except requests.exceptions.ReadTimeout:
                    st.warning(
                        "Ingestion is still running in the background on the server. Wait a moment before querying."
                    )
                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach FastAPI on port 8000. Start Uvicorn first.")
                except requests.exceptions.HTTPError:
                    st.error(f"Ingestion failed ({resp.status_code}): {resp.text}")


# 2. Initialize & Render Persistent Chat History (with Sources)
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))


# 3. Accept User Input and Query FastAPI Backend
if prompt := st.chat_input("Ask a question about your documents..."):
    if not tenant_id:
        st.error("Please enter a Tenant ID in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/query",
                    json={
                        "tenant_id": tenant_id,
                        "question": prompt,
                        "top_k": top_k,
                    },
                    timeout=60,
                )
                response.raise_for_status()
                data = response.json()

                answer = data.get("answer", "No response returned.")
                sources = data.get("sources", [])

                st.markdown(answer)
                render_sources(sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to FastAPI. Make sure Uvicorn is running on port 8000."
                )
            except requests.exceptions.HTTPError:
                st.error(f"API Error ({response.status_code}): {response.text}")
