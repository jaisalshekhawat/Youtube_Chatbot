import streamlit as st

import config
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from rag import YouTubeRAG

st.set_page_config(
    page_title="YouTube Transcript Chatbot",
    page_icon="🎥",
    layout="wide",
)

st.title("🎥 YouTube Transcript Chatbot")
st.write("Ask questions about any YouTube video's transcript using RAG.")


@st.cache_resource
def get_models():
    embeddings = GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        google_api_key=config.GEMINI_API_KEY,
    )
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL,
        temperature=config.TEMPERATURE,
        max_output_tokens=config.MAX_NEW_TOKENS,
        google_api_key=config.GEMINI_API_KEY,
    )
    return embeddings, llm


if not config.GEMINI_API_KEY:
    st.error("GEMINI_API_KEY is missing. Add it in your environment or secrets.")
    st.stop()

if "rag" not in st.session_state:
    emb, llm = get_models()
    st.session_state.rag = YouTubeRAG(emb, llm)

if "video_loaded" not in st.session_state:
    st.session_state.video_loaded = False

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Video")

    video_url = st.text_input("Enter YouTube URL")

    if st.button("Load Transcript"):
        if video_url.strip() == "":
            st.warning("Please enter a YouTube URL.")
        else:
            with st.spinner("Fetching transcript..."):
                try:
                    chunks = st.session_state.rag.load_video(video_url)
                    st.session_state.video_loaded = True
                    st.session_state.messages = []
                    st.success(f"Transcript loaded! Chunks created: {chunks}")
                except Exception:
                    st.error(
                        "Couldn't fetch the transcript. YouTube often blocks "
                        "requests from cloud servers. Paste the transcript below instead."
                    )

    with st.expander("Or paste a transcript"):
        pasted = st.text_area("Transcript text", height=200)

        if st.button("Load Pasted Transcript"):
            if pasted.strip() == "":
                st.warning("Please paste some text.")
            else:
                with st.spinner("Indexing..."):
                    try:
                        chunks = st.session_state.rag.load_text(pasted)
                        st.session_state.video_loaded = True
                        st.session_state.messages = []
                        st.success(f"Transcript loaded! Chunks created: {chunks}")
                    except Exception as e:
                        st.error(str(e))

    st.divider()

    if st.button("Summarize Video"):
        if not st.session_state.video_loaded:
            st.warning("Load a video first.")
        else:
            with st.spinner("Generating summary..."):
                summary = st.session_state.rag.summarize()
            st.session_state.messages.append(
                {"role": "assistant", "content": f"**Summary**\n\n{summary}"}
            )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask something about the transcript...")

if question:
    if not st.session_state.video_loaded:
        st.warning("Please load a transcript first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.spinner("Thinking..."):
            answer, docs = st.session_state.rag.ask(question)

        with st.chat_message("assistant"):
            st.markdown(answer)

            with st.expander("Retrieved Context"):
                for i, doc in enumerate(docs):
                    st.markdown(f"### Chunk {i+1}")
                    st.write(doc.page_content)
                    st.divider()

        st.session_state.messages.append({"role": "assistant", "content": answer})
