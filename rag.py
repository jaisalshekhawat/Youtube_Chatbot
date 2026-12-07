import os

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.proxies import WebshareProxyConfig

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config


class YouTubeRAG:

    def __init__(self, embeddings, llm):
        self.embeddings = embeddings
        self.llm = llm

        self.vector_store = None
        self.retriever = None

        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are an intelligent, helpful assistant answering questions about a YouTube video.

Answer ONLY from the provided context.

IMPORTANT:
- Give a natural, complete answer in human language.
- Do NOT simply copy or repeat the transcript.
- Summarize and synthesize the relevant information.
- Be clear and concise.
- Do not mention "chunks", "retrieved context", or the RAG system.
- If the answer cannot be found in the context, say exactly:
"I don't know based on the provided transcript."

Context:
{context}

Question:
{question}

Natural Answer:
""",
        )

        self.chain = self.prompt | self.llm | StrOutputParser()

    def extract_video_id(self, url):
        url = url.strip()

        if "watch?v=" in url:
            return url.split("watch?v=")[1].split("&")[0]

        if "youtu.be/" in url:
            return url.split("youtu.be/")[1].split("?")[0]

        return url

    def _get_api(self):
        username = os.getenv("WEBSHARE_USERNAME")
        password = os.getenv("WEBSHARE_PASSWORD")

        if username and password:
            return YouTubeTranscriptApi(
                proxy_config=WebshareProxyConfig(
                    proxy_username=username,
                    proxy_password=password,
                )
            )

        return YouTubeTranscriptApi()

    def fetch_transcript(self, url):
        video_id = self.extract_video_id(url)
        transcript = self._get_api().fetch(video_id, languages=["en"])
        return " ".join(snippet.text for snippet in transcript)

    def load_text(self, transcript_text):
        transcript_text = transcript_text.strip()

        if not transcript_text:
            raise ValueError("Transcript is empty.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )

        chunks = splitter.create_documents([transcript_text])

        self.vector_store = FAISS.from_documents(chunks, self.embeddings)

        self.retriever = self.vector_store.as_retriever(
            search_type=config.SEARCH_TYPE,
            search_kwargs={"k": config.TOP_K},
        )

        return len(chunks)

    def load_video(self, url):
        return self.load_text(self.fetch_transcript(url))

    def ask(self, question):
        docs = self.retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)
        answer = self.chain.invoke({"context": context, "question": question})
        return answer, docs

    def summarize(self):
        answer, _ = self.ask("Summarize this video in bullet points.")
        return answer
