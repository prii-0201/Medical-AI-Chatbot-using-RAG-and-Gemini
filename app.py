
import os
import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

st.set_page_config(
    page_title="Medical AI Chatbot",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Medical AI Chatbot")
st.caption("Ask questions using your medical PDF documents.")

# API Key
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY not found. Set your Gemini API key in PowerShell.")
    st.stop()

# Load AI model
@st.cache_resource
def load_qa_chain():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.5,
        max_output_tokens=1024
    )

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "vectorstore/db_faiss",
        embedding_model,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(search_kwargs={"k": 3})

    prompt = PromptTemplate(
        template="""
You are a medical information assistant.
Answer using only the provided context.
Give a complete answer in simple language.
If information is unavailable, say:
"I don't know based on the provided medical documents."

Context:
{context}

Question:
{question}

Answer:
""",
        input_variables=["context", "question"]
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

# Load chatbot
try:
    qa_chain = load_qa_chain()
except Exception as e:
    st.error(f"Error loading chatbot: {e}")
    st.stop()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display old messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📚 View PDF Sources"):
                for source in message["sources"]:
                    st.write(source)

# New question
if question := st.chat_input("Ask your medical question..."):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching medical documents..."):
            try:
                response = qa_chain.invoke({"query": question})

                answer = response["result"]
                st.markdown(answer)

                sources = [
                    f"{doc.metadata.get('source', 'Unknown')} - Page {doc.metadata.get('page', 'Unknown')}"
                    for doc in response["source_documents"]
                ]

                with st.expander("📚 View PDF Sources"):
                    for source in sources:
                        st.write(source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Error: {e}")

st.sidebar.title("About")
st.sidebar.write(
    "This chatbot answers questions using your medical PDF documents."
)
st.sidebar.warning(
    "Educational information only. Not a substitute for professional medical advice."
)
