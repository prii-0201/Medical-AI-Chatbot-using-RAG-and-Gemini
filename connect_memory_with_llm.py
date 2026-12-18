
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate



GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Please set your Gemini API key.")

# Hugging Face model
HUGGINGFACE_REPO_ID = "deepseek-ai/DeepSeek-V3-0324"


# Load LLM using Hugging Face OpenAI-compatible API
def load_llm():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.5,
        max_output_tokens=1024
    )
    return llm


# Custom prompt
CUSTOM_PROMPT_TEMPLATE = """
You are a helpful medical information assistant.

Answer the user's question clearly using only the provided context.

Give a complete answer in simple language.
Do not stop after writing an introductory phrase.
If the answer is not available in the context, say:
"I don't know based on the provided medical documents."

Context:
{context}

Question:
{question}

Answer:
"""

PROMPT = PromptTemplate(
    template=CUSTOM_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)


# Load embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Load FAISS database
DB_FAISS_PATH = "vectorstore/db_faiss"

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)


# Create retriever
retriever = db.as_retriever(
    search_kwargs={"k": 3}
)


# Load language model
llm = load_llm()


# Create Retrieval QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)

print("Medical Chatbot is starting...")
print("Loading completed. Ready for questions!")
# Ask questions
while True:

    user_query = input("\nWrite Query Here: ")

    if user_query.lower() in ["exit", "quit", "stop"]:
        print("Chatbot stopped.")
        break

    if not user_query.strip():
        print("Please enter a question.")
        continue

    try:
        response = qa_chain.invoke({"query": user_query})

        print("\nRESULT:")
        print(response["result"])

        print("\nSOURCE DOCUMENTS:")
        for doc in response["source_documents"]:
            print(doc.metadata)

    except Exception as e:
        print("\nERROR:", str(e))
