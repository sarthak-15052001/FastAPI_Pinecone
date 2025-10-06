import os
from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv

from app.utils import load_and_split_pdfs
from app.embeddings import get_embedding_model
from app.vectorstore import init_pinecone, create_vectorstore
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq      # Or Groq if you want


load_dotenv()

app = FastAPI(title="FastAPI + Pinecone + LangChain Demo")

# -----------------------------
# Load and initialize components
# -----------------------------
print("Loading PDFs...")
chunks = load_and_split_pdfs()

print("Loading embedding model...")
embedding_model = get_embedding_model()

print("Initializing Pinecone...")
index = init_pinecone()

print("Creating vector store...")
vector_store = create_vectorstore(chunks, embedding_model)

# Setup Retriever + LLM
retriever = vector_store.as_retriever()
llm = ChatGroq(groq_api_key=GROQ_API_KEY, model="llama-3.1-8b-instant")  # Replace with Groq if needed
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)



# -----------------------------
# API Endpoints
# -----------------------------
@app.get("/")
def home():
    return {"message": "FastAPI + Pinecone + LangChain is running!"}

@app.get("/query")
def query_answer(q: str):
    if not q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")
    result = qa.run(q)
    return {"query": q, "answer": result}
