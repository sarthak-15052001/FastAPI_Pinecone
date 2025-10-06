import os
from pinecone import Pinecone, ServerlessSpec
from langchain.vectorstores import Pinecone as PineconeVectorStore


# Load Pinecone credentials
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "fastapi-demo")

# Initialize Pinecone client
def init_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # List existing indexes
    existing_indexes = [index.name for index in pc.list_indexes()]
    print("Existing indexes:", existing_indexes)

    # If index doesn't exist, create one
    if INDEX_NAME not in existing_indexes:
        print(f"Creating new index: {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,  # Must match embedding model dimension
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",   # or "gcp"
                region="us-east-1"  # or your preferred region
            )
        )

    # Connect to the index
    index = pc.Index(INDEX_NAME)
    print(f"✅ Connected to Pinecone index: {INDEX_NAME}")
    return index


# Create LangChain Vector Store
def create_vectorstore(chunks, embedding_model):
    return PineconeVectorStore.from_texts(
        texts=[chunk.page_content for chunk in chunks],
        embedding=embedding_model,
        index_name=INDEX_NAME
    )
