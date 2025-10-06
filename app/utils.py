from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_and_split_pdfs(pdf_folder="pdfs", chunk_size=500, chunk_overlap=50):
    # Load PDFs
    loader = PyPDFDirectoryLoader(pdf_folder)
    data = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(data)

    return chunks
