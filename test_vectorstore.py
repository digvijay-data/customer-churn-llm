from src.loader import load_documents
from src.splitter import split_documents
from src.vector_store import create_vector_store


documents = load_documents()

chunks = split_documents(documents)

vector_db = create_vector_store(chunks)

print("Vector Database Created Successfully")