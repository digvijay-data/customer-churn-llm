from langchain_community.vectorstores import FAISS

from src.embedding import get_embedding_model


def create_vector_store(chunks):

    embedding = get_embedding_model()

    vector_store = FAISS.from_documents(
        chunks,
        embedding
    )

    vector_store.save_local("vectorstore")

    return vector_store