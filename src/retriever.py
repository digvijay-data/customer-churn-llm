from langchain_community.vectorstores import FAISS

from src.embedding import get_embedding_model


def load_vector_store():

    embedding = get_embedding_model()

    vector_store = FAISS.load_local(
        "vectorstore",
        embedding,
        allow_dangerous_deserialization=True
    )

    return vector_store


def get_retriever():

    vector_store = load_vector_store()

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever