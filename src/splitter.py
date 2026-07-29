from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    """
    Split large documents into smaller chunks.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    return chunks