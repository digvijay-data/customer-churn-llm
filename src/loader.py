from langchain_community.document_loaders import DirectoryLoader, TextLoader


def load_documents():
    """
    Load all text documents from the docs folder.
    """

    loader = DirectoryLoader(
        path="docs",
        glob="*.txt",
        loader_cls=TextLoader
    )

    documents = loader.load()

    return documents