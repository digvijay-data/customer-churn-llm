from src.retriever import get_retriever

retriever = get_retriever()

query = "What is customer churn?"

documents = retriever.invoke(query)

print()

for i, doc in enumerate(documents, start=1):

    print("=" * 70)
    print(f"Document {i}")
    print("=" * 70)

    print(doc.page_content)

    print()