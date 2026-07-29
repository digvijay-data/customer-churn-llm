from src.loader import load_documents


def main():
    documents = load_documents()

    print(f"\nTotal Documents Loaded : {len(documents)}\n")

    for index, document in enumerate(documents, start=1):
        print("=" * 60)
        print(f"Document {index}")
        print("=" * 60)
        print(document.page_content[:300])
        print()


if __name__ == "__main__":
    main()