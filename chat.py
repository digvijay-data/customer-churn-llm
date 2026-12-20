"""Ask the assistant from the terminal.  Usage: python chat.py  (type 'exit' to quit)"""

from src.rag_chain import ask_question

if __name__ == "__main__":
    while True:
        question = input("\nAsk a question: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        answer = ask_question(question)
        print(f"\n[{answer.mode}] {answer.answer}")
        for s in answer.sources:
            print(f"   source: {s['source']} > {s['section']}")
