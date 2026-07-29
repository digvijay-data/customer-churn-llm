from src.rag_chain import ask_question


while True:

    question = input("\nAsk Question : ")

    if question.lower() == "exit":
        break

    answer = ask_question(question)

    print("\nAI Answer\n")
    print(answer)