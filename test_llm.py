from src.llm import get_llm

llm = get_llm()

response = llm.invoke("Say Hello in one sentence.")

print(response.content)