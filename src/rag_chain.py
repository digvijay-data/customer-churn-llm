from langchain_core.prompts import ChatPromptTemplate

from src.llm import get_llm
from src.retriever import get_retriever


def ask_question(question):

    llm = get_llm()

    retriever = get_retriever()

    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template(
        """
You are a Customer Churn AI Interview Assistant.

Use ONLY the context provided below.

If the answer is not present in the context, reply exactly:

I don't have enough information in my knowledge base.

Context:
{context}

Question:
{question}

Answer:
"""
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    return response.content