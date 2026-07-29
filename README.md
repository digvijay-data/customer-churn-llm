# Customer Churn AI Assistant

This project is a Retrieval-Augmented Generation (RAG) chatbot that answers questions about a Customer Churn Prediction machine learning project.

Instead of using a general-purpose AI model alone, the chatbot searches project documents using FAISS vector search and then generates answers with Groq's Llama model through LangChain.

The main goal of this project was to understand how modern LLM applications are built by combining embeddings, vector databases and large language models.

## What this project can do

- Answer questions related to the Customer Churn Prediction project
- Retrieve relevant information from project documents
- Generate context-aware responses using an LLM
- Simple web interface built with Flask

## Tech Stack

- Python
- Flask
- LangChain
- FAISS
- Sentence Transformers
- Groq (Llama 3.3 70B)
- HTML
- CSS
- JavaScript

## Project Structure

```
customer-churn-llm/
│
├── app.py
├── docs/
├── src/
├── templates/
├── static/
├── vectorstore/
├── requirements.txt
└── README.md
```

## How it Works

1. Project documents are loaded from the `docs` folder.
2. Documents are split into smaller chunks.
3. Each chunk is converted into embeddings.
4. Embeddings are stored in a FAISS vector database.
5. When a user asks a question, the most relevant chunks are retrieved.
6. Groq Llama generates an answer using only the retrieved context.

## Running the Project

Clone the repository

```bash
git clone <your-repository-url>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file

```env
GROQ_API_KEY=your_api_key
```

Run the application

```bash
python app.py
```

Open your browser and visit

```
http://127.0.0.1:5000
```

## Sample Questions

- What is customer churn?
- Which machine learning model was used?
- What are the features in the dataset?
- How does the prediction system work?

## Future Improvements

- PDF document support
- Chat history
- Multiple document collections
- Deployment on Render

## Author

**Digvijay chauhan**

AI & Machine Learning Enthusiast