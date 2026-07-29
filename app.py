from flask import Flask, render_template, request, jsonify

from src.rag_chain import ask_question

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():

    question = request.json.get("question")

    answer = ask_question(question)

    return jsonify({"answer": answer})


if __name__ == "__main__":
    app.run(debug=True)