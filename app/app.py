from flask import Flask, render_template, request
import os

# Import your IR functions
from src.index import build_index
from models.model_manager import save_all
from src.search import search

app = Flask(__name__)

# Build index only once (on startup)
DATA_PATH = "data/raw"

if not os.path.exists("models/vectorizer.pkl"):
    print("Building index...")
    vectorizer, doc_vectors, filenames = build_index(DATA_PATH)
    save_all(vectorizer, doc_vectors, filenames)
    print("Index created!")


@app.route("/", methods=["GET", "POST"])
def home():
    results = []

    if request.method == "POST":
        query = request.form.get("query")

        if query:
            search_results = search(query)

            # Format results
            for result in search_results:
                filename = result["filename"]
                score = result["score"]
                filepath = os.path.join(DATA_PATH, filename)

                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        preview = f.read()[:300]
                except:
                    preview = "Preview not available."

                results.append({
                    "filename": filename,
                    "score": round(float(score), 4),
                    "preview": preview
                })

    return render_template("index.html", results=results)


if __name__ == "__main__":
    app.run(debug=True)