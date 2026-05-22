import os
from src.index import build_and_save_index
from src.search import search

DATA_PATH = "data/raw"
MODEL_FILES = [
    "models/vectorizer.pkl",
    "models/doc_vectors.pkl",
    "models/filenames.pkl"
]


def models_exist():
    """
    Check if model files already exist
    """
    return all(os.path.exists(path) for path in MODEL_FILES)


def ensure_index():
    """
    Build index if not already present
    """
    if not models_exist():
        print("⚙️ No existing model found. Building index...")
        build_and_save_index(DATA_PATH)
    else:
        print("✅ Model already exists. Skipping indexing.")


def run_search_loop():
    """
    Interactive search loop
    """
    print("\n🔍 Legal Document Retrieval System")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Enter your legal query: ").strip()

        if query.lower() == "exit":
            print("👋 Exiting system.")
            break

        if not query:
            print("⚠️ Please enter a valid query.")
            continue

        try:
            results = search(query)

            if not results:
                print("❌ No results found.")
                continue

            print("\n📄 Top Results:\n")

            for i, result in enumerate(results, start=1):
                print(f"{i}. {result['filename']}")
                print(f"   Score: {result['score']:.4f}\n")

        except Exception as e:
            print("❌ Error:", str(e))


if __name__ == "__main__":
    ensure_index()
    run_search_loop()