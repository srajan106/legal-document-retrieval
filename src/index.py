import os
from sklearn.feature_extraction.text import TfidfVectorizer
from src.preprocess import preprocess
from models.model_manager import save_all


def load_documents(folder_path):
    """
    Load all text documents from a folder
    """
    documents = []
    filenames = []

    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            filepath = os.path.join(folder_path, file)
            with open(filepath, "r", encoding="utf-8") as f:
                documents.append(f.read())
                filenames.append(file)

    return documents, filenames


def build_index(folder_path):
    """
    Build TF-IDF index from documents
    """
    documents, filenames = load_documents(folder_path)

    if not documents:
        raise ValueError("No documents found in the folder!")

    # Preprocess documents
    processed_docs = [preprocess(doc) for doc in documents]

    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer()
    doc_vectors = vectorizer.fit_transform(processed_docs)

    return vectorizer, doc_vectors, filenames


def build_and_save_index(folder_path):
    """
    Build index and save it to models/
    """
    vectorizer, doc_vectors, filenames = build_index(folder_path)

    # Save using model_manager
    save_all(vectorizer, doc_vectors, filenames)

    print("✅ Index built and saved successfully!")


if __name__ == "__main__":
    # Run directly for testing
    DATA_PATH = "data/raw"
    build_and_save_index(DATA_PATH)