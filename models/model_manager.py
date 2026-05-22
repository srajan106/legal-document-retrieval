import os
import pickle

MODEL_PATH = "models"

def save_pickle(obj, filename):
    """
    Save any object as pickle
    """
    os.makedirs(MODEL_PATH, exist_ok=True)
    filepath = os.path.join(MODEL_PATH, filename)

    with open(filepath, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(filename):
    """
    Load pickle object
    """
    filepath = os.path.join(MODEL_PATH, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filename} not found in models folder")

    with open(filepath, "rb") as f:
        return pickle.load(f)


def save_all(vectorizer, doc_vectors, filenames):
    """
    Save all model components
    """
    save_pickle(vectorizer, "vectorizer.pkl")
    save_pickle(doc_vectors, "doc_vectors.pkl")
    save_pickle(filenames, "filenames.pkl")


def load_all():
    """
    Load all model components
    """
    vectorizer = load_pickle("vectorizer.pkl")
    doc_vectors = load_pickle("doc_vectors.pkl")
    filenames = load_pickle("filenames.pkl")

    return vectorizer, doc_vectors, filenames