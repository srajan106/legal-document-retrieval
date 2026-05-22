from sklearn.metrics.pairwise import cosine_similarity
from src.preprocess import preprocess
from models.model_manager import load_all


def search(query, top_k=5):
    """
    Search for relevant documents
    """
    # Load saved model
    vectorizer, doc_vectors, filenames = load_all()

    if not query.strip():
        raise ValueError("Query cannot be empty!")

    # Preprocess query
    query = preprocess(query)

    # Convert query to vector
    query_vector = vectorizer.transform([query])

    # Compute cosine similarity
    similarity = cosine_similarity(query_vector, doc_vectors)

    # Sort results (highest score first)
    ranked_indices = similarity[0].argsort()[::-1]

    results = []
    for idx in ranked_indices[:top_k]:
        results.append({
            "filename": filenames[idx],
            "score": float(similarity[0][idx])
        })

    return results


if __name__ == "__main__":
    # Test search manually
    while True:
        query = input("\nEnter query (or 'exit'): ")

        if query.lower() == "exit":
            break

        results = search(query)

        print("\nTop Results:\n")
        for r in results:
            print(f"{r['filename']} → Score: {r['score']:.4f}")