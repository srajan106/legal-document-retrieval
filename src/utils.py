def print_results(results):
    """
    Display search results
    """
    print("\nTop Results:\n")

    for i, (filename, score) in enumerate(results, start=1):
        print(f"{i}. {filename}  (Score: {score:.4f})")