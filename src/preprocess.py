import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required resources (run once)
nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def preprocess(text):
    """
    Clean and preprocess text
    """
    text = text.lower()
    tokens = word_tokenize(text)

    # Remove punctuation and stopwords
    tokens = [
        word for word in tokens
        if word not in stop_words and word not in string.punctuation
    ]

    return " ".join(tokens)