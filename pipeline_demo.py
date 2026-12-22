"""Standalone NLP pipeline demo for the BBC dataset."""
import re, string
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from nltk.stem import PorterStemmer

DATA = "BBC-DATASET.csv"
stemmer = PorterStemmer()

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = re.findall(r"\b[a-z]+\b", text)
    tokens = [stemmer.stem(w) for w in tokens if w not in ENGLISH_STOP_WORDS]
    return tokens

df = pd.read_csv(DATA).dropna(subset=["category", "text"])
df["clean_text"] = df["text"].apply(lambda x: " ".join(preprocess(x)))

print("Dataset shape:", df.shape)
print("\\nClass counts:\\n", df["category"].value_counts())
print("\\nPreprocessing example:")
print("Original:", df.loc[0, "text"][:300])
print("Tokens:", preprocess(df.loc[0, "text"])[:40])

bow = CountVectorizer(max_features=20)
tfidf = TfidfVectorizer(max_features=20)
print("\\nBoW matrix shape:", bow.fit_transform(df["clean_text"]).shape)
print("TF-IDF matrix shape:", tfidf.fit_transform(df["clean_text"]).shape)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
)
model = LogisticRegression(max_iter=1500, class_weight="balanced")
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("\\nAccuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, zero_division=0))
sample = "The company announced increased profits after strong quarterly sales."
print("New text prediction:", model.predict([ " ".join(preprocess(sample)) ])[0])

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    doc = nlp("Apple announced a new product in London on Monday.")
    print("\\nPOS:", [(t.text, t.pos_) for t in doc])
    print("NER:", [(e.text, e.label_) for e in doc.ents])
except Exception:
    print("\\nFor POS/NER install model: python -m spacy download en_core_web_sm")
