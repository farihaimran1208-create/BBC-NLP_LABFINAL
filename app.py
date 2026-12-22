import re
import string
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

try:
    from nltk.stem import PorterStemmer
    STEMMER = PorterStemmer()
except Exception:
    STEMMER = None

st.set_page_config(page_title="BBC News NLP Lab", page_icon="📰", layout="wide")
st.title("BBC News — Complete NLP Pipeline")
st.caption("Exam practical: preprocessing • BoW • TF-IDF • POS • NER • multiclass classification • evaluation")

DATA_FILE = Path(__file__).parent / "BBC-DATASET.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=["category", "text"]).copy()
    df["category"] = df["category"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    return df

def preprocess(text, use_stemming=True):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)       # remove URLs
    text = re.sub(r"\d+", " ", text)                         # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"[^a-z\s]", " ", text)                    # keep English letters
    tokens = re.findall(r"\b[a-z]+\b", text)                 # tokenization
    tokens = [w for w in tokens if w not in ENGLISH_STOP_WORDS]
    if use_stemming and STEMMER is not None:
        tokens = [STEMMER.stem(w) for w in tokens]
    return tokens

def clean_text(text):
    return " ".join(preprocess(text))

@st.cache_resource
def train_model(data_signature):
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.20, random_state=42,
        stratify=df["category"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, tokenizer=str.split,
                                  token_pattern=None, lowercase=False, ngram_range=(1, 2),
                                  max_features=12000)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, X_test, y_test, predictions

df = load_data()
signature = (len(df), int(df["text"].astype(str).str.len().sum()))
model, X_test, y_test, predictions = train_model(signature)

with st.sidebar:
    st.header("Dataset overview")
    st.metric("Documents", len(df))
    st.metric("Categories", df["category"].nunique())
    st.write("Class distribution")
    st.bar_chart(df["category"].value_counts())

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Preprocessing", "2. BoW & TF-IDF", "3. POS & NER",
    "4. Classification", "5. Evaluation"
])

with tab1:
    st.subheader("Text preprocessing")
    sample = st.text_area("Enter text to preprocess", value=str(df.iloc[0]["text"]), height=160)
    if st.button("Run preprocessing", key="prep"):
        raw_tokens = re.findall(r"\b\w+\b", str(sample).lower())
        final_tokens = preprocess(sample)
        c1, c2 = st.columns(2)
        c1.write("**Lowercased / punctuation and number removal**")
        c1.code(re.sub(r"[^a-z\s]", " ", re.sub(r"\d+", " ", str(sample).lower()).translate(str.maketrans("", "", string.punctuation))).strip()[:2500])
        c2.write("**Tokens after stop-word removal + stemming**")
        c2.write(final_tokens)
        st.write("**Final cleaned text**")
        st.code(" ".join(final_tokens))
        st.info(f"Token count before filtering: {len(raw_tokens)} | after filtering: {len(final_tokens)}")

with tab2:
    st.subheader("Numerical text representation")
    corpus = df["text"].head(20).tolist()
    bow = CountVectorizer(preprocessor=clean_text, tokenizer=str.split, token_pattern=None, lowercase=False, max_features=30)
    tfidf = TfidfVectorizer(preprocessor=clean_text, tokenizer=str.split, token_pattern=None, lowercase=False, max_features=30)
    bow_matrix = bow.fit_transform(corpus)
    tfidf_matrix = tfidf.fit_transform(corpus)
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Bag of Words (first 20 documents; up to 30 terms)**")
        st.dataframe(pd.DataFrame(bow_matrix.toarray(), columns=bow.get_feature_names_out()).head(10), use_container_width=True)
    with c2:
        st.write("**TF-IDF (first 20 documents; up to 30 terms)**")
        st.dataframe(pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf.get_feature_names_out()).head(10).round(3), use_container_width=True)
    st.caption("BoW stores term counts. TF-IDF gives higher weight to terms that are informative in a document and less common across the corpus.")

with tab3:
    st.subheader("Part-of-Speech tagging and Named Entity Recognition")
    ling_text = st.text_area("Text for linguistic analysis", value="Apple announced a new product in London on Monday.", height=100)
    if st.button("Analyze POS and NER", key="ling"):
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm")
            doc = nlp(ling_text)
            pos_df = pd.DataFrame([{"Token": t.text, "POS": t.pos_, "Tag": t.tag_, "Dependency": t.dep_} for t in doc])
            ent_df = pd.DataFrame([{"Entity": e.text, "Label": e.label_, "Description": spacy.explain(e.label_)} for e in doc.ents])
            st.write("**POS tagging**")
            st.dataframe(pos_df, use_container_width=True)
            st.write("**Named entities**")
            if len(ent_df):
                st.dataframe(ent_df, use_container_width=True)
            else:
                st.info("No named entities detected in this input.")
        except Exception:
            st.warning("spaCy English model is not installed. Run: python -m spacy download en_core_web_sm")
            st.write("The POS and NER section will work after installing the model. Do not present the fallback as actual POS/NER output.")

with tab4:
    st.subheader("Multiclass BBC news classification")
    st.write("The model is trained from the included BBC dataset using TF-IDF (unigrams + bigrams) and Logistic Regression.")
    new_text = st.text_area("Enter a new news paragraph", value="The team won the championship after a dramatic final match.", height=130)
    if st.button("Predict category", type="primary"):
        pred = model.predict([new_text])[0]
        probs = model.predict_proba([new_text])[0]
        classes = model.named_steps["classifier"].classes_
        st.success(f"Predicted category: {pred.upper()}")
        st.dataframe(pd.DataFrame({"Category": classes, "Probability": probs}).sort_values("Probability", ascending=False), use_container_width=True)
    st.write("**Try a dataset example**")
    chosen = st.selectbox("Select a document", range(min(10, len(df))), format_func=lambda i: f"Example {i+1} — actual: {df.iloc[i]['category']}")
    st.text_area("Selected document", value=df.iloc[chosen]["text"][:1500], height=120, disabled=True)
    if st.button("Classify selected example"):
        st.info(f"Actual: {df.iloc[chosen]['category']} | Predicted: {model.predict([df.iloc[chosen]['text']])[0]}")

with tab5:
    st.subheader("Model evaluation")
    accuracy = accuracy_score(y_test, predictions)
    st.metric("Test accuracy", f"{accuracy:.1%}")
    st.write("**Classification report (precision, recall, F1-score)**")
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
    labels = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, predictions, labels=labels)
    st.write("**Confusion matrix**")
    st.dataframe(pd.DataFrame(cm, index=[f"Actual {x}" for x in labels],
                              columns=[f"Predicted {x}" for x in labels]), use_container_width=True)
    st.caption("Accuracy is the proportion of correct predictions. Precision measures how many predicted items in a class are correct; recall measures how many actual items in a class are found; F1 is their harmonic mean.")
    st.warning("This uploaded workbook contains only 100 documents. Metrics can vary with the train/test split and should be interpreted cautiously; a larger dataset is preferable.")
