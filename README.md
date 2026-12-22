# BBC News NLP Lab — Exam Project

This is a fresh project built from the uploaded `BBC-DATASET.xlsx` and the uploaded NLP Final Lab examination sheet. It does **not** reuse the previous project.

## Exam tasks covered

1. **Preprocessing (5 marks):** lowercasing, URL/number/punctuation removal with regular expressions, tokenization, English stop-word removal, and Porter stemming.
2. **Text representation (5 marks):** Bag of Words and TF-IDF matrices.
3. **Linguistic analysis (5 marks):** POS tagging and NER using spaCy's English model.
4. **Multiclass classification (8 marks):** TF-IDF + Logistic Regression, trained on the BBC category labels; new text predictions and class probabilities.
5. **Evaluation (4 marks):** accuracy, precision, recall, F1-score, and confusion matrix.
6. **Deployment (8 marks):** Streamlit web interface suitable for GitHub and Streamlit Community Cloud.

## Important dataset note

The uploaded workbook has **100 rows**, two columns (`category`, `text`), and five labels: business, sport, politics, entertainment, and tech. This is a small subset, so the model's score is only a demonstration and may vary. It is not appropriate to claim that the model has been validated on a large BBC corpus.

## Run locally

1. Install Python 3.10 or newer.
2. Extract this ZIP folder.
3. Open a terminal in the extracted `BBC_NLP_Exam_Project` folder.
4. Create and activate a virtual environment (recommended):

   Windows:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
6. Download spaCy's English model (required for POS and NER):
   ```bash
   python -m spacy download en_core_web_sm
   ```
7. Start the app:
   ```bash
   streamlit run app.py
   ```
8. A browser tab opens. Use the five tabs to demonstrate each exam task.

## Upload to GitHub

1. Sign in to GitHub and create a **new public repository**, e.g. `bbc-news-nlp-exam`.
2. Extract the ZIP on your computer.
3. Open the repository and choose **Add file → Upload files**.
4. Upload `app.py`, `requirements.txt`, `BBC-DATASET.csv`, and `README.md` (you may also upload `.gitignore`).
5. Commit the files to the `main` branch.
6. Keep `app.py`, `requirements.txt`, and `BBC-DATASET.csv` in the repository root (same level).

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in using GitHub.
2. Select **Create app**.
3. Choose your repository, branch `main`, and main file path `app.py`.
4. Click **Deploy** and wait for package installation.
5. Open the generated app URL and test all five tabs.
6. If deployment fails, open **Manage app → Logs**. Check that the three project files are in the repository root and that `requirements.txt` is correct.

### POS/NER deployment note

The supplied `requirements.txt` includes the spaCy English model wheel, so Streamlit Cloud should install it during deployment. For local setup, the same model is included through `requirements.txt`; if it is missing, run:

```bash
python -m spacy download en_core_web_sm
```

## Suggested exam demonstration order

1. Open **Preprocessing**, paste a paragraph, and click **Run preprocessing**. Explain the order: lowercase → regex cleaning → tokenize → remove stop words → stem.
2. Open **BoW & TF-IDF**. Point out that BoW contains raw counts while TF-IDF contains weighted values.
3. Open **POS & NER**. Paste a sentence containing a person, organization, and location; click **Analyze POS and NER**. Explain POS as grammatical role and NER as identifying named entities.
4. Open **Classification**. Enter a new news paragraph and click **Predict category**. Show the predicted class and probabilities.
5. Open **Evaluation**. Explain accuracy, precision, recall, F1-score, and the confusion matrix.
6. Open the deployed Streamlit URL to demonstrate the same workflow online.

## Example text to test

- **Sport:** The team won the championship after a dramatic final match.
- **Business:** The company reported higher profits after revenue increased this quarter.
- **Politics:** The government announced a new policy ahead of the national election.
- **Entertainment:** The film won several awards at the international cinema festival.
- **Tech:** The technology company launched a new smartphone with artificial intelligence features.

## Files

- `app.py` — complete interactive NLP pipeline and classifier.
- `BBC-DATASET.csv` — converted dataset used by the app.
- `requirements.txt` — Python dependencies.
- `README.md` — setup, GitHub, Streamlit deployment, and exam walkthrough.
