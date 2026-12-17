# CodeAlpha FAQ Chatbot

An interactive FAQ chatbot built for **CodeAlpha AI Internship – Task 2**. It uses lightweight NLP preprocessing, TF-IDF features, and cosine similarity to retrieve the closest FAQ answer.

## Features
- Chat-style Streamlit interface
- Curated FAQ question/answer knowledge base
- Text normalization and cleaning
- TF-IDF vectorization with unigrams and bigrams
- Cosine similarity ranking
- Low-confidence fallback response
- Conversation history and FAQ topic browser

## Tech stack
Python · Streamlit · scikit-learn · TF-IDF · cosine similarity

## Run locally
```bash
git clone https://github.com/uamaan5/CodeAlpha_FAQChatbot.git
cd CodeAlpha_FAQChatbot
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL shown by Streamlit (usually http://localhost:8501).

## How it works
1. FAQ questions are normalized (lowercase, punctuation removal, whitespace cleanup).
2. `TfidfVectorizer` converts FAQ questions into numeric feature vectors.
3. A user's question is transformed using the same vectorizer.
4. Cosine similarity scores each FAQ against the user query.
5. The highest-scoring answer is returned if it passes the confidence threshold; otherwise the bot asks the user to rephrase.

## Customize the knowledge base
Edit the `FAQS` list in `app.py`. Add tuples in this format:
```python
("Your question?", "Your answer.")
```

## Limitations
This is a retrieval-based FAQ bot, not a generative AI assistant. It answers only from the FAQ dataset. Similarity is a matching score, not a calibrated probability of correctness.

## CodeAlpha task mapping
| Requirement | Implementation |
|---|---|
| Collect FAQs | `FAQS` question-answer dataset |
| NLP preprocessing | `clean_text()` |
| Similarity matching | TF-IDF + cosine similarity |
| Best matching answer | `get_answer()` |
| Chat UI | Streamlit chat-style interface |
