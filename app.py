import re
import html
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AskMate | FAQ Assistant", page_icon="🤖", layout="centered")

FAQS = [
    ("What is CodeAlpha?", "CodeAlpha is a software development company that offers internship opportunities and practical project experience."),
    ("How many projects must I complete?", "According to the internship instructions, complete at least two or three tasks from your assigned domain. Check your coordinator's latest instructions for your batch."),
    ("How do I submit my project?", "Upload the complete source code to GitHub using the required repository naming format, share a project explanation video on LinkedIn with the repository link, and submit through the official submission form."),
    ("What should I name my GitHub repository?", "Use the format CodeAlpha_ProjectName. For example: CodeAlpha_FAQChatbot."),
    ("Do I need to post on LinkedIn?", "The instructions ask interns to share internship status and post a project explanation video on LinkedIn, tagging @CodeAlpha."),
    ("What are the internship perks?", "The overview lists an offer letter, completion certificate, unique ID certificate, possible letter of recommendation based on performance, job opportunities or placement support, and resume-building support."),
    ("What is an FAQ chatbot?", "An FAQ chatbot matches a user's question with a stored frequently asked question and returns the most relevant answer."),
    ("How does this chatbot match questions?", "It cleans and normalizes text, converts FAQ questions into TF-IDF vectors, and uses cosine similarity to find the closest match."),
    ("What is NLP?", "Natural Language Processing (NLP) is a field of AI that helps computers process and understand human language."),
    ("What is cosine similarity?", "Cosine similarity measures how similar two vectors are by comparing the angle between them. A higher score indicates more similar text."),
    ("How do I run this project?", "Install the packages using pip install -r requirements.txt, then run streamlit run app.py from the project folder."),
    ("Can I add my own FAQs?", "Yes. Add more question-answer pairs to the FAQS list in app.py. Keep questions clear and answers accurate."),
    ("What is the CodeAlpha website?", "The internship document lists the website as www.codealpha.tech."),
    ("What is the CodeAlpha contact email?", "The internship document lists services@codealpha.tech and services.codealpha@gmail.com."),
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

questions = [clean_text(q) for q, _ in FAQS]
vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
faq_matrix = vectorizer.fit_transform(questions)

def get_answer(user_question):
    cleaned = clean_text(user_question)
    if not cleaned:
        return None, 0.0
    query_vector = vectorizer.transform([cleaned])
    scores = cosine_similarity(query_vector, faq_matrix).flatten()
    best_index = scores.argmax()
    return FAQS[best_index][1], float(scores[best_index])

st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#eff6ff,#f8fafc 55%,#f0fdfa);}
.block-container {max-width:850px;padding-top:2rem;}
.hero {background:linear-gradient(120deg,#0f172a,#1d4ed8);color:white;padding:1.5rem 1.8rem;border-radius:22px;margin-bottom:1rem;}
.hero h1 {margin:0;font-size:2.1rem;} .hero p {margin:.4rem 0 0;opacity:.9;}
.user {background:#dbeafe;padding:.8rem 1rem;border-radius:15px 15px 3px 15px;margin:.5rem 0 .5rem 18%;}
.bot {background:white;border:1px solid #dbeafe;padding:.8rem 1rem;border-radius:15px 15px 15px 3px;margin:.5rem 18% .5rem 0;}
</style>
<div class="hero"><h1>🤖 AskMate FAQ Assistant</h1><p>Your quick assistant for internship and project questions.</p></div>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": "Hi! Ask me about CodeAlpha internship instructions, GitHub submission, NLP, or this chatbot project."
    }]

for msg in st.session_state.messages:
    cls = "user" if msg["role"] == "user" else "bot"
    prefix = "🧑 " if msg["role"] == "user" else "🤖 "
    safe_content = html.escape(msg["content"]).replace("\n", "<br>")
    st.markdown(f'<div class="{cls}">{prefix}{safe_content}</div>', unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    prompt = st.text_input("Ask a question", placeholder="e.g. How do I submit my project?")
    submitted = st.form_submit_button("Send ➤", type="primary", use_container_width=True)

if submitted and prompt.strip():
    answer, score = get_answer(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt.strip()})
    if score < 0.12:
        response = "I couldn't find a confident match in my FAQ knowledge base. Try rephrasing your question or add a relevant FAQ to the dataset."
    else:
        response = answer + f"\n\nMatch confidence (similarity): {score:.0%}"
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()

if st.button("🗑️ Clear conversation"):
    st.session_state.messages = []
    st.rerun()

with st.expander("Browse available FAQ topics"):
    for question, _ in FAQS:
        st.write("• " + question)

st.divider()
st.caption("Built for the CodeAlpha Artificial Intelligence Internship · TF-IDF + cosine similarity.")
