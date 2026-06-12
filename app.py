import streamlit as st
import nltk
import re

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from faq_data import faq_data

# ---------------------------------
# Download NLTK Resources
# ---------------------------------

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# ---------------------------------
# Text Preprocessing
# ---------------------------------

def preprocess_text(text):
    """
    NLP Workflow:
    1. Lowercase conversion
    2. Remove punctuation
    3. Tokenization
    4. Stopword removal
    """

    text = text.lower()

    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    stop_words = set(stopwords.words("english"))

    tokens = text.split()

    filtered_tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(filtered_tokens)

# ---------------------------------
# Prepare FAQ Dataset
# ---------------------------------

questions = [item["question"] for item in faq_data]

processed_questions = [
    preprocess_text(question)
    for question in questions
]

vectorizer = TfidfVectorizer()

question_vectors = vectorizer.fit_transform(
    processed_questions
)

# ---------------------------------
# Recommendation Function
# ---------------------------------

def get_recommendations(current_index):

    recommendations = []

    for i, item in enumerate(faq_data):

        if i != current_index:
            recommendations.append(
                item["question"]
            )

    return recommendations[:3]

# ---------------------------------
# Find Best Matching Answer
# ---------------------------------

def get_answer(user_query):

    processed_query = preprocess_text(user_query)

    query_vector = vectorizer.transform(
        [processed_query]
    )

    similarities = cosine_similarity(
        query_vector,
        question_vectors
    )

    best_match_index = similarities.argmax()

    confidence = similarities[0][best_match_index]

    if confidence < 0.15:
        return (
            "Sorry, I could not find a relevant answer.",
            confidence,
            None
        )

    return (
        faq_data[best_match_index]["answer"],
        confidence,
        best_match_index
    )

# ---------------------------------
# Streamlit Configuration
# ---------------------------------

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 FAQ Chatbot")
st.write(
    "Ask technology and programming related questions."
)

# ---------------------------------
# Sidebar
# ---------------------------------

st.sidebar.header("💡 Sample Questions")

sample_questions = [
    "What is Python?",
    "What is Machine Learning?",
    "What is Git?",
    "What is SQL?",
    "What is Cloud Computing?"
]

for question in sample_questions:
    st.sidebar.write(f"• {question}")

with st.sidebar.expander("📚 View FAQ Dataset"):
    for item in faq_data:
        st.write(item["question"])

# ---------------------------------
# Session State
# ---------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------
# Clear Chat
# ---------------------------------

if st.sidebar.button("🗑 Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()

# ---------------------------------
# Chat Input
# ---------------------------------

user_input = st.chat_input(
    "Ask a technology question..."
)

# ---------------------------------
# Process Query
# ---------------------------------

if user_input:

    answer, confidence, match_index = get_answer(
        user_input
    )

    recommendations = []

    if match_index is not None:
        recommendations = get_recommendations(
            match_index
        )

    st.session_state.chat_history.append(
        {
            "user": user_input,
            "answer": answer,
            "confidence": confidence,
            "recommendations": recommendations
        }
    )

# ---------------------------------
# Display Chat History
# ---------------------------------

for chat in st.session_state.chat_history:

    with st.chat_message("user"):
        st.write(chat["user"])

    with st.chat_message("assistant"):

        st.write(chat["answer"])

        st.caption(
            f"Confidence Score: {chat['confidence']:.2f}"
        )

        if chat["confidence"] >= 0.70:
            st.success("High Confidence Match")

        elif chat["confidence"] >= 0.40:
            st.warning("Medium Confidence Match")

        elif chat["confidence"] > 0.15:
            st.error("Low Confidence Match")

        if chat["recommendations"]:

            st.markdown("### 💡 You may also ask:")

            for question in chat["recommendations"]:
                st.write(f"• {question}")

# ---------------------------------
# Footer
# ---------------------------------

st.markdown("---")
st.caption(
    "Built using Python, NLTK, TF-IDF and Cosine Similarity"
)