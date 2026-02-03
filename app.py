import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(page_title="Customer Support Chatbot", page_icon="🤖")

st.title("🤖 Customer Support Chatbot")
st.write("Ask your questions related to services, support, or pricing.")

# Sample FAQ data (Training data)
questions = [
    "What services do you offer?",
    "How can I contact customer support?",
    "What is your refund policy?",
    "Do you provide 24/7 support?",
    "How can I reset my password?",
    "Where is your company located?"
]

answers = [
    "We offer data analytics, AI solutions, and web development services.",
    "You can contact customer support via email or phone.",
    "Refunds are processed within 7 business days.",
    "Yes, we provide 24/7 customer support.",
    "You can reset your password using the 'Forgot Password' option.",
    "Our company is located in India."
]

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

# User input
user_query = st.text_input("💬 Enter your question:")

if user_query:
    user_vec = vectorizer.transform([user_query])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()
    confidence = similarity[0][index]

    if confidence > 0.3:
        st.success(f"🤖 Bot: {answers[index]}")
    else:
        st.warning("🤖 Bot: Sorry, I couldn't understand your question.")
