
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI Review Sentiment Analyzer",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Review Sentiment Analyzer")
st.markdown("### Intelligent Movie & Customer Review Analysis")

st.divider()

st.subheader("📝 Single Review Analysis")

review = st.text_area(
    "Enter your review",
    placeholder="Write your movie or customer review here..."
)

if st.button("Analyze Review", type="primary"):
    if review.strip():
        st.success("Review submitted successfully!")
        st.write("Your Review:", review)
        st.info("Trained AI model integration is the next step.")
    else:
        st.warning("Please enter a review.")

st.divider()

st.subheader("📂 Bulk Review Analysis")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.write("CSV Preview")
        st.dataframe(df, use_container_width=True)
        st.success(f"Total records: {len(df)}")
    except Exception as e:
        st.error(f"Unable to read CSV: {e}")

st.divider()

st.subheader("📊 Project Information")

col1, col2, col3 = st.columns(3)

col1.metric("Model", "TF-IDF")
col2.metric("Classifier", "Logistic Regression")
col3.metric("Classes", "3")

st.caption("AI Review Sentiment Analyzer | BQ-024 Project")

import streamlit as st

st.set_page_config(
    page_title="AI Review Sentiment Analyzer",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Review Sentiment Analyzer")
st.subheader("Movie & Customer Review Analysis")

st.write("Welcome to your AI Sentiment Analyzer Project!")

st.divider()

review = st.text_area("Enter Your Review")

if st.button("Analyze Review"):
    if review.strip():
        st.success("Review submitted successfully!")
        st.write(review)
        st.info("AI model integration is coming next.")
    else:
        st.warning("Please enter a review.")

st.divider()

st.subheader("Project Technologies")

col1, col2, col3 = st.columns(3)

col1.metric("Feature Extraction", "TF-IDF")
col2.metric("ML Algorithm", "Logistic Regression")
col3.metric("Sentiment Classes", "3")

import streamlit as st

st.set_page_config(page_title="AI Sentiment Analyzer")

st.title("AI Review Sentiment Analyzer")

st.success("Your project is running successfully!")

st.write("Welcome to AI Review Sentiment Analyzer.")

review = st.text_area("Enter your review")

if st.button("Analyze"):
    if review.strip():
        st.info("Review received successfully!")
    else:
        st.warning("Please enter a review.")
