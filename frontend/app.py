import streamlit as st
st.set_page_config(page_title="AI Review Sentiment Analyzer", page_icon="??")
st.title("AI REVIEW SENTIMENT ANALYZER")
st.success("YOUR PROJECT IS WORKING!")
st.write("Welcome to your AI Sentiment Analysis Project.")
review = st.text_area("Enter Your Movie Review")
if st.button("Analyze Review"):
    if review.strip():
        st.info("Your review has been received.")
        st.write(review)
    else:
        st.warning("Please enter a review.")
st.subheader("Project Information")
st.write("Python | Streamlit | Machine Learning | NLP")
