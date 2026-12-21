
import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="AI Customer Feedback Analyzer",
    page_icon="📊",
    layout="wide"
)

# Professional dashboard styling
st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #E8EEF8;
    }

    h1 {
        color: #173B67;
        font-weight: 700;
    }

    h2, h3 {
        color: #24527A;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #DCE4EF;
        padding: 18px;
        border-radius: 12px;
    }

    .stButton button {
        background-color: #2457A6;
        color: white;
        border-radius: 8px;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# Load trained model
with open("models/sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load customer feedback dataset
data = pd.read_csv("data/customer_feedback.csv")

# Initialize feedback history
if "feedback_history" not in st.session_state:
    st.session_state.feedback_history = []

# Count sentiments
sentiment_counts = data["sentiment"].value_counts().reindex(
    ["Positive", "Negative", "Neutral"],
    fill_value=0
)

# Sidebar navigation
st.sidebar.title("📊 Feedback Analyzer")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Analyze Feedback", "About Project"]
)

st.sidebar.divider()
st.sidebar.info("AI-powered customer sentiment analysis")

# Dashboard page
if page == "Dashboard":

    st.title("Customer Feedback Dashboard")
    st.write(
        "Understand customer opinions and discover sentiment patterns "
        "using Machine Learning."
    )

    st.subheader("Customer Feedback Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Reviews", len(data))
    col2.metric("Positive Reviews", sentiment_counts["Positive"])
    col3.metric("Negative Reviews", sentiment_counts["Negative"])
    col4.metric("Neutral Reviews", sentiment_counts["Neutral"])

    st.divider()

    # Charts
    st.subheader("Sentiment Analysis")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.write("Sentiment Distribution")
        st.bar_chart(sentiment_counts)

    with chart_col2:
        st.write("Sentiment Breakdown")

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.pie(
            sentiment_counts.values,
            labels=sentiment_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("Customer Feedback Summary")

    st.dataframe(
        sentiment_counts.rename("Number of Reviews"),
        use_container_width=True
    )

# Analyze Feedback page
elif page == "Analyze Feedback":

    st.title("Analyze Customer Feedback")

    st.write(
        "Enter a customer review to predict its sentiment."
    )

    review = st.text_area(
        "Customer Feedback",
        placeholder="Example: The product quality is excellent..."
    )

    if st.button("Analyze Feedback"):

        if review.strip():

            prediction = model.predict([review])[0]
            probabilities = model.predict_proba([review])[0]

            confidence = max(probabilities) * 100

            st.subheader("Analysis Result")

            if prediction == "Positive":
                st.success("Positive Feedback 😊")

            elif prediction == "Negative":
                st.error("Negative Feedback 😞")

            else:
                st.info("Neutral Feedback 😐")

            st.subheader("Prediction Confidence")

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            probability_data = pd.DataFrame({
                "Sentiment": model.classes_,
                "Probability (%)": probabilities * 100
            })

            st.write("Sentiment Probability")

            st.bar_chart(
                probability_data.set_index("Sentiment")
            )

            # Save feedback history
            st.session_state.feedback_history.append({
                "Review": review,
                "Predicted Sentiment": prediction,
                "Confidence": f"{confidence:.2f}%"
            })

        else:
            st.warning("Please enter some feedback.")

    # Recent feedback history
    st.divider()

    st.subheader("Recent Feedback History")

    if st.session_state.feedback_history:

        history_df = pd.DataFrame(
            st.session_state.feedback_history
        )

        st.dataframe(
            history_df.iloc[::-1].head(10),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No feedback has been analyzed yet.")

# About Project page
elif page == "About Project":

    st.title("About This Project")

    st.write("""
    ### AI Customer Feedback Analyzer

    This is a machine learning application designed to analyze
    customer feedback and classify reviews into three sentiment
    categories.

    ### Sentiment Categories

    - Positive
    - Negative
    - Neutral

    ### Technologies Used

    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorization
    - Logistic Regression
    - Streamlit
    - Matplotlib

    ### Project Information

    - Dataset: 300 customer reviews
    - Model Test Accuracy: 83.33%
    - Machine Learning Type: Supervised Learning
    - Application: Customer Feedback Analysis
    """)
