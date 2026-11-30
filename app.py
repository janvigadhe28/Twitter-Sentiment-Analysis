
import streamlit as st
import pandas as pd
import joblib
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d20, #15132e);
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #10172d;
}

h1, h2, h3 {
    color: #a78bfa !important;
}

p, label {
    color: #e2e8f0;
}

.stButton > button {
    background: linear-gradient(90deg, #6d28d9, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #7c3aed, #3b82f6);
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}

textarea {
    background-color: #1e293b !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- PATH CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "sentiment_model.pkl")

TFIDF_PATH = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")

DATA_PATH = os.path.join(BASE_DIR, "sentiment_counts.csv")

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "processed_data.csv")

@st.cache_data
def load_full_dataset():
    return pd.read_csv(DATASET_PATH)
# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(TFIDF_PATH)
    return model, vectorizer

try:
    model, tfidf = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error("Model loading error: " + str(e))

# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

try:
    df = load_dataset()
except Exception:
    df = None

# ---------------- TEXT PREPROCESSING ----------------

def clean_tweet(text):
    text = str(text).lower().strip()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

# ---------------- SIDEBAR ----------------

st.sidebar.title("🐦 Sentiment AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Sentiment Analyzer",
        "Dataset Dashboard",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("BCS Third Year Field Project")
st.sidebar.caption("Python | Machine Learning | NLP")

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.title("🐦 Twitter/X Sentiment Analysis")

    st.markdown(
        "### Understand Opinions Through Machine Learning"
    )

    st.write(
        "Analyze tweet text and identify whether the "
        "opinion is Positive, Negative or Neutral."
    )

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset Records", "162,896")
    c2.metric("Model Accuracy", "87.59%")
    c3.metric("Sentiment Classes", "3")

    st.markdown("---")

    st.subheader("Project Overview")

    st.write("""
    This project uses Natural Language Processing and
    Machine Learning to classify Twitter/X text.

    The system uses TF-IDF for feature extraction and
    Logistic Regression for sentiment classification.
    """)

    st.info(
        "Select Sentiment Analyzer from the sidebar "
        "to test your own tweet."
    )

# ---------------- SENTIMENT ANALYZER ----------------

elif page == "Sentiment Analyzer":

    st.title("🔍 Tweet Sentiment Analyzer")

    st.write(
        "Enter your tweet below and analyze its sentiment."
    )

    tweet = st.text_area(
        "Enter Tweet",
        placeholder="Write your tweet here...",
        height=150
    )

    if st.button("Analyze Sentiment"):

        if not tweet.strip():
            st.warning("Please enter a tweet.")

        elif not model_loaded:
            st.error("Model is not loaded.")

        else:
            cleaned = clean_tweet(tweet)

            tweet_vector = tfidf.transform([cleaned])

            prediction = model.predict(tweet_vector)[0]

            st.markdown("---")
            st.subheader("Prediction Result")

            if prediction == "Positive":
                st.success("😊 Positive Sentiment")

            elif prediction == "Negative":
                st.error("Negative Sentiment")

            else:
                st.info("😐 Neutral Sentiment")

# ---------------- DATASET DASHBOARD ----------------

elif page == "Dataset Dashboard":

    st.title("📊 Dataset Dashboard")
    st.write("Twitter Sentiment Analysis Dataset Summary")

    counts_df = pd.read_csv(DATA_PATH)

    total_records = int(counts_df["count"].sum())

    st.metric("Total Records", f"{total_records:,}")

    st.subheader("Sentiment Distribution")

    st.bar_chart(
        counts_df.set_index("sentiment_label")["count"]
    )

    st.subheader("Sentiment Summary")
    st.dataframe(counts_df, use_container_width=True)
        # Complete Dataset Display

    st.divider()

    st.header("📁 Complete Dataset")
    st.write("All records from the original dataset")

    full_df = load_full_dataset()

    st.metric("Total Dataset Records", f"{len(full_df):,}")
    st.metric("Total Columns", len(full_df.columns))

    st.subheader("Dataset Columns")
    st.write(list(full_df.columns))

    search_text = st.text_input(
        "🔍 Search Dataset",
        placeholder="Enter text to search..."
    )

    if search_text:
        filtered_df = full_df[
            full_df.astype(str).apply(
                lambda col: col.str.contains(
                    search_text, case=False, na=False
                )
            ).any(axis=1)
        ]
    else:
        filtered_df = full_df

    st.write(f"Showing {len(filtered_df):,} records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=500
    )

    fig, ax = plt.subplots()
    counts_df.set_index("sentiment_label")["count"].plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )
    ax.set_ylabel("")
    st.pyplot(fig)
    plt.close(fig)

# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.metric("Model Accuracy", "87.59%")

    st.write("Algorithm: Logistic Regression")
    st.write("Feature Extraction: TF-IDF")
    st.write("Training Data: 80%")
    st.write("Testing Data: 20%")

    if df is not None:
        st.subheader("Model Information")
        st.write("Sentiment Classes:")
        st.write("Positive, Negative and Neutral")

    st.info(
        "The displayed accuracy is the result obtained "
        "during the project's test evaluation."
    )

# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.title("📌 About Our Project")

    st.subheader("Twitter/X Sentiment Analysis")

    st.write("""
    The main purpose of this project is to analyze
    opinions expressed in Twitter/X text data.

    Objectives:
    - Identify public opinions.
    - Classify tweets into three sentiments.
    - Apply Natural Language Processing.
    - Use Machine Learning for prediction.
    - Visualize sentiment distribution.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - TF-IDF
    - Logistic Regression
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

    st.subheader("Conclusion")

    st.write("""
    This project successfully demonstrates sentiment
    classification using Machine Learning.

    The Logistic Regression model achieved 87.59%
    accuracy on the test dataset.
    """)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center>Twitter/X Sentiment Analysis | BCS Third Year Project</center>",
    unsafe_allow_html=True
)
