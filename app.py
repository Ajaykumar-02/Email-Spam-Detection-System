import streamlit as st
import pickle
import nltk
import string
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')


from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ----------------------------
# NLTK Downloads
# ----------------------------

nltk.download('punkt')
nltk.download('stopwords')

# ----------------------------
# Load Model & Vectorizer
# ----------------------------

model = pickle.load(
    open("model.pkl", "rb")
)

vectorizer = pickle.load(
    open("vectorizer.pkl", "rb")
)

# ----------------------------
# Text Preprocessing
# ----------------------------

ps = PorterStemmer()


def transform_text(text):

    text = text.lower()

    text = nltk.word_tokenize(text)

    y = []

    for i in text:

        if i.isalnum():

            y.append(i)

    text = y[:]

    y.clear()

    for i in text:

        if i not in stopwords.words('english') and i not in string.punctuation:

            y.append(i)

    text = y[:]

    y.clear()

    for i in text:

        y.append(
            ps.stem(i)
        )

    return " ".join(y)


# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam Detection System")

st.write(
    "Detect whether an email is Spam or Not Spam using Machine Learning."
)

st.divider()

input_sms = st.text_area(
    "Enter Email Message",
    height=250,
    placeholder="Paste email content here..."
)

if st.button("🚀 Predict"):

    if input_sms.strip() == "":

        st.warning(
            "Please enter an email."
        )

    else:

        # Preprocess

        transformed_sms = transform_text(
            input_sms
        )

        # Vectorize

        vector_input = vectorizer.transform(
            [transformed_sms]
        )

        # IMPORTANT
        # VotingClassifier trained on dense data

        prediction = model.predict(
            vector_input.toarray()
        )[0]

        try:

            confidence = model.predict_proba(
                vector_input.toarray()
            ).max() * 100

        except:

            confidence = None

        st.divider()

        if prediction == 1:

            st.error(
                "🚨 Spam Email Detected"
            )

        else:

            st.success(
                "✅ Legitimate Email (Not Spam)"
            )

        if confidence:

            st.info(
                f"Confidence Score: {confidence:.2f}%"
            )

st.divider()

st.subheader("📌 Project Details")

st.markdown("""
- Machine Learning Based Email Spam Detection
- TF-IDF Vectorization
- Voting Classifier
- Real-Time Prediction
- Built with Streamlit
""")