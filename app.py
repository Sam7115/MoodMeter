import streamlit as st
from pathlib import Path

from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.text import text_to_word_sequence
from tensorflow.keras.preprocessing.sequence import pad_sequences


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MoodMeter | Every Review Tells a Story",
    page_icon="🎞️",
    layout="centered"
)

MAX_FEATURES = 10_000
MAX_LEN = 500
MODEL_PATH = Path(__file__).parent / "rnn_imdb.h5"


# --------------------------------------------------
# 2. CUSTOM CSS - VINTAGE CINEMA THEME
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700&family=Cormorant+Garamond:wght@400;500;600&display=swap');

.stApp {
    background: linear-gradient(135deg, #160C0E 0%, #291116 55%, #160C0E 100%);
    color: #F2E5CE;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #E7C58A !important;
}

p, label, span {
    font-family: 'Cormorant Garamond', serif;
}

.hero {
    text-align: center;
    padding: 35px 15px 25px;
    border-top: 1px solid #A77A43;
    border-bottom: 1px solid #A77A43;
    margin-bottom: 30px;
}

.hero-small {
    color: #C49A62;
    letter-spacing: 5px;
    font-size: 13px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(44px, 9vw, 72px);
    font-weight: 700;
    color: #E8C88F;
    letter-spacing: 5px;
    margin: 12px 0 0;
}

.hero-subtitle {
    font-family: 'Cormorant Garamond', serif;
    font-size: 23px;
    font-style: italic;
    color: #E8D8BF;
    margin-top: 5px;
}

.section-heading {
    color: #D5AE76;
    font-family: 'Playfair Display', serif;
    font-size: 24px;
    margin-bottom: 8px;
}

.stTextArea textarea {
    background-color: #F1E5D1 !important;
    color: #291116 !important;
    border: 2px solid #A77A43 !important;
    border-radius: 4px !important;
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 19px !important;
}

.stTextArea textarea::placeholder {
    color: #806B59 !important;
}

.stTextArea label {
    color: #E7C58A !important;
    font-size: 19px !important;
}

.stButton button,
.stFormSubmitButton button {
    background: #A77A43 !important;
    color: #1C1010 !important;
    border: 1px solid #E7C58A !important;
    border-radius: 3px !important;
    font-family: 'Playfair Display', serif !important;
    font-weight: 600 !important;
    letter-spacing: 1px;
    padding: 12px 25px !important;
    transition: 0.3s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #E7C58A !important;
    color: #291116 !important;
}

.ticket {
    background: #F0E3CD;
    color: #30151B;
    padding: 28px 20px;
    text-align: center;
    border: 2px dashed #A77A43;
    outline: 1px solid #A77A43;
    outline-offset: 5px;
    margin: 20px 5px;
}

.ticket-title {
    font-family: 'Playfair Display', serif;
    font-size: 32px;
    font-weight: 700;
    letter-spacing: 2px;
}

.ticket-subtitle {
    font-family: 'Cormorant Garamond', serif;
    font-size: 18px;
}

.ticket-score {
    font-family: 'Playfair Display', serif;
    font-size: 48px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #B99B78;
    font-family: 'Cormorant Garamond', serif;
    font-size: 16px;
    margin-top: 55px;
    border-top: 1px solid #704A3D;
    padding-top: 20px;
}

.stProgress > div > div > div > div {
    background-color: #A77A43 !important;
}

.stProgress > div > div {
    background-color: #4A3030 !important;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_sentiment_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Place rnn_imdb.h5 in the same folder as app.py."
        )
    return load_model(MODEL_PATH)


# --------------------------------------------------
# 4. LOAD IMDB WORD INDEX
# --------------------------------------------------

@st.cache_data
def load_word_index():
    return imdb.get_word_index()


# --------------------------------------------------
# 5. PREPROCESS USER REVIEW
# --------------------------------------------------

def preprocess_text(text, word_idx):
    words = text_to_word_sequence(text)

    # IMDB reserves 1 for start and 2 for unknown words.
    encoded_review = [1]

    for word in words:
        word_id = word_idx.get(word)

        # Keep the encoding within the 10,000-word training vocabulary.
        if word_id is None or word_id + 3 >= MAX_FEATURES:
            encoded_review.append(2)
        else:
            encoded_review.append(word_id + 3)

    return pad_sequences(
        [encoded_review],
        maxlen=MAX_LEN
    )


# --------------------------------------------------
# 6. PREDICT SENTIMENT
# --------------------------------------------------

def predict_sentiment(review, model, word_idx):
    processed_review = preprocess_text(review, word_idx)

    prediction = model.predict(
        processed_review,
        verbose=0
    )

    score = float(prediction[0][0])
    sentiment = "Positive" if score > 0.5 else "Negative"

    return sentiment, score


# --------------------------------------------------
# 7. HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
<div class="hero-small">THE CINEMA OF EMOTIONS</div>
<div class="hero-title">MOODMETER</div>
<div class="hero-subtitle">Every review tells a story.</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 8. INTRODUCTION
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">The Review Room</div>',
    unsafe_allow_html=True
)

st.markdown("""
<p style="color:#D7C2A5; font-size:20px;">
Every movie leaves behind an impression. Some make us laugh, some make us cry,
and some leave us wondering why we watched them.
</p>
<p style="color:#D7C2A5; font-size:20px;">
Write your movie review below and let MoodMeter discover whether it deserves
a standing ovation or a disappointing exit.
</p>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 9. USER INPUT
# --------------------------------------------------

with st.form("review_form"):
    review = st.text_area(
        "WRITE YOUR MOVIE REVIEW",
        height=190,
        placeholder="The movie was absolutely brilliant..."
    )

    submitted = st.form_submit_button(
        "🎬  REVEAL THE VERDICT",
        use_container_width=True
    )


# --------------------------------------------------
# 10. PREDICTION AND RESULT
# --------------------------------------------------

if submitted:
    if not review.strip():
        st.warning("Please write a review before proceeding.")
    else:
        try:
            with st.spinner("The projector is rolling..."):
                model = load_sentiment_model()
                word_idx = load_word_index()

                sentiment, score = predict_sentiment(
                    review,
                    model,
                    word_idx
                )

            st.markdown("---")
            st.markdown(
                '<div class="section-heading">The Final Verdict</div>',
                unsafe_allow_html=True
            )

            if sentiment == "Positive":
                title = "A BLOCKBUSTER!"
                subtitle = "This movie deserves a standing ovation."
                color = "#285C3B"
            else:
                title = "A FLOP SHOW!"
                subtitle = "Looks like this one missed the mark."
                color = "#812E32"

            # Keep HTML tags flush-left so Streamlit renders HTML,
            # rather than treating indented lines as a Markdown code block.
            st.markdown(f"""
<div class="ticket">
<div style="letter-spacing:4px; font-size:12px;">
MOODMETER PRESENTS
</div>
<div class="ticket-title" style="color:{color};">
{title}
</div>
<div class="ticket-subtitle">
{subtitle}
</div>
<hr style="border:1px dashed #A77A43;">
<div style="font-size:14px; letter-spacing:3px;">
SENTIMENT SCORE
</div>
<div class="ticket-score" style="color:{color};">
{score:.2%}
</div>
<div class="ticket-subtitle">
Predicted sentiment: {sentiment}
</div>
</div>
""", unsafe_allow_html=True)

            with st.expander("View your submitted review"):
                st.write(review)

        except Exception as e:
            st.error(
                f"Something went wrong while processing the review: {e}"
            )


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
<div style="letter-spacing:4px; font-family:'Playfair Display',serif;">
MOODMETER
</div>
<div style="font-style:italic; margin-top:10px; font-size:20px;">
Some stories stay with us forever.
</div>
<div style="font-size:13px; margin-top:15px; letter-spacing:2px;">
A LITTLE CINEMA. A LOT OF EMOTIONS.
</div>
<div style="margin-top:20px; color:#A77A43;">
✦ &nbsp; EST. 2026 &nbsp; ✦
</div>
</div>
""", unsafe_allow_html=True)
