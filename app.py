import streamlit as st
import tensorflow as tf
import joblib
import numpy as np

from tensorflow.keras.preprocessing.sequence import (
    pad_sequences
)

import plotly.graph_objects as go
import plotly.express as px

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="wide"
)

# =====================================================
# LOAD FILES
# =====================================================

model = tf.keras.models.load_model(
    "models/lstm_model.keras"
)

tokenizer = joblib.load(
    "models/tokenizer.pkl"
)

encoder = joblib.load(
    "models/label_encoder.pkl"
)

max_length = joblib.load(
    "models/max_length.pkl"
)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🛍️ Review Insights")

    example = st.selectbox(
        "Try Example Reviews",
        [
            "Select Example",
            "Happy Customer",
            "Disappointed Buyer",
            "Average Experience",
            "Great Quality",
            "Poor Material"
        ]
    )

    examples = {

        "Happy Customer":
        "Absolutely amazing quality and perfect fit. I love it!",

        "Disappointed Buyer":
        "Worst purchase ever. Completely disappointed.",

        "Average Experience":
        "The product is okay. Nothing special but acceptable.",

        "Great Quality":
        "Excellent material and very comfortable to wear.",

        "Poor Material":
        "The fabric feels cheap and poorly stitched."
    }

    st.markdown("---")

    st.subheader("Sentiment Scale")

    st.markdown("""
    😊 Positive

    😐 Neutral

    😞 Negative
    """)

# =====================================================
# TITLE
# =====================================================

st.title("🛍️ E-Commerce Review Sentiment Analyzer")

st.write(
    "Analyze customer reviews using an LSTM-based Sentiment Analysis model."
)

st.markdown("---")

# =====================================================
# INPUT
# =====================================================

default_text = ""

if example != "Select Example":
    default_text = examples[example]

review = st.text_area(
    "Enter Customer Review",
    value=default_text,
    height=180
)

# =====================================================
# REVIEW STATS
# =====================================================

if review:

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Words",
            len(review.split())
        )

    with col2:
        st.metric(
            "Characters",
            len(review)
        )

# =====================================================
# ANALYZE
# =====================================================

if st.button("🔍 Analyze Review"):

    if len(review.strip()) == 0:

        st.warning(
            "Please enter a review."
        )

    else:

        seq = tokenizer.texts_to_sequences(
            [review]
        )

        padded = pad_sequences(
            seq,
            maxlen=max_length,
            padding="post",
            truncating="post"
        )

        prediction = model.predict(
            padded,
            verbose=0
        )

        sentiment_id = np.argmax(
            prediction
        )

        confidence = np.max(
            prediction
        )

        sentiment = encoder.inverse_transform(
            [sentiment_id]
        )[0]

        # =====================================
        # RESULT
        # =====================================

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:

            if sentiment == "positive":

                st.success(
                    "😊 Positive"
                )

            elif sentiment == "neutral":

                st.info(
                    "😐 Neutral"
                )

            else:

                st.error(
                    "😞 Negative"
                )

        with col2:

            st.metric(
                "Confidence",
                f"{confidence*100:.2f}%"
            )

        # =====================================
        # GAUGE
        # =====================================

        st.subheader(
            "Confidence Gauge"
        )

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=confidence*100,
                title={
                    "text":
                    "Confidence (%)"
                },
                gauge={
                    "axis": {
                        "range": [0,100]
                    }
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # =====================================
        # PROBABILITIES
        # =====================================

        st.subheader(
            "Sentiment Distribution"
        )

        sentiments = encoder.classes_

        probs = prediction[0]

        chart_df = {
            "Sentiment": sentiments,
            "Probability": probs
        }

        fig = px.bar(
            chart_df,
            x="Sentiment",
            y="Probability"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # =====================================
        # INSIGHT
        # =====================================

        st.subheader(
            "Customer Insight"
        )

        if sentiment == "positive":

            st.success(
                "The review reflects customer satisfaction and a positive shopping experience."
            )

        elif sentiment == "neutral":

            st.info(
                "The review expresses a balanced or mixed opinion."
            )

        else:

            st.error(
                "The review indicates dissatisfaction or a poor customer experience."
            )