import json
import base64
from pathlib import Path

# pyrefly: ignore [missing-import]
import joblib
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
import streamlit as st

from text_clean import clean_text

# ----------------------------------------------------------------------------
# PATH CONFIGURATION
# ----------------------------------------------------------------------------
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model" / "sentiment_model.pkl"
VEC_PATH = ROOT / "model" / "tfidf_vectorizer.pkl"
INFO_PATH = ROOT / "model" / "model_info.json"
DATA_PATH = ROOT / "data" / "amazon_alexa_reviews.csv"
ASSETS = ROOT / "assets"

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Amazon Review Sentiment AI | Production Suite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# GLOBAL CSS OVERRIDES (STRICT & UN-OVERRIDABLE)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    /* Dark App Canvas */
    .stApp {
        background-color: #06080e !important;
        background-image: 
            radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.15) 0px, transparent 50%),
            radial-gradient(at 100% 0%, rgba(6, 182, 212, 0.15) 0px, transparent 50%),
            radial-gradient(at 50% 100%, rgba(15, 23, 42, 0.8) 0px, transparent 50%) !important;
    }

    /* Hide Default Header */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Custom Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #090c14 !important;
        border-right: 1px solid #1e293b !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px !important;
        background: #0d121f !important;
        padding: 8px 12px !important;
        border-radius: 16px !important;
        border: 1px solid #1e293b !important;
    }

    .stTabs [data-baseweb="tab"] {
        height: 48px !important;
        background: transparent !important;
        border-radius: 12px !important;
        color: #94a3b8 !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        border: none !important;
        padding: 0 24px !important;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 15px rgba(6, 182, 212, 0.3) !important;
    }

    /* Button Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%) !important;
        color: #030712 !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2.2rem !important;
        box-shadow: 0 4px 20px rgba(0, 242, 254, 0.35) !important;
        transition: all 0.2s ease !important;
        width: 100% !important;
    }

    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(0, 242, 254, 0.6) !important;
    }

    /* Text Area Styling */
    .stTextArea textarea {
        background: #090d16 !important;
        color: #f8fafc !important;
        border: 1px solid #1e293b !important;
        border-radius: 16px !important;
        padding: 16px !important;
        font-size: 1rem !important;
    }

    .stTextArea textarea:focus {
        border-color: #00f2fe !important;
        box-shadow: 0 0 0 3px rgba(0, 242, 254, 0.2) !important;
    }

    /* Expander Styling */
    .streamlit-expanderHeader {
        background: #0d121f !important;
        border-radius: 12px !important;
        border: 1px solid #1e293b !important;
        color: #cbd5e1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# CACHED DATA & MODEL LOADERS
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model_bundle():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
    return model, vectorizer, info


@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    if "sentiment" not in df.columns and "feedback" in df.columns:
        df["sentiment"] = df["feedback"].map({1: "positive", 0: "negative"})
    return df.dropna(subset=["verified_reviews"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# SIDEBAR CONTROLS & INFO
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%); border: 1px solid #334155; border-radius: 16px; padding: 20px; text-align: center; margin-bottom: 20px;">
          <div style="font-family: 'Outfit', sans-serif; font-size: 1.6rem; font-weight: 800; color: #ffffff;">
            🧠 SentimentLab
          </div>
          <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: #38bdf8; margin-top: 4px; letter-spacing: 0.1em; text-transform: uppercase;">
            NLP Production Engine
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        _, _, info = load_model_bundle()
        st.markdown(
            f"""
            <div style="background: #0f172a; border: 1px solid #1e293b; border-radius: 14px; padding: 16px; margin-bottom: 20px;">
              <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #94a3b8; letter-spacing: 0.15em; text-transform: uppercase;">Production Classifier</div>
              <div style="font-family: 'Outfit', sans-serif; font-size: 1.15rem; font-weight: 700; color: #f8fafc; margin-top: 4px;">
                {info.get('best_model', 'N/A')}
              </div>
              <div style="display: flex; justify-content: space-between; margin-top: 12px; font-size: 0.85rem; color: #cbd5e1;">
                <span>Trained F1 Score:</span>
                <span style="font-weight: 700; color: #38bdf8;">{info.get('metrics', {}).get('f1', 0):.3f}</span>
              </div>
              <div style="display: flex; justify-content: space-between; margin-top: 4px; font-size: 0.85rem; color: #cbd5e1;">
                <span>Accuracy:</span>
                <span style="font-weight: 700; color: #34d399;">{info.get('metrics', {}).get('accuracy', 0)*100:.1f}%</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        st.warning("Run training notebook to generate models.")

    st.markdown(
        """
        <div style="background: #0f172a; border: 1px solid #1e293b; border-radius: 14px; padding: 16px;">
          <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #94a3b8; letter-spacing: 0.15em; text-transform: uppercase;">Feature Pipeline</div>
          <div style="font-size: 0.88rem; color: #cbd5e1; margin-top: 8px; line-height: 1.6;">
            • TF-IDF Unigrams & Bigrams<br>
            • 5,000 Vocabulary Max Features<br>
            • Zero-Drift Shared Tokenization
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# TOP HERO BANNER
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div style="background: linear-gradient(135deg, rgba(30, 27, 75, 0.7) 0%, rgba(15, 23, 42, 0.9) 100%); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 20px; padding: 32px 40px; margin-bottom: 28px; box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5); backdrop-filter: blur(12px);">
      <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 12px;">
        <span style="background: rgba(56, 189, 248, 0.15); border: 1px solid rgba(56, 189, 248, 0.4); color: #38bdf8; font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; font-weight: 700; padding: 4px 14px; border-radius: 20px; text-transform: uppercase; letter-spacing: 0.12em;">
          Natural Language Processing • Sentiment AI
        </span>
      </div>
      <h1 style="font-family: 'Outfit', sans-serif; font-size: 2.6rem; font-weight: 800; color: #ffffff; margin: 0 0 10px 0; background: linear-gradient(135deg, #ffffff 0%, #94a3b8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
        Amazon Review Sentiment Intelligence Dashboard
      </h1>
      <p style="color: #94a3b8; font-size: 1.1rem; margin: 0; max-width: 860px; line-height: 1.6;">
        Real-time customer feedback classification system powered by TF-IDF text vectorization and supervised machine learning algorithms.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# MAIN TABS NAVIGATION
# ----------------------------------------------------------------------------
tab_overview, tab_analytics, tab_predictor = st.tabs([
    "📊 Overview & Key Metrics",
    "📈 Dataset Analytics & Word Clouds",
    "🔮 Live Sentiment Predictor"
])

# ============================================================================
# TAB 1: OVERVIEW & KEY METRICS
# ============================================================================
with tab_overview:
    try:
        df = load_dataset()
        pos = int((df["sentiment"] == "positive").sum())
        neg = int((df["sentiment"] == "negative").sum())

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); border: 1px solid #334155; border-radius: 18px; padding: 24px; box-shadow: 0 10px 25px rgba(0,0,0,0.4);">
                  <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.1em;">Total Alexa Reviews</div>
                  <div style="font-family: 'Outfit', sans-serif; font-size: 2.5rem; font-weight: 800; color: #ffffff; margin: 8px 0 2px 0;">{len(df):,}</div>
                  <div style="font-size: 0.85rem; color: #38bdf8; font-weight: 600;">Verified Customer Feedback</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #064e3b 0%, #022c22 100%); border: 1px solid #059669; border-radius: 18px; padding: 24px; box-shadow: 0 10px 25px rgba(16, 185, 129, 0.15);">
                  <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #a7f3d0; text-transform: uppercase; letter-spacing: 0.1em;">Positive Sentiment</div>
                  <div style="font-family: 'Outfit', sans-serif; font-size: 2.5rem; font-weight: 800; color: #34d399; margin: 8px 0 2px 0;">{pos:,}</div>
                  <div style="font-size: 0.85rem; color: #6ee7b7; font-weight: 600;">{(pos/len(df)*100):.1f}% Overall Ratio</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #4c0519 0%, #1f0409 100%); border: 1px solid #e11d48; border-radius: 18px; padding: 24px; box-shadow: 0 10px 25px rgba(244, 63, 94, 0.15);">
                  <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #fecdd3; text-transform: uppercase; letter-spacing: 0.1em;">Negative Sentiment</div>
                  <div style="font-family: 'Outfit', sans-serif; font-size: 2.5rem; font-weight: 800; color: #fb7185; margin: 8px 0 2px 0;">{neg:,}</div>
                  <div style="font-size: 0.85rem; color: #fda4af; font-weight: 600;">{(neg/len(df)*100):.1f}% Overall Ratio</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    except Exception:
        st.error("Dataset not found.")

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown(
            """
            <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 28px;">
              <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.3rem; margin-top: 0; color: #ffffff;">Dataset Schema Specification</h3>
              <p style="color: #94a3b8; font-size: 0.98rem; line-height: 1.65;">
                The underlying dataset consists of real Amazon Alexa customer purchases, ratings, and written reviews. 
                Target labels are mapped from binary feedback indicators (1 = Positive, 0 = Negative).
              </p>
              <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-top: 18px;">
                <span style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); color: #38bdf8; padding: 6px 14px; border-radius: 8px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">verified_reviews</span>
                <span style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); color: #38bdf8; padding: 6px 14px; border-radius: 8px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">feedback</span>
                <span style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); color: #38bdf8; padding: 6px 14px; border-radius: 8px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">rating</span>
                <span style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); color: #38bdf8; padding: 6px 14px; border-radius: 8px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">variation</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 28px;">
              <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.3rem; margin-top: 0; color: #ffffff;">Machine Learning Pipeline Architecture</h3>
              <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: #cbd5e1; line-height: 2.1;">
                <span style="color: #38bdf8;">01.</span> Data Extraction & Label Normalization<br>
                <span style="color: #38bdf8;">02.</span> Noise & Stop-Word Cleaning (`clean_text`) <br>
                <span style="color: #38bdf8;">03.</span> TF-IDF Feature Vector Matrix Creation<br>
                <span style="color: #38bdf8;">04.</span> Model Training (Multinomial NB vs Logistic Reg)<br>
                <span style="color: #38bdf8;">05.</span> Model Persistence & Real-Time API Serving
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================================
# TAB 2: DATA ANALYTICS & WORD CLOUDS
# ============================================================================
with tab_analytics:
    try:
        df = load_dataset()
        counts = df["sentiment"].value_counts()

        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown(
                """
                <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 24px;">
                  <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; margin-top: 0; color: #ffffff;">Class Distribution</h3>
                """,
                unsafe_allow_html=True,
            )
            dist_img = ASSETS / "class_distribution.png"
            if dist_img.exists():
                st.image(str(dist_img))
            else:
                st.bar_chart(counts)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown(
                """
                <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 24px;">
                  <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; margin-top: 0; color: #ffffff;">Random Customer Review Samples</h3>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(
                df[["verified_reviews", "rating", "sentiment"]].sample(6, random_state=42),
                height=260
            )
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 24px;">
              <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; margin-top: 0; color: #ffffff;">Positive vs. Negative Vocabulary Word Clouds</h3>
            """,
            unsafe_allow_html=True,
        )
        wc_img = ASSETS / "wordclouds.png"
        if wc_img.exists():
            st.image(str(wc_img))
        else:
            st.info("Run notebook to build word clouds.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        cm_img = ASSETS / "confusion_matrices.png"
        cmp_img = ASSETS / "model_comparison.png"
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                """
                <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 24px;">
                  <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; margin-top: 0; color: #ffffff;">Confusion Matrices</h3>
                """,
                unsafe_allow_html=True,
            )
            if cm_img.exists():
                st.image(str(cm_img))
            st.markdown("</div>", unsafe_allow_html=True)
        with g2:
            st.markdown(
                """
                <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 24px;">
                  <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.2rem; margin-top: 0; color: #ffffff;">Model Benchmark Comparison</h3>
                """,
                unsafe_allow_html=True,
            )
            if cmp_img.exists():
                st.image(str(cmp_img))
            st.markdown("</div>", unsafe_allow_html=True)

    except FileNotFoundError:
        st.error("Dataset not found.")


# ============================================================================
# TAB 3: LIVE SENTIMENT PREDICTOR
# ============================================================================
with tab_predictor:
    try:
        model, vectorizer, info = load_model_bundle()
    except Exception:
        st.error("Model artifacts not found. Please run the notebook first.")
        st.stop()

    st.markdown(
        """
        <div style="background: #0d121f; border: 1px solid #1e293b; border-radius: 18px; padding: 28px; margin-bottom: 24px;">
          <h3 style="font-family: 'Outfit', sans-serif; font-size: 1.4rem; margin-top: 0; color: #ffffff;">Real-Time Sentiment Classifier</h3>
          <p style="color: #94a3b8; font-size: 0.98rem; margin-bottom: 0;">
            Type custom customer review text below or click any of the preset sample buttons to evaluate sentiment classification live.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Positive samples ---
    st.markdown(
        "<div style='font-family:JetBrains Mono; font-size:0.78rem; font-weight:700; color:#34d399; "
        "background:rgba(16,185,129,0.08); border:1px solid rgba(16,185,129,0.3); border-radius:8px; "
        "padding:6px 14px; margin-bottom:8px; display:inline-block;'>POSITIVE REVIEWS</div>",
        unsafe_allow_html=True,
    )
    pos_samples = [
        "Absolutely love this Echo, the sound quality is amazing and setup was a breeze!",
        "Exceeded all my expectations — battery lasts forever and Bluetooth connects instantly every time.",
        "Super fast delivery, fantastic value for money. Highly recommend to everyone!",
    ]
    pc1, pc2, pc3 = st.columns(3)
    if pc1.button("Positive Sample 1", key="ps1"):
        st.session_state["review_input"] = pos_samples[0]
    if pc2.button("Positive Sample 2", key="ps2"):
        st.session_state["review_input"] = pos_samples[1]
    if pc3.button("Positive Sample 3", key="ps3"):
        st.session_state["review_input"] = pos_samples[2]

    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)

    # --- Negative samples ---
    st.markdown(
        "<div style='font-family:JetBrains Mono; font-size:0.78rem; font-weight:700; color:#fb7185; "
        "background:rgba(244,63,94,0.08); border:1px solid rgba(244,63,94,0.3); border-radius:8px; "
        "padding:6px 14px; margin-bottom:8px; display:inline-block;'>NEGATIVE REVIEWS</div>",
        unsafe_allow_html=True,
    )
    neg_samples = [
        "Terrible experience — it broke after two days and support never replied to my emails.",
        "Waste of money. Disconnects constantly, horrible sound quality, very disappointed.",
        "Completely defective out of the box. Stopped working in 5 minutes and won't turn back on.",
    ]
    nc1, nc2, nc3 = st.columns(3)
    if nc1.button("Negative Sample 1", key="ns1"):
        st.session_state["review_input"] = neg_samples[0]
    if nc2.button("Negative Sample 2", key="ns2"):
        st.session_state["review_input"] = neg_samples[1]
    if nc3.button("Negative Sample 3", key="ns3"):
        st.session_state["review_input"] = neg_samples[2]

    st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)

    review_text = st.text_area(
        "Customer Review Text",
        key="review_input",
        height=140,
        placeholder="Type or paste review here e.g. This product exceeded my expectations, super comfortable and great value..."
    )

    if st.button("🔮 PREDICT SENTIMENT NOW"):
        if not review_text or not review_text.strip():
            st.warning("Please type a review first.")
        else:
            cleaned = clean_text(review_text)
            if not cleaned.strip():
                st.warning("No meaningful words remained after preprocessing text.")
            else:
                vec = vectorizer.transform([cleaned])
                pred = model.predict(vec)[0]
                proba = model.predict_proba(vec)[0] if hasattr(model, "predict_proba") else None
                
                st.markdown("<br>", unsafe_allow_html=True)

                if pred == "positive":
                    st.markdown(
                        """
                        <div style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(16, 185, 129, 0.05) 100%); border: 2px solid #10b981; border-radius: 16px; padding: 24px; text-align: center; box-shadow: 0 0 30px rgba(16, 185, 129, 0.25);">
                          <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: #a7f3d0; letter-spacing: 0.15em; text-transform: uppercase;">Classification Output</div>
                          <div style="font-family: 'Outfit', sans-serif; font-size: 2.4rem; font-weight: 800; color: #34d399; margin-top: 4px;">
                            ✅ POSITIVE SENTIMENT
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div style="background: linear-gradient(135deg, rgba(244, 63, 94, 0.2) 0%, rgba(244, 63, 94, 0.05) 100%); border: 2px solid #f43f5e; border-radius: 16px; padding: 24px; text-align: center; box-shadow: 0 0 30px rgba(244, 63, 94, 0.25);">
                          <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: #fecdd3; letter-spacing: 0.15em; text-transform: uppercase;">Classification Output</div>
                          <div style="font-family: 'Outfit', sans-serif; font-size: 2.4rem; font-weight: 800; color: #fb7185; margin-top: 4px;">
                            ❌ NEGATIVE SENTIMENT
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if proba is not None:
                    classes = list(model.classes_)
                    conf = proba[classes.index(pred)]
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.metric("Model Confidence Score", f"{conf * 100:.1f}%")
                    st.progress(float(conf))

                with st.expander("Inspect Preprocessed Clean Text Tokens"):
                    st.code(cleaned, language="text")
