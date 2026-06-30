"""
app.py — Yelp Recommender Demo (1st place, USC DSCI 553)
Loads pre-computed lookup tables only. No live model inference.
"""

import os
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

DEMO_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data")

st.set_page_config(
    page_title="Yelp Recommender - 1st Place USC DSCI 553, Spring 26",
    layout="wide",
)


@st.cache_data
def load_data():
    users = pd.read_parquet(os.path.join(DEMO_DATA, "users.parquet"))
    businesses = pd.read_parquet(os.path.join(DEMO_DATA, "businesses.parquet"))
    top10 = pd.read_parquet(os.path.join(DEMO_DATA, "top10_recs.parquet"))
    error_dist = pd.read_parquet(os.path.join(DEMO_DATA, "error_distribution.parquet"))
    return users, businesses, top10, error_dist


users_df, biz_df, top10_df, error_df = load_data()
biz_lookup = biz_df.set_index("business_id")

# ── sidebar ────────────────────────────────────────────────────────────────
st.sidebar.markdown("### Built by Jitesh Mishra")
st.sidebar.markdown("MS Applied DS @ USC")
st.sidebar.markdown("---")

user_labels = {
    row.user_id: "{} — {} reviews, {:.1f} avg".format(
        row.name if isinstance(row.name, str) and row.name else row.user_id[:8],
        row.review_count, row.average_stars
    )
    for row in users_df.itertuples()
}
st.sidebar.caption("These are the 500 most active reviewers in the training data. Pick one to explore their top 10 personalized recommendations.")
selected_user_id = st.sidebar.selectbox(
    "Select a Yelp user",
    options=users_df["user_id"].tolist(),
    format_func=lambda uid: user_labels.get(uid, uid),
)

st.sidebar.markdown("---")
st.sidebar.caption("Recommendations computed from the 1st-place DSCI 553 model. Limited to 500 most active users for demo performance.")

# ── header ─────────────────────────────────────────────────────────────────
st.title("Yelp Recommender - 1st Place")
st.markdown("#### USC DSCI 553, Spring 26")

tab1, tab2, tab3 = st.tabs(["Try It", "How it Works", "Model Performance"])

# ── TAB 1: Try It ────────────────────────────────────────────────────────────
with tab1:
    user_row = users_df[users_df["user_id"] == selected_user_id].iloc[0]

    st.subheader("User Profile")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", int(user_row["review_count"]))
    c2.metric("Avg Stars", "{:.2f}".format(user_row["average_stars"]))
    c3.metric("Fans", int(user_row["fans"]))
    c4.metric("Friends", int(user_row["friends_count"]))

    st.markdown("---")
    st.subheader("Top 10 Recommended Businesses")

    user_recs = top10_df[top10_df["user_id"] == selected_user_id].sort_values("rank")
    total_rows = len(user_recs)

    # Add enumerate to track the loop index 'i'
    for i, row in enumerate(user_recs.itertuples()):
        biz = biz_lookup.loc[row.business_id] if row.business_id in biz_lookup.index else None
        if biz is None:
            continue
        full_stars = int(round(row.predicted_rating))
        stars_display = "★" * full_stars + "☆" * (5 - full_stars)

        with st.container():
            col1, col2, col3 = st.columns([3, 2, 2])
            with col1:
                st.markdown("**#{}. {}**".format(row.rank, biz["name"]))
                st.caption("{}, {} — {}".format(biz["address"], biz["city"], biz["categories"]))
            with col2:
                st.markdown("Predicted: **{}** ({:.2f})".format(stars_display, row.predicted_rating))
            with col3:
                st.markdown("Actual avg: {:.1f} ★ ({} reviews)".format(biz["stars"], biz["review_count"]))
            
            # Only print the divider if this is NOT the last element
            if i < total_rows - 1:
                st.markdown("---")
            else:
                st.markdown("")
                st.markdown("")
                st.markdown("")
                # st.markdown("")
                # st.markdown("")
                # st.markdown("")


# ── TAB 2: How it Works ──────────────────────────────────────────────────────
with tab2:
    st.subheader("Methodology")
    st.markdown("""
This recommender is a **weighted hybrid** model (Burke's taxonomy) combining a model-based
predictor with item-based collaborative filtering, trained on the Yelp academic dataset.

**Architecture**

```
Final Prediction
    = 0.98 × Model-based Prediction
    + 0.02 × Item-based Collaborative Filtering (Pearson, top-25 neighbors)

Model-based Prediction
    = 0.78 × XGBoost (2-seed averaged)
    + 0.22 × GradientBoostingRegressor
```

**Feature Engineering — ~110 features per (user, business) pair**

- User metadata: review count, average stars, fans, elite years, account age, compliments
- Business metadata: stars, review count, price range, location, category count
- Check-in temporal patterns: lunch / dinner / late-night / weekend share, peak-to-mean ratio
- Photo counts per business
- Leave-one-out user/business rating means (prevents target leakage during training)
- Lexicon-based sentiment mined from tip text (250-word polarity lexicon with negation
  flipping and intensifier weighting)
- Supervised TF-IDF → Ridge regressor predicting rating from tip text, fit with 5-fold
  out-of-fold validation, aggregated to per-user / per-business / per-pair statistics
- Top-30 category one-hot encodings
- 16 explicit Yelp attribute binaries (GoodForKids, OutdoorSeating, WiFi, etc.)
- Friends-graph collaborative feature: how a user's friends rated the same business

**Result:** 1st place on the held-out test set, RMSE 0.96833, beating the TA baseline of 0.9800.

**Project Constraints**

This was a graduate coursework competition (USC DSCI 553, Spring 2026) with strict rules that shaped
the engineering approach:

- **Spark RDD only** — all data ingestion, joining, and aggregation had to use Spark RDDs. Spark
  DataFrame, Dataset, and SparkSQL were explicitly disallowed and would score zero, regardless of
  prediction accuracy.
- **Fixed environment** — Python 3.6, Scala 2.12, JDK 1.8, Spark 3.1.2. Code was graded by running it
  directly in this exact stack; library version mismatches carried a grading penalty.
- **25-minute hard runtime cap** — any submission exceeding 25 minutes received zero points,
  which directly motivated the model and feature engineering efficiency choices.
- **Single-file submission, no pretrained models** — only one file (`competition.py`) could be
  submitted, and all model training had to happen at runtime from raw data. Submitting a pretrained
  model was not allowed.
- **No external validation data** — the model had to train and predict using only the provided
  training, user, business, check-in, tip, and photo data, with performance graded against a held-out
  set the TAs never released.
- **Beat the TA baseline** — full credit required beating an RMSE of 0.9800 on the grading data, with
  placement-based bonus points awarded by leaderboard rank.

```
Source code not shared per USC academic integrity policy.
```
    """)
st.markdown("")
st.markdown("")
st.markdown("")
# st.markdown("")
# st.markdown("")
# st.markdown("")
    
# ── TAB 3: Model Performance ─────────────────────────────────────────────────
with tab3:
    st.subheader("Final Validation RMSE")
    c1, c2 = st.columns(2)
    c1.metric("This Model", "0.96833")
    c2.metric("TA Baseline", "0.9800", delta="-0.012", delta_color="normal")

    st.markdown("---")
    st.subheader("Error Distribution")
    st.caption("Absolute error between predicted and actual rating, across the held-out test set.")

    fig = go.Figure(data=[
        go.Bar(
            x=error_df["bucket"],
            y=error_df["count"],
            marker_color="#2DD4BF",
        )
    ])
    fig.update_layout(
        xaxis_title="Absolute Error",
        yaxis_title="Number of Predictions",
        plot_bgcolor="#0F172A",
        paper_bgcolor="#0F172A",
        font_color="#F1F5F9",
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    total_preds = int(error_df["count"].sum())
    pct_under_1 = error_df.iloc[0]["count"] / total_preds * 100
    st.caption("{:.1f}% of predictions were within 1 star of the actual rating ({:,} total test predictions).".format(
        pct_under_1, total_preds
    ))

st.markdown("")
st.markdown("")
st.markdown("")
# st.markdown("")
# st.markdown("")
# st.markdown("")

# ── footer ───────────────────────────────────────────────────────────────────



# st.markdown("---")
# st.markdown(
#     """
#     <div style="display:flex; justify-content:space-between; align-items:center; padding-top:8px;">
#         <span style="color:#94A3B8; font-size:0.9rem;">
#             Built by Jitesh Mishra · MS Applied DS @ USC
#         </span>
#         <span style="font-size:0.9rem;">
#             <a href="https://github.com/Jitesh-Mishra" target="_blank" style="color:#2DD4BF; text-decoration:none; margin-right:18px;">GitHub</a>
#             <a href="https://www.linkedin.com/in/jitesh-mishra-usc/" target="_blank" style="color:#2DD4BF; text-decoration:none; margin-right:18px;">LinkedIn</a>
#             <a href="mailto:jitesh.mishra0210@gmail.com" style="color:#2DD4BF; text-decoration:none;">Email</a>
#         </span>
#     </div>
#     """,
#     unsafe_allow_html=True,
# )


# #  ── footer ───────────────────────────────────────────────────────────────────
# st.markdown("---")
# st.markdown(
#     """
#     <style>
#         .app-footer {
#             display: flex;
#             justify-content: space-between;
#             align-items: center;
#             padding: 8px 0 4px 0;
#         }
#         .app-footer span.left { color: #94A3B8; font-size: 0.9rem; }
#         .app-footer a {
#             color: #2DD4BF;
#             text-decoration: none;
#             font-size: 0.9rem;
#             margin-left: 18px;
#         }
#     </style>
#     <div class="app-footer">
#         <span class="left">Built by Jitesh Mishra · MS Applied DS @ USC</span>
#         <span>
#             <a href="https://github.com/Jitesh-Mishra" target="_blank">GitHub</a>
#             <a href="https://www.linkedin.com/in/jitesh-mishra-usc/" target="_blank">LinkedIn</a>
#             <a href="mailto:jitesh.mishra0210@gmail.com">Email</a>
#         </span>
#     </div>
#     """,
#     unsafe_allow_html=True,
# )


st.markdown(
    """
    <style>
        .block-container { padding-bottom: 0rem; }
        .app-footer-divider {
            border: none;
            border-top: 2px solid #757480;
            margin: 12px 0 8px 0;
        }
        .app-footer {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0 0 4px 0;
        }
        .app-footer span.left { color: #94A3B8; font-size: 0.9rem; }
        .app-footer a {
            color: #2DD4BF;
            text-decoration: none;
            font-size: 0.9rem;
            margin-left: 18px;
        }
    </style>
    <hr class="app-footer-divider">
    <div class="app-footer">
        <span class="left">Built by Jitesh Mishra · MS Applied DS @ USC</span>
        <span>
            <a href="https://github.com/Jitesh-Mishra" target="_blank">GitHub</a>
            <a href="https://www.linkedin.com/in/jitesh-mishra-usc/" target="_blank">LinkedIn</a>
            <a href="mailto:jitesh.mishra0210@gmail.com">Email</a>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)