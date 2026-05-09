
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Conflict Intelligence Dashboard",
    layout="wide"
)

# -----------------------------------
# LOAD DATA
# -----------------------------------

@st.cache_data

def load_data():

    df = pd.read_csv("data/classified_data.csv")

    topic_df = pd.read_csv("data/topic_info.csv")

    return df, topic_df


df, topic_df = load_data()

# Remove "other"
df = df[df['community'] != 'other']

# -----------------------------------
# SIDEBAR FILTERS
# -----------------------------------

st.sidebar.title("Dashboard Filters")

community_options = ["All"] + sorted(
    df['community'].dropna().unique().tolist()
)

selected_community = st.sidebar.selectbox(
    "Select Community",
    community_options
)

hostility_threshold = st.sidebar.slider(
    "Minimum Hostility Score",
    min_value=0.0,
    max_value=1.0,
    value=0.12,
    step=0.01
)

# Apply filters
filtered_df = df.copy()

filtered_df = filtered_df[
    filtered_df['hostility_score'] >= hostility_threshold
]

if selected_community != "All":

    filtered_df = filtered_df[
        filtered_df['community'] == selected_community
    ]

# -----------------------------------
# TITLE
# -----------------------------------

st.title("Conflict Intelligence Dashboard")

st.markdown(
    "Analyze hostile online speech, community interactions, and conflict patterns using NLP and network analytics."
)

st.divider()

# -----------------------------------
# KPI METRICS
# -----------------------------------

st.subheader("Key Metrics")

col1, col2, col3, col4 = st.columns(4)


total_posts = len(filtered_df)

hostile_posts = filtered_df['is_hostile'].sum()

avg_score = filtered_df['hostility_score'].mean()

unique_communities = filtered_df['community'].nunique()

col1.metric("Total Posts", f"{total_posts:,}")

col2.metric("Hostile Posts", f"{hostile_posts:,}")

col3.metric("Avg Hostility", f"{avg_score:.2f}")

col4.metric("Communities", unique_communities)

st.divider()

# -----------------------------------
# TABS
# -----------------------------------

(
    tab1,
    tab2,
    tab3,
    tab4,
    tab5
) = st.tabs([
    "Community Analysis",
    "Hostility Analysis",
    "Topics",
    "Network Graph",
    "Sample Posts"
])

# ===================================
# TAB 1 - COMMUNITY ANALYSIS
# ===================================

with tab1:

    st.subheader("Top Communities")

    community_counts = (
        filtered_df['community']
        .value_counts()
        .reset_index()
    )

    community_counts.columns = ['community', 'count']

    fig = px.bar(
        community_counts.head(10),
        x='community',
        y='count',
        title="Most Frequently Targeted Communities"
    )

    st.plotly_chart(fig, width='stretch')

    st.subheader("Community Distribution Pie Chart")

    pie_fig = px.pie(
        community_counts.head(8),
        names='community',
        values='count'
    )

    st.plotly_chart(pie_fig, width='stretch')

# ===================================
# TAB 2 - HOSTILITY ANALYSIS
# ===================================

with tab2:

    st.subheader("Hostility Score Distribution")

    hist_fig = px.histogram(
        filtered_df,
        x='hostility_score',
        nbins=50,
        title="Hostility Score Histogram"
    )

    st.plotly_chart(hist_fig, width='stretch')

    st.subheader("Average Hostility by Community")

    hostility_by_comm = (
        filtered_df
        .groupby('community')['hostility_score']
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    bar_fig = px.bar(
        hostility_by_comm,
        x='community',
        y='hostility_score',
        title="Average Hostility Score"
    )

    st.plotly_chart(bar_fig, width='stretch')

# ===================================
# TAB 3 - TOPIC ANALYSIS
# ===================================

with tab3:

    st.subheader("Detected Conflict Topics")

    st.dataframe(topic_df, width='stretch')

    st.subheader("Word Cloud")

    all_text = " ".join(filtered_df['clean_text'].astype(str))

    if len(all_text.strip()) > 0:

        wordcloud = WordCloud(
            width=1200,
            height=500,
            background_color='black'
        ).generate(all_text)

        fig_wc, ax = plt.subplots(figsize=(14, 6))

        ax.imshow(wordcloud, interpolation='bilinear')

        ax.axis('off')

        st.pyplot(fig_wc)

# ===================================
# TAB 4 - NETWORK GRAPH
# ===================================

with tab4:

    st.subheader("Conflict Network Graph")

    try:

        st.iframe(
            "data/conflict_network.html",
            height=850
        )

    except:

        st.warning("Network graph not found.")

# ===================================
# TAB 5 - SAMPLE POSTS
# ===================================

with tab5:

    st.subheader("Hostile Sample Posts")

    sample_df = filtered_df[
        ['clean_text', 'community', 'hostility_score']
    ]

    sample_df = sample_df.sort_values(
        by='hostility_score',
        ascending=False
    )

    st.dataframe(
        sample_df.head(50),
        width='stretch'
    )

    st.subheader("Download Filtered Data")

    csv = sample_df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download CSV",
        data=csv,
        file_name='filtered_hostile_posts.csv',
        mime='text/csv'
    )

# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "Conflict Intelligence System | NLP + Network Analysis + Streamlit Dashboard"
)
