import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

st.set_page_config(page_title="Wholesale Client Segments", page_icon="🛒", layout="wide")

# ---------------------------------------------------------------
# load the data and the saved files from the notebook
# ---------------------------------------------------------------
shop = pd.read_csv('Wholesale_customersd_ata.csv')
spend_cols = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

with open('wholesale_kmeans.pkl', 'rb') as f:
    segment_model = pickle.load(f)
with open('wholesale_scaler.pkl', 'rb') as f:
    spend_scaler = pickle.load(f)
with open('wholesale_pca.pkl', 'rb') as f:
    spend_pca = pickle.load(f)
with open('wholesale_limits.pkl', 'rb') as f:
    upper_limits = pickle.load(f)

k_scores = pd.read_csv('wholesale_k_scores.csv').round(3)

# the same steps as in the notebook: cut to the limits -> scale -> predict
capped_all = pd.DataFrame(np.minimum(shop[spend_cols].values, upper_limits), columns=spend_cols)
scaled_all = pd.DataFrame(spend_scaler.transform(capped_all), columns=spend_cols)
shop['Segment'] = segment_model.predict(scaled_all)

map_all = spend_pca.transform(scaled_all)
shop['PCA1'] = map_all[:, 0]
shop['PCA2'] = map_all[:, 1]

shop['Channel name'] = shop['Channel'].map({1: 'Horeca (hotel / restaurant / cafe)', 2: 'Retail'})
shop['Region name'] = shop['Region'].map({1: 'Lisbon', 2: 'Oporto', 3: 'Other region'})

segment_avg = shop.groupby('Segment')[spend_cols].mean()
all_avg = shop[spend_cols].mean()
segment_count = shop['Segment'].value_counts().sort_index()

# the names come from the notebook (average spending and Channel of each segment)
segment_names = {
    0: "Small all-round buyers",
    1: "Grocery and cleaning heavy buyers",
    2: "Fresh and frozen heavy buyers"
}
segment_story = {
    0: "Spends less than the other groups in every product group. Mostly hotels, restaurants and cafes.",
    1: "Spends a lot on Grocery, Milk and Detergents_Paper. Almost all of them are retail shops.",
    2: "Spends a lot on Fresh and Frozen food. Most of them are hotels, restaurants and cafes."
}
segment_offer = {
    0: "Offer: bundles of the products they already buy, to make the order a little bigger.",
    1: "Offer: bulk discounts and a regular delivery plan for grocery and cleaning products.",
    2: "Offer: priority delivery of fresh products and packages of frozen food."
}
segment_color = {0: '#1f77b4', 1: '#d62728', 2: '#2ca02c'}

# ---------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### Student")
    st.text("Name: Ngai Yaw")
    st.text("ID: PIU20240087")
    st.markdown("---")
    st.markdown("### About the project")
    st.write("K-Means groups **440 wholesale clients** by their yearly spending on six product groups.")
    st.write("Steps: cut the extreme values, scale, PCA for the map, K-Means with **k = 3**.")
    with st.expander("Look at the data"):
        st.dataframe(shop[['Channel', 'Region'] + spend_cols + ['Segment']].head(100))

# ---------------------------------------------------------------
# title
# ---------------------------------------------------------------
st.title("🛒 Wholesale Client Segment Finder")
st.write("A wholesale distributor can group its clients by what they buy. "
         "Enter the yearly spending of a client to find the segment and a suggested offer.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clients", len(shop))
c2.metric("Segments", 3)
c3.metric("Product groups", 6)
c4.metric("Silhouette score", float(k_scores.loc[k_scores['k'] == 3, 'silhouette'].iloc[0]))

tab_find, tab_map, tab_profile, tab_k = st.tabs(
    ["🔎 Find a client's segment", "🗺️ Segment map", "📊 Segment profiles", "📈 How k was chosen"]
)

# ---------------------------------------------------------------
# tab 1: find the segment of a client
# ---------------------------------------------------------------
with tab_find:
    st.subheader("Yearly spending of the client (monetary units)")

    start_from = st.selectbox(
        "Start from",
        ["Typical client of the whole data", "Segment 0 average", "Segment 1 average", "Segment 2 average"]
    )
    if start_from == "Typical client of the whole data":
        start_values = shop[spend_cols].median()
    else:
        start_values = segment_avg.loc[int(start_from.split()[1])]

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        in_fresh = st.number_input("Fresh", 0, 200000, int(start_values['Fresh']), 500, key="fresh_" + start_from)
        in_frozen = st.number_input("Frozen", 0, 200000, int(start_values['Frozen']), 500, key="frozen_" + start_from)
    with col_b:
        in_milk = st.number_input("Milk", 0, 200000, int(start_values['Milk']), 500, key="milk_" + start_from)
        in_detergents = st.number_input("Detergents_Paper", 0, 200000, int(start_values['Detergents_Paper']), 500, key="det_" + start_from)
    with col_c:
        in_grocery = st.number_input("Grocery", 0, 200000, int(start_values['Grocery']), 500, key="grocery_" + start_from)
        in_delicassen = st.number_input("Delicassen", 0, 200000, int(start_values['Delicassen']), 500, key="deli_" + start_from)

    if st.button("Find the segment", type="primary"):
        client_row = pd.DataFrame(
            [[in_fresh, in_milk, in_grocery, in_frozen, in_detergents, in_delicassen]],
            columns=spend_cols
        )
        client_capped = pd.DataFrame(np.minimum(client_row.values, upper_limits), columns=spend_cols)
        client_scaled = pd.DataFrame(spend_scaler.transform(client_capped), columns=spend_cols)
        client_segment = int(segment_model.predict(client_scaled)[0])
        client_point = spend_pca.transform(client_scaled)[0]

        st.session_state['client_point'] = client_point
        st.session_state['client_segment'] = client_segment

        st.success(f"This client belongs to **Segment {client_segment}: {segment_names[client_segment]}**")
        st.write(segment_story[client_segment])
        st.info(segment_offer[client_segment])

        m1, m2, m3 = st.columns(3)
        m1.metric("Total yearly spending", f"{int(client_row.values.sum()):,}")
        m2.metric("Biggest product group", client_row.iloc[0].idxmax())
        m3.metric("Clients in this segment", f"{segment_count[client_segment]} ({segment_count[client_segment] / len(shop):.0%})")

        # the client compared with the average of the segment
        fig, ax = plt.subplots(figsize=(8, 4))
        bar_x = np.arange(len(spend_cols))
        ax.bar(bar_x - 0.2, client_row.iloc[0].values, width=0.4, label="This client", color='black')
        ax.bar(bar_x + 0.2, segment_avg.loc[client_segment].values, width=0.4,
               label=f"Segment {client_segment} average", color=segment_color[client_segment])
        ax.set_xticks(bar_x)
        ax.set_xticklabels(spend_cols, rotation=20)
        ax.set_ylabel("Yearly spending")
        ax.set_title("The client compared with the average of the segment")
        ax.legend()
        st.pyplot(fig)

        if (client_row.values > upper_limits).any():
            st.caption("Some values are bigger than the limits of the training data, so they were cut to the limit before the prediction (as in the notebook).")
    else:
        st.caption("Change the numbers and press the button.")

# ---------------------------------------------------------------
# tab 2: the map of all clients
# ---------------------------------------------------------------
with tab_map:
    st.subheader("All clients on the PCA map")
    st.write("Six spending columns are reduced to two components (PCA) to draw the clusters. "
             "Each point is a client; the colour is the segment.")

    pick_channel = st.multiselect("Channel", list(shop['Channel name'].unique()), default=list(shop['Channel name'].unique()))
    pick_region = st.multiselect("Region", list(shop['Region name'].unique()), default=list(shop['Region name'].unique()))

    shown = shop[shop['Channel name'].isin(pick_channel) & shop['Region name'].isin(pick_region)]

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for seg in [0, 1, 2]:
        seg_points = shown[shown['Segment'] == seg]
        ax2.scatter(seg_points['PCA1'], seg_points['PCA2'], s=25, alpha=0.7,
                    color=segment_color[seg], label=f"Segment {seg}: {segment_names[seg]}")

    if 'client_point' in st.session_state:
        ax2.scatter(st.session_state['client_point'][0], st.session_state['client_point'][1],
                    marker='*', s=400, color='gold', edgecolor='black', label="Your client")

    ax2.set_xlabel("PCA 1")
    ax2.set_ylabel("PCA 2")
    ax2.legend(fontsize=8)
    st.pyplot(fig2)
    st.caption(f"{len(shown)} clients are shown. The two components keep {spend_pca.explained_variance_ratio_.sum():.1%} of the information.")

# ---------------------------------------------------------------
# tab 3: segment profiles
# ---------------------------------------------------------------
with tab_profile:
    st.subheader("What does each segment buy?")
    pick_segment = st.radio("Segment", [0, 1, 2], format_func=lambda s: f"Segment {s}: {segment_names[s]}", horizontal=True)

    seg_data = shop[shop['Segment'] == pick_segment]
    retail_share = (seg_data['Channel'] == 2).mean()

    p1, p2, p3 = st.columns(3)
    p1.metric("Clients", len(seg_data))
    p2.metric("Retail shops", f"{retail_share:.0%}")
    p3.metric("Hotels, restaurants, cafes", f"{1 - retail_share:.0%}")

    st.write(segment_story[pick_segment])

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    bar_x = np.arange(len(spend_cols))
    ax3.bar(bar_x - 0.2, all_avg.values, width=0.4, label="All clients", color='lightgray')
    ax3.bar(bar_x + 0.2, segment_avg.loc[pick_segment].values, width=0.4,
            label=f"Segment {pick_segment}", color=segment_color[pick_segment])
    ax3.set_xticks(bar_x)
    ax3.set_xticklabels(spend_cols, rotation=20)
    ax3.set_ylabel("Average yearly spending")
    ax3.legend()
    st.pyplot(fig3)

    st.markdown("**Average spending of all segments**")
    st.dataframe(segment_avg.round(0).astype(int))

# ---------------------------------------------------------------
# tab 4: how k was chosen
# ---------------------------------------------------------------
with tab_k:
    st.subheader("How the number of clusters was chosen")

    fig4, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4))
    ax_a.plot(k_scores['k'], k_scores['WCSS'], marker='o')
    ax_a.axvline(3, color='red', linestyle='--')
    ax_a.set_title("Elbow method (WCSS)")
    ax_a.set_xlabel("k")
    ax_a.set_ylabel("WCSS")

    ax_b.plot(k_scores['k'], k_scores['silhouette'], marker='o', color='green')
    ax_b.axvline(3, color='red', linestyle='--')
    ax_b.set_title("Silhouette score")
    ax_b.set_xlabel("k")
    ax_b.set_ylabel("Silhouette score")
    st.pyplot(fig4)

    st.write("**Why k = 3?** The silhouette score is a little higher for k = 2 (0.396 against 0.366), "
             "but k = 2 only separates the big spenders on grocery. With k = 3 the fresh and frozen buyers "
             "(mostly restaurants and cafes) are a separate group, which is useful for the distributor. "
             "After k = 3 the silhouette score goes down and the elbow curve becomes flatter.")
    st.dataframe(k_scores)
