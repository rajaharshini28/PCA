import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.title("PCA Visualization")

data = {
    "Age":[19,21,20,23,31,22,35,23,64,30],
    "Income":[15,15,16,16,17,17,18,18,19,19],
    "Spending":[39,81,6,77,40,76,6,94,3,72]
}

df = pd.DataFrame(data)

components = st.sidebar.slider(
    "Number of Components",
    2,
    3,
    2
)

X = StandardScaler().fit_transform(df)

pca = PCA(n_components=components)

X_pca = pca.fit_transform(X)

st.write(
    "Explained Variance Ratio:",
    pca.explained_variance_ratio_
)

pca_df = pd.DataFrame(
    X_pca,
    columns=[f"PC{i+1}" for i in range(components)]
)

st.dataframe(pca_df)

if components >= 2:
    fig, ax = plt.subplots()

    ax.scatter(
        pca_df["PC1"],
        pca_df["PC2"]
    )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    st.pyplot(fig)