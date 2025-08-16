import os, pandas as pd, streamlit as st
from agents.graph import run_pipeline

with st.sidebar.expander("Status"):
    st.write("Embeddings retrieval:", True)   # now always True
    st.write("OPENAI_API_KEY present:", bool(os.environ.get("OPENAI_API_KEY")))
    st.write("GI_EMBED_MODEL:", os.environ.get("GI_EMBED_MODEL","text-embedding-ada-002"))

st.set_page_config(page_title="Growth Intelligence (MVP)", layout="wide")
st.title("Multi-Agent Growth Intelligence – Demo")

st.sidebar.header("Settings")
query = st.sidebar.text_input("Query", "Find new hosts in Goa with pool and wifi")
top_k = st.sidebar.slider("Top-K", 1, 10, 5)
csv_path = st.sidebar.text_input("CSV path", "data/airbnb.csv")
use_llm = st.sidebar.checkbox("Use LLM for outreach", value=False)

run = st.sidebar.button("Run Agents")

if run:
    os.environ["GI_USE_LLM"] = "1" if use_llm else "0"
    results = run_pipeline(query, top_k, csv_path)
    df = pd.DataFrame(results)
    st.subheader("Ranked Prospects")
    st.dataframe(df[["id","name","neighbourhood","price","score"]])
    st.subheader("Draft Messages")
    for i, row in df.iterrows():
        with st.expander(f"{row['name']} – Score {row['score']:.2f}"):
            msg = st.text_area("Message", value=row["message"], height=180, key=f"msg_{i}")
            approve = st.button("Approve", key=f"approve_{i}")
            if approve:
                os.makedirs("outbox", exist_ok=True)
                with open(f"outbox/{row['id']}_approved.txt","w") as f:
                    f.write(msg)
                st.success(f"Saved approval for {row['name']}")
else:
    st.info("Pick a CSV file and run agents to see results.")
