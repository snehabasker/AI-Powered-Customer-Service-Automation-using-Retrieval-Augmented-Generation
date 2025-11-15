
from haystack.document_stores.faiss import FAISSDocumentStore
from haystack.nodes import DensePassageRetriever, FARMReader
from haystack.pipelines import ExtractiveQAPipeline
import streamlit as st
import plotly.express as px
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="AI Business Insights",
    layout="wide"
)

if 'initialized' not in st.session_state:
    with st.spinner("Initializing AI models. This may take a minute on first run."):
        document_store = FAISSDocumentStore(faiss_index_factory_str="Flat")

        retriever = DensePassageRetriever(
            document_store=document_store,
            query_embedding_model="facebook/dpr-question_encoder-single-nq-base",
            passage_embedding_model="facebook/dpr-ctx_encoder-single-nq-base"
        )

        docs = [
            {"content": "Monthly sales for product A increased by 10 percent.", "meta": {"source": "Sales Report"}},
            {"content": "Customer feedback highlights issues with product B's delivery times.", "meta": {"source": "Customer Feedback"}},
            {"content": "Product C has received positive reviews for quality.", "meta": {"source": "Product Reviews"}},
            {"content": "The marketing campaign in Q1 generated 25 percent more leads.", "meta": {"source": "Marketing Report"}},
            {"content": "Revenue growth exceeded expectations by 15 percent in the last quarter.", "meta": {"source": "Financial Report"}},
        ]

        document_store.write_documents(docs)
        document_store.update_embeddings(retriever)

        reader = FARMReader(
            model_name_or_path="deepset/roberta-base-squad2",
            use_gpu=False
        )

        pipe = ExtractiveQAPipeline(reader=reader, retriever=retriever)

        st.session_state.pipe = pipe
        st.session_state.initialized = True
        st.session_state.query_history = []

st.title("AI Business Insight Generator")
st.markdown("Ask questions about your business data and get AI-powered insights.")

query = st.text_input(
    "Ask your business question:",
    placeholder="For example, what are the sales trends for product A?",
    key="query_input"
)

if query:
    if query not in st.session_state.query_history:
        st.session_state.query_history.append(query)
    logging.info(f"User query: {query}")

    with st.spinner("Analyzing your question."):
        try:
            prediction = st.session_state.pipe.run(
                query=query,
                params={
                    "Retriever": {"top_k": 5},
                    "Reader": {"top_k": 3}
                }
            )
            answers = prediction["answers"]
            logging.info(f"Pipeline returned {len(answers)} answers.")

            if answers:
                st.success(f"Found {len(answers)} answer(s).")
                for idx, ans in enumerate(answers, 1):
                    with st.expander(f"Answer {idx} (Confidence: {ans.score:.2%})", expanded=(idx == 1)):
                        st.markdown(f"Answer: {ans.answer}")
                        st.markdown(f"Context: _{ans.context}_")
                        st.markdown(f"Source: {ans.meta.get('source', 'Unknown')}")
                        st.progress(ans.score)
            else:
                st.warning("No answers were found. Please try rephrasing the question or ask something else.")

            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Monthly Sales Trend")
                dummy_data = pd.DataFrame({
                    "Month": ["January", "February", "March", "April", "May"],
                    "Sales": [200, 220, 250, 240, 280]
                })

                fig = px.line(
                    dummy_data,
                    x="Month",
                    y="Sales",
                    title="Sales Performance",
                    markers=True
                )
                fig.update_layout(
                    xaxis_title="Month",
                    yaxis_title="Sales in thousands",
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Product Performance")
                product_data = pd.DataFrame({
                    "Product": ["Product A", "Product B", "Product C"],
                    "Performance": [110, 85, 95]
                })

                fig2 = px.bar(
                    product_data,
                    x="Product",
                    y="Performance",
                    title="Product Performance Index",
                    color="Performance",
                    color_continuous_scale="Blues"
                )
                st.plotly_chart(fig2, use_container_width=True)

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            with st.expander("View error details"):
                st.exception(e)

with st.sidebar:
    st.header("About")
    st.markdown(
        """
        This app uses:
        - Haystack for document retrieval
        - FAISS for vector search
        - DPR for embeddings
        - RoBERTa for question answering
        """
    )

    st.markdown("---")

    st.header("Controls")
    if st.button("Reset App", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    if st.button("Clear History", use_container_width=True):
        st.session_state.query_history = []
        st.success("History cleared")

    st.markdown("---")

    if st.session_state.get('query_history'):
        st.header("Query History")
        for i, q in enumerate(reversed(st.session_state.query_history[-5:]), 1):
            st.text(f"{i}. {q}")

    st.markdown("---")
    st.caption("Built with Streamlit and Haystack")
