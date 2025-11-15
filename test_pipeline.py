
from haystack.document_stores.faiss import FAISSDocumentStore
from haystack.nodes import DensePassageRetriever, FARMReader
from haystack.pipelines import ExtractiveQAPipeline

# Initialize FAISS document store
document_store = FAISSDocumentStore(faiss_index_factory_str="Flat")

# Initialize retriever
retriever = DensePassageRetriever(
    document_store=document_store,
    query_embedding_model="facebook/dpr-question_encoder-single-nq-base",
    passage_embedding_model="facebook/dpr-ctx_encoder-single-nq-base"
)

# Add some test documents
docs = [
    {"content": "Monthly sales for product A increased by 10 percent.", "meta": {"source": "Sales Report"}},
    {"content": "Customer feedback highlights issues with product B's delivery times.", "meta": {"source": "Customer Feedback"}}
]

# Write documents and update embeddings
document_store.write_documents(docs)
document_store.update_embeddings(retriever)

# Initialize reader and pipeline
reader = FARMReader("deepset/roberta-base-squad2", use_gpu=False)
pipe = ExtractiveQAPipeline(reader=reader, retriever=retriever)

# Test a query
query = "What happened to product A sales?"
result = pipe.run(query=query)

print("\nTest Query:", query)
print("\nAnswer:", result['answers'][0].answer)
print("Score:", result['answers'][0].score)