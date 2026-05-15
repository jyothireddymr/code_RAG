from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Embedding model (free, local)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load and chunk your document
loader = TextLoader("your_document.txt", encoding="utf-8")
docs = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50
).split_documents(loader.load())

# Create vector store (FAISS = free, local)
vectorstore = FAISS.from_documents(docs, embeddings)

# Retrieve relevant chunks for a query
query = "What is the return policy?"
relevant_docs = vectorstore.similarity_search(query, k=3)

# Build context for LLM
context = "\n".join([d.page_content for d in relevant_docs])
print("Retrieved context:")
print(context)

# Now pass context + question to any LLM
prompt = f"""Context:
{context}

Question: {query}
"""

print("\n--- Constructed Prompt ---")
print(prompt)
