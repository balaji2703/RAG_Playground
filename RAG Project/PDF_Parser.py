import streamlit as st
from sentence_transformers import SentenceTransformer
import os, pathlib, textwrap, glob
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
#from sentence_transformers import SentenceTransformer
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from openai import OpenAI
from langchain_openai import ChatOpenAI
import os
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain

OPEN_API_KEY = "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"


# -----------------------------
# Streamlit UI for RAG Playground
# -----------------------------
st.title("🧠 RAG Playground (Streamlit Version)")
st.markdown("Experiment with GPT Style model for RAG interface.")

# Sidebar for model selection
with st.sidebar:    
    st.header("⚙️ Settings")
    temperature_input = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)
    max_new_tokens_input = st.slider("Max New Tokens", 10, 500, 100, 10)

# Main input area
user_question = st.text_area("Write your prompt here ", height=50)


# Footer
st.markdown("---")
st.caption("Built with Streamlit + Hugging Face Transformers")





# Split long texts into smaller, manageable chunks for embedding
from langchain.text_splitter import RecursiveCharacterTextSplitter

#pdf_paths = glob.glob("/Users/balajiparthasarathy/Desktop/Balaji/AI Projects/ai-eng-projects/RAG Project/Criclet_Rules.pdf")
pdf_paths = glob.glob("./Criclet_Rules.pdf")
#print(pdf_paths)
raw_docs = []

#print (pdf_paths)
#print (pdf_paths[0])
loader = PyPDFLoader(pdf_paths[0])
raw_docs.extend(loader.load())


#print(f"Loaded {len(raw_docs)} PDF pages from {len(pdf_paths)} files.")

chunks = []


text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=300,       # 300 tokens per chunk
    chunk_overlap=30,     # 30-token overlap
    encoding_name="gpt2"  # tokenization style
)

# --- Split into chunks ---
chunks = text_splitter.split_documents(raw_docs)
#print(f"✅ {len(chunks)} chunks ready for embedding")

# --- Inspect overlap for first 2 chunks ---
#print("---- Chunk 1 ----")
#print(chunks[0].page_content)
#print("---- Chunk 2 ----")
#print(chunks[1].page_content)

# Optional: show last 30 tokens of chunk 1 vs first 30 tokens of chunk 2
#print("\n---- Overlap Check ----")
#print("End of Chunk 1:", chunks[0].page_content[-100:])  # last ~100 chars
#print("Start of Chunk 2:", chunks[1].page_content[:100])  # first ~100 chars



# Load the GTE-small embedding model
#model = SentenceTransformer("thenlper/gte-small")
#embeddings = HuggingFaceEmbeddings(model_name="thenlper/gte-small", model_kwargs={"device": "cpu"})




# manually load on CPU (this avoids meta tensors)
#embed_model = SentenceTransformer("thenlper/gte-small", device="cpu")


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_kwargs={"device": "cpu"}
)

#embedding_vector = model.encode(texts, convert_to_numpy=True)

embedding_vector = []


# Embed the sentence "Hello world! and store it in an embedding_vector.

# Encode the sentence

texts=[]

for chunk in chunks:
  texts.append(chunk.page_content)

#print(texts[2])

#embedding_vector = model.encode(texts, convert_to_numpy=True)

#print(len(embedding_vector))
#print(embedding_vector[0])

#print (len(texts))

# 4. Build the FAISS index
#vectordb = FAISS.from_texts(embedding_vector)
vectordb = FAISS.from_texts(texts, embedding=embeddings)

# 5. Create a retriever (k = number of top matches to return)
retriever = vectordb.as_retriever(search_kwargs={"k": 10})

# 6. Save the FAISS vector store locally
vectordb.save_local("faiss_index_gte_small")

# 4. Confirm how many embeddings were stored
#print("✅ Vector store with", vectordb.index.ntotal, "embeddings")

llm = ChatOpenAI(model="gpt-4o-mini", 
                 temperature=temperature_input,
                 api_key=OPEN_API_KEY,
                 max_tokens=max_new_tokens_input)

prompt_template = """
You are a **Customer Support Chatbot**. Use only the information in CONTEXT to answer.
If the answer is not in CONTEXT, respond with “I'm not sure from the docs.”

Rules:
1) Use ONLY the provided <context> to answer.
2) If the answer is not in the context, say: "I don't know based on the retrieved documents."
3) Be concise and accurate. Prefer quoting key phrases from the context.
4) When possible, cite sources as [source: {context}] using the metadata.

Context:
{context}

Question:
{question}

Answer only based on the context above:
"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template
)

# --- 5. Build RAG Chain ---
rag_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
    combine_docs_chain_kwargs={"prompt": prompt}
)

# --- 6. Prepare Question ---
#user_question = "when was the rules updated last"

# --- 7. Retrieve Context ---
# Retrieve top-matching chunks (context) from FAISS
#retrieved_docs = retriever.get_relevant_documents(user_question)
#context = "\n\n".join([doc.page_content for doc in retrieved_docs])

# --- 8. Run the LLM with both context + question ---
#result = rag_chain({
 #   "question": user_question,
  #  "context": context,
   # "chat_history": [] 
#})


# Generate button
if st.button("🚀 Generate Text"):
    if user_question.strip():
        with st.spinner("Generating response..."):
            result = rag_chain.invoke({
            "question": user_question,
            "chat_history": []  # required input
            })
        st.subheader("Generated Text:")
        st.write(result)
    else:
        st.warning("Please enter a prompt before generating.")



result = rag_chain.invoke({
    "question": user_question,
    "chat_history": []  # required input
})

# ----------------------------
# 7. Show Answer + Context
# ----------------------------
#print("\n💬 Question:", user_question)
#print("\n🧠 Final Answer:", result["answer"])

