from langchain.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

URLS = [
    # --- BigCommerce – shipping & refunds ---
    "https://developer.bigcommerce.com/docs/store-operations/shipping",
    "https://developer.bigcommerce.com/docs/store-operations/orders/refunds",
    # --- Stripe – disputes & chargebacks ---
    # "https://docs.stripe.com/disputes",  
    # --- WooCommerce – REST API reference ---
    # "https://woocommerce.github.io/woocommerce-rest-api-docs/v3.html",
]

    ########################
    #### Your code here (~2-3 lines of code) ####
    ########################
try:
    # --- Fetch documents from the web ---
    raw_docs = []
    for url in URLS:
        loader = WebBaseLoader(url)
        raw_docs.extend(loader.load())

    print(f"Fetched {len(raw_docs)} documents from the web.")

except Exception as e:
    print("⚠️  Web fetch failed, using offline copies:", e)

chunks = []

print ("below chunk")

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=100,       # 300 tokens per chunk
    chunk_overlap=30,     # 30-token overlap
    encoding_name="gpt2"  # tokenization style
)

chunks = text_splitter.split_documents(raw_docs)


model = SentenceTransformer("thenlper/gte-small")


embedding_vector = []


# Embed the sentence "Hello world! and store it in an embedding_vector.
"""
YOUR CODE HERE (~2 lines of code)
"""
# Encode the sentence

texts=[]

for chunk in chunks:
  texts.append(chunk.page_content)



embedding_vector = model.encode(texts, convert_to_numpy=True)

print(len(embedding_vector))
