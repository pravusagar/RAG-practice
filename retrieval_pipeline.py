from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}  # algorithm for similarity search, can be "cosine" or "euclidean"
)

query = "Who is the president of Lumenford?"

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 5,  # number of documents to retrieve
        "score_threshold": 0.3 #only retrieve documents with a similarity score above this threshold
        }
    )  


relevant_docs = retriever.invoke(query) 

print(f"Query: {query}")
# print(f"Number of relevant documents retrieved: {len(relevant_docs)}")
# print("data retrieved from vector store:")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")
    # print(f" Source: {doc.metadata['source']}")
    # print(f" content length: {len(doc.page_content)} characters")
    # print(f" content preview: {doc.page_content[:100]}...")  # Print first 200 characters
    # print(f" metadata: {doc.metadata}")
    
# combined_input=f"""
# Based on the following context, answer the question: {query} 
# Documents:
# {"".join(f"\n- {doc.page_content}" for doc in relevant_docs)}
# Please provide a detailed answer and include references to the source documents in your response. 
# If the answer is not contained within the provided documents, please respond with "I don't know."
# """  
combined_input = f"""
Context:
{"".join(f"\n{doc.page_content}" for doc in relevant_docs)}

Question: {query}

Answer:
"""



  
# model = ChatOpenAI(model="gpt-4o") paid version
model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

messages = [
   SystemMessage(content="""
You are a document-based question answering assistant.

Rules:
1. Answer using ONLY the provided documents.
2. Carefully read all the provided context.
3. If the answer is explicitly stated, give the answer directly.
4. Do not reject an answer because additional details are missing.
5. If the answer is not available in the documents, say "I don't know."
6. Never invent facts.
"""),
    HumanMessage(content=combined_input)
]

result = model.invoke(messages)

print("\nAnswer:")
print(result.content)