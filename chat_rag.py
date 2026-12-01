
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama

persistent_directory = "db/chroma_website_db"


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)


retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 5,
        "score_threshold": 0.3
    }
)


model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


system_message = SystemMessage(content="""
You are a helpful document-based AI assistant.

Rules:
1. Answer using ONLY the provided context.
2. If the answer is explicitly available, answer directly.
3. If the answer is unavailable, say "I don't know."
4. Never invent information.
5. Keep answers clear and conversational.
""")

print("\n================================")
print("       LOCAL RAG CHATBOT")
print("================================")
print("Ask questions about your documents.")
print("Type 'exit' to quit.\n")

while True:
    query = input("You: ").strip()

    if query.lower() in ["exit", "quit", "bye"]:
        print("\nAI: Goodbye!")
        break

    if not query:
        continue

    try:
        relevant_docs = retriever.invoke(query)

        if not relevant_docs:
            print("\nAI: I don't know. The information isn't available in my documents.\n")
            continue

        context = "\n".join(
            doc.page_content for doc in relevant_docs
        )

        combined_input = f"""
Context:
{context}

Question: {query}

Answer:
"""

        messages = [
            system_message,
            HumanMessage(content=combined_input)
        ]

        result = model.invoke(messages)

        print(f"\nAI: {result.content}\n")

    except Exception as e:
        print(f"\nAI: Something went wrong: {e}\n")
