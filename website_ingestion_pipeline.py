
import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


def load_documents_from_website(urls):
    print("Loading documents from websites...")

    documents = []

    for url in urls:
        print(f"\nLoading website: {url}")

        loader = WebBaseLoader(url)
        website_documents = loader.load()

        if website_documents:
            documents.extend(website_documents)
            print(f"Successfully loaded: {url}")
        else:
            print(f"No content found: {url}")

    if len(documents) == 0:
        raise ValueError("No website documents were loaded.")

    for i, doc in enumerate(documents[:3]):
        print(f"\nDocument {i+1}:")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print(f"Content length: {len(doc.page_content)} characters")
        print(f"Content preview: {doc.page_content[:200]}...")
        print("_" * 50)

    return documents


def split_documents_into_chunks(
    documents,
    chunk_size=500,
    chunk_overlap=0
):
    print(
        f"\nSplitting documents into chunks "
        f"with chunk_size={chunk_size} "
        f"and chunk_overlap={chunk_overlap}"
    )

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Number of chunks created: {len(chunks)}")

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n------ Chunk {i+1} ------")
        print(f"Content length: {len(chunk.page_content)} characters")
        print(f"Content: {chunk.page_content}")
        print("_" * 50)

    if len(chunks) > 5:
        print(f"\n...and {len(chunks) - 5} more chunks.")

    return chunks


def create_vector_store(
    chunks,
    persist_directory="db/chroma_website_db"
):
    print(f"\nCreating vector store: {persist_directory}")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print("Finished creating website vector store.")
    print(f"Vector store saved to: {persist_directory}")

    return vector_store


def main():
    print("Website RAG Ingestion Pipeline")

    website_urls = [
        "https://vssut.ac.in/",
    ]

    documents = load_documents_from_website(website_urls)

    chunks = split_documents_into_chunks(documents)

    create_vector_store(chunks)


if __name__ == "__main__":
    main()
