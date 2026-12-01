import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents_from_directory(doc_path="docs"):
    print(f"Loading documents from directory: {doc_path}")
    
    if not os.path.exists(doc_path):
        raise FileNotFoundError(f"The specified directory '{doc_path}' does not exist.")
    
    loader = DirectoryLoader(
        path=doc_path, 
        glob="*.txt", 
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
        )
    
    documents = loader.load()
    
    if len(documents) == 0:
        raise FileNotFoundError(f"No text documents found in the specified directory '{doc_path}'.")
    
    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i+1}:")
        print(f" Source: {doc.metadata['source']}")
        print(f" content length: {len(doc.page_content)} characters")
        print(f" content preview: {doc.page_content[:100]}...")  # Print first 200 characters
        print(f" metadata: {doc.metadata}")
    
    return documents



def split_documents_into_chunks(documents, chunk_size=500, chunk_overlap=0):
    print(f"Splitting documents into chunks with chunk_size={chunk_size} and chunk_overlap={chunk_overlap}")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Number of chunks created: {len(chunks)}")

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n ------Chunk------- {i+1}:")
            print(f"Content length: {len(chunk.page_content)} characters")
            print(f"Content: {chunk.page_content}")
            print("_" * 50)

        if len(chunks) > 5:
            print(f"\n...and {len(chunks) - 5} more chunks.")

    return chunks



def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print(f"creating vector store in cromadb: {persist_directory}")
    
    embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
     )
    
    print("Creating Chroma vector store.............")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}  #algorithm for similarity search, can be "cosine" or "euclidean"
    )
    print("finished creating vector store in cromadb")
    print(f"vector store saved to: {persist_directory}")
    
    return vector_store
    
 




def main():
    print("Hello AI")
    documents = load_documents_from_directory(doc_path="docs")
    
    chunks= split_documents_into_chunks(documents)
    
    create_vector_store(chunks)   
    
if __name__ == "__main__":
    main()