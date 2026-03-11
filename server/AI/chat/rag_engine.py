import chromadb
from sentence_transformers import SentenceTransformer
import os

model = SentenceTransformer("all-miniLM-L6-v2")

client = chromadb.Client()

collection = client.get_or_create_collection(name="university_data")

def index_documents():
    knowledge_folder = os.path.join(
        os.path.dirname(__file__),
        "knowledge"
    )
    
    documents = []
    ids = []
    
    for file in os.listdir(knowledge_folder):
        path = os.path.join(knowledge_folder, file)
        
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
            documents.append(text)
            ids.append(file)
    
    embeddings = model.encode(documents).tolist()
    
    collection.add(
        documents=documents,
        embeddings=embeddings,
        ids=ids
    )

index_documents()

def search_documents(query):
    query_embedding = model.encode([query]).tolist()
    
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=2
    )
    
    return results["documents"][0]