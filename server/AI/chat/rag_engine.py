import chromadb
from sentence_transformers import SentenceTransformer
import os

model = SentenceTransformer("all-miniLM-L6-v2")

client = chromadb.Client()