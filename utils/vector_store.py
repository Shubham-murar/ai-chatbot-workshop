import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List, Dict, Any
import os
import numpy as np

class VectorStore:
    def __init__(self, collection_name: str = "workshop_knowledge_base"):
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self.embedding_model = None
        self.initialize_embeddings()
    
    def initialize_embeddings(self):
        """Initialize the embedding model"""
        try:
            self.embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            print("✅ Embedding model initialized")
        except Exception as e:
            print(f"⚠️ Error initializing embeddings: {e}")
            # Fallback to simple embeddings
            self.embedding_model = None
    
    def initialize_store(self, persist_directory: str = "./chroma_db"):
        """Initialize ChromaDB client and collection"""
        try:
            self.client = chromadb.PersistentClient(path=persist_directory)
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            print(f"✅ ChromaDB collection '{self.collection_name}' initialized")
            return True
        except Exception as e:
            print(f"❌ Error initializing vector store: {e}")
            return False
    
    def add_documents(self, chunks: List[str]):
        """Add document chunks to vector store"""
        if not chunks:
            print("⚠️ No chunks to add")
            return
        
        if not self.embedding_model:
            print("❌ Embedding model not available")
            return
        
        try:
            # Generate embeddings
            embeddings = []
            for chunk in chunks:
                embedding = self.embedding_model.embed_query(chunk)
                embeddings.append(embedding)
            
            # Generate IDs
            existing_count = self.collection.count()
            ids = [str(i) for i in range(existing_count, existing_count + len(chunks))]
            
            # Add to collection
            self.collection.add(
                documents=chunks,
                embeddings=embeddings,
                ids=ids
            )
            
            print(f"✅ Added {len(chunks)} chunks to vector store")
            
        except Exception as e:
            print(f"❌ Error adding documents: {e}")
    
    def search(self, query: str, top_k: int = 3) -> List[str]:
        """Search for relevant documents"""
        if not self.embedding_model or not self.collection:
            return ["Vector store not initialized"]
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.embed_query(query)
            
            # Search in collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "distances"]
            )
            
            if results and results["documents"]:
                return results["documents"][0]
            else:
                return ["No relevant context found"]
                
        except Exception as e:
            print(f"❌ Search error: {e}")
            return [f"Search error: {str(e)}"]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        if not self.collection:
            return {"documents": 0, "chunks": 0}
        
        try:
            count = self.collection.count()
            return {
                "documents": 1,  # We treat the collection as one document
                "chunks": count,
                "collection": self.collection_name
            }
        except:
            return {"documents": 0, "chunks": 0}
    
    def clear_collection(self):
        """Clear all documents from collection"""
        if self.collection:
            self.collection.delete()
            print("✅ Collection cleared")