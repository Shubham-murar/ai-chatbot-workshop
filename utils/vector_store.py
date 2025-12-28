# [file name]: vector_store.py
import numpy as np
from typing import List, Dict, Any, Optional
import pickle
import os
import hashlib

class LocalVectorStore:
    def __init__(self, collection_name: str = "workshop_knowledge_base"):
        self.collection_name = collection_name
        self.store_path = f"./vector_store/{collection_name}"
        self.embeddings = []  # List of embedding vectors
        self.documents = []   # List of document texts
        self.metadata = []    # List of metadata dicts
        self.load_store()
    
    def load_store(self):
        """Load existing vector store from disk"""
        try:
            if os.path.exists(f"{self.store_path}.pkl"):
                with open(f"{self.store_path}.pkl", 'rb') as f:
                    data = pickle.load(f)
                    self.embeddings = data.get('embeddings', [])
                    self.documents = data.get('documents', [])
                    self.metadata = data.get('metadata', [])
                print(f"✅ Loaded existing vector store: {len(self.documents)} documents")
            else:
                os.makedirs("./vector_store", exist_ok=True)
                print("✅ Created new vector store")
        except Exception as e:
            print(f"⚠️ Error loading store: {e}")
            self.embeddings = []
            self.documents = []
            self.metadata = []
    
    def save_store(self):
        """Save vector store to disk"""
        try:
            os.makedirs("./vector_store", exist_ok=True)
            data = {
                'embeddings': self.embeddings,
                'documents': self.documents,
                'metadata': self.metadata
            }
            with open(f"{self.store_path}.pkl", 'wb') as f:
                pickle.dump(data, f)
            print(f"💾 Saved vector store: {len(self.documents)} documents")
        except Exception as e:
            print(f"❌ Error saving store: {e}")
    
    def initialize_store(self):
        """Initialize the vector store (compatibility method)"""
        print("✅ Local vector store initialized")
        return True
    
    def add_documents(self, chunks: List[str], metadata: List[Dict] = None):
        """Add document chunks to vector store with simple embeddings"""
        if not chunks:
            print("⚠️ No chunks to add")
            return
        
        print(f"📚 Adding {len(chunks)} chunks to vector store...")
        
        for i, chunk in enumerate(chunks):
            # Create simple embedding (TF-IDF style)
            embedding = self.create_simple_embedding(chunk)
            
            # Create metadata
            doc_metadata = {
                "text": chunk,
                "chunk_index": i,
                "chunk_id": f"chunk_{len(self.documents)}_{i}",
                "length": len(chunk),
                "source": "document"
            }
            
            # Add custom metadata if provided
            if metadata and i < len(metadata):
                doc_metadata.update(metadata[i])
            
            self.embeddings.append(embedding)
            self.documents.append(chunk)
            self.metadata.append(doc_metadata)
        
        # Save to disk
        self.save_store()
        print(f"✅ Added {len(chunks)} chunks to vector store")
    
    def create_simple_embedding(self, text: str, dimension: int = 100) -> List[float]:
        """Create a simple embedding vector for the text"""
        # Simple hash-based embedding (deterministic)
        text_hash = hashlib.md5(text.encode()).hexdigest()
        
        # Convert hash to fixed-length vector
        vector = []
        for i in range(0, len(text_hash) - 1, 2):
            if len(vector) >= dimension:
                break
            hex_pair = text_hash[i:i+2]
            vector.append(int(hex_pair, 16) / 255.0)  # Normalize to 0-1
        
        # Pad if needed
        while len(vector) < dimension:
            vector.append(0.0)
        
        return vector[:dimension]
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def search(self, query: str, top_k: int = 3) -> List[str]:
        """Search for relevant documents using simple similarity"""
        if not self.documents:
            return ["No documents in vector store"]
        
        print(f"🔍 Searching for: '{query}'")
        
        # Create embedding for query
        query_embedding = self.create_simple_embedding(query)
        
        # Calculate similarities
        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity = self.cosine_similarity(query_embedding, doc_embedding)
            similarities.append((similarity, i))
        
        # Sort by similarity (highest first)
        similarities.sort(reverse=True, key=lambda x: x[0])
        
        # Get top k results
        results = []
        for similarity, idx in similarities[:top_k]:
            if similarity > 0.1:  # Threshold to filter out irrelevant results
                results.append(self.documents[idx])
                print(f"  📄 Similarity: {similarity:.3f} - Chunk {idx}")
        
        if results:
            print(f"✅ Found {len(results)} relevant chunks")
            return results
        else:
            print("🔍 No relevant context found")
            return ["No relevant context found"]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        return {
            "documents": 1,  # We treat as one document
            "chunks": len(self.documents),
            "collection": self.collection_name,
            "status": "active",
            "storage": "local",
            "path": self.store_path
        }
    
    def clear_collection(self):
        """Clear all documents from collection"""
        self.embeddings = []
        self.documents = []
        self.metadata = []
        self.save_store()
        print("✅ Vector store cleared")
    
    def list_collections(self):
        """List all available collections"""
        collections = []
        if os.path.exists("./vector_store"):
            for file in os.listdir("./vector_store"):
                if file.endswith(".pkl"):
                    collections.append(file[:-4])  # Remove .pkl extension
        return collections

# Optional: Advanced version with sentence-transformers if available
try:
    from sentence_transformers import SentenceTransformer
    
    class EnhancedLocalVectorStore(LocalVectorStore):
        def __init__(self, collection_name: str = "workshop_knowledge_base"):
            super().__init__(collection_name)
            self.model = None
            self.initialize_embeddings()
        
        def initialize_embeddings(self):
            """Initialize sentence-transformers model"""
            try:
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
                print("✅ Advanced embedding model loaded")
            except Exception as e:
                print(f"⚠️ Could not load advanced embeddings: {e}")
                print("🔄 Falling back to simple embeddings")
                self.model = None
        
        def create_simple_embedding(self, text: str, dimension: int = 384) -> List[float]:
            """Create embedding using sentence-transformers if available"""
            if self.model:
                # Use sentence-transformers
                embedding = self.model.encode(text)
                return embedding.tolist()
            else:
                # Fallback to simple embedding
                return super().create_simple_embedding(text, dimension)
        
        def add_documents(self, chunks: List[str], metadata: List[Dict] = None):
            """Add documents with batch processing for better performance"""
            if not chunks:
                return
            
            if self.model:
                # Batch process embeddings
                embeddings = self.model.encode(chunks)
                self.embeddings.extend(embeddings.tolist())
            else:
                # Fallback to individual processing
                embeddings = [self.create_simple_embedding(chunk) for chunk in chunks]
                self.embeddings.extend(embeddings)
            
            # Add documents and metadata
            for i, chunk in enumerate(chunks):
                doc_metadata = {
                    "text": chunk,
                    "chunk_index": i,
                    "chunk_id": f"chunk_{len(self.documents)}_{i}",
                    "length": len(chunk),
                    "source": "document"
                }
                
                if metadata and i < len(metadata):
                    doc_metadata.update(metadata[i])
                
                self.documents.append(chunk)
                self.metadata.append(doc_metadata)
            
            self.save_store()
            print(f"✅ Added {len(chunks)} chunks with advanced embeddings")
    
    # Default to enhanced version
    VectorStore = EnhancedLocalVectorStore
    
except ImportError:
    print("ℹ️ sentence-transformers not available, using simple embeddings")
    # Fallback to basic version
    VectorStore = LocalVectorStore

    
