import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from docx import Document
import json

class VectorStore:
    def __init__(self, storage_path="./storage"):
        self.storage_path = storage_path
        self.vector_db_path = os.path.join(storage_path, "faiss_index")
        self.documents_path = os.path.join(storage_path, "documents.pkl")
        self.metadata_path = os.path.join(storage_path, "metadata.json")
        
        # Initialize sentence transformer for embeddings
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Create storage directory if it doesn't exist
        os.makedirs(storage_path, exist_ok=True)
        
        # Initialize or load existing vector database
        self.load_or_create_db()
        
    def load_or_create_db(self):
        """Load existing vector database or create new one"""
        if os.path.exists(self.vector_db_path):
            # Load existing FAISS index
            self.index = faiss.read_index(self.vector_db_path)
            
            # Load documents
            if os.path.exists(self.documents_path):
                with open(self.documents_path, 'rb') as f:
                    self.documents = pickle.load(f)
            else:
                self.documents = []
                
            # Load metadata
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, 'r') as f:
                    self.metadata = json.load(f)
            else:
                self.metadata = {}
        else:
            # Create new FAISS index
            dimension = 384  # all-MiniLM-L6-v2 embedding dimension
            self.index = faiss.IndexFlatIP(dimension)
            self.documents = []
            self.metadata = {}
            
    def save_db(self):
        """Save vector database to disk"""
        faiss.write_index(self.index, self.vector_db_path)
        
        with open(self.documents_path, 'wb') as f:
            pickle.dump(self.documents, f)
            
        with open(self.metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
            
    def load_document(self, file_path):
        """Load document based on file extension"""
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext == '.pdf':
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            return '\n'.join([page.page_content for page in pages])
        elif file_ext == '.txt':
            loader = TextLoader(file_path)
            doc = loader.load()[0]
            return doc.page_content
        elif file_ext == '.docx':
            doc = Document(file_path)
            return '\n'.join([paragraph.text for paragraph in doc.paragraphs])
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
            
    def add_document(self, file_path, filename):
        """Add document to vector store"""
        try:
            # Load document content
            content = self.load_document(file_path)
            
            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )
            chunks = text_splitter.split_text(content)
            
            # Generate embeddings
            embeddings = self.encoder.encode(chunks)
            embeddings = np.array(embeddings).astype('float32')
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Add to FAISS index
            start_idx = len(self.documents)
            self.index.add(embeddings)
            
            # Store documents and metadata
            for i, chunk in enumerate(chunks):
                self.documents.append({
                    'content': chunk,
                    'filename': filename,
                    'chunk_id': start_idx + i
                })
                
            self.metadata[filename] = {
                'chunks_count': len(chunks),
                'file_path': file_path
            }
            
            # Save to disk
            self.save_db()
            
            return True, f"Added {len(chunks)} chunks from {filename}"
            
        except Exception as e:
            return False, str(e)
            
    def search(self, query, top_k=5):
        """Search for similar documents"""
        if self.index.ntotal == 0:
            return []
            
        # Generate query embedding
        query_embedding = self.encoder.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        # Return results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                results.append({
                    'content': self.documents[idx]['content'],
                    'filename': self.documents[idx]['filename'],
                    'score': float(score)
                })
                
        return results
        
    def delete_document(self, filename):
        """Delete document from vector store"""
        try:
            if filename not in self.metadata:
                return False, f"Document {filename} not found"
                
            # Remove from documents list
            self.documents = [doc for doc in self.documents if doc['filename'] != filename]
            
            # Remove from metadata
            del self.metadata[filename]
            
            # Rebuild FAISS index (simple approach)
            if self.documents:
                all_texts = [doc['content'] for doc in self.documents]
                embeddings = self.encoder.encode(all_texts)
                embeddings = np.array(embeddings).astype('float32')
                faiss.normalize_L2(embeddings)
                
                dimension = embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dimension)
                self.index.add(embeddings)
            else:
                # Empty index
                dimension = 384
                self.index = faiss.IndexFlatIP(dimension)
                
            # Save to disk
            self.save_db()
            
            return True, f"Deleted {filename}"
            
        except Exception as e:
            return False, str(e)
            
    def list_documents(self):
        """List all documents in the vector store"""
        return list(self.metadata.keys())
