import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
import os

class DocumentProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks"""
        if not text or not text.strip():
            return []
        
        chunks = self.text_splitter.split_text(text)
        return chunks
    
    def process_pdf(self, pdf_path: str) -> List[str]:
        """Complete PDF processing pipeline"""
        print(f"📖 Processing PDF: {pdf_path}")
        
        # Extract text
        text = self.extract_text_from_pdf(pdf_path)
        
        if not text or not text.strip():
            raise ValueError("No text could be extracted from the PDF")
        
        print(f"📝 Extracted {len(text)} characters")
        
        # Chunk text
        chunks = self.chunk_text(text)
        
        print(f"✂️ Created {len(chunks)} chunks")
        
        # Display sample chunks
        if chunks:
            print("\n🔍 Sample chunks:")
            for i, chunk in enumerate(chunks[:2]):
                print(f"\nChunk {i+1} ({len(chunk)} chars):")
                print(chunk[:150] + "...")
        
        return chunks
    
    