import streamlit as st
import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv
import sys

# Add utils to path
sys.path.append('utils')

from utils.document_processor import DocumentProcessor
from utils.vector_store import VectorStore
from utils.llm_handler import LLMHandler
from utils.memory_manager import MemoryManager

# Page configuration
st.set_page_config(
    page_title="AI Chatbot Workshop",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #E8F5E9;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 10px 0;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #2196F3;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #FFF3E0;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #FF9800;
        margin: 10px 0;
    }
    .stButton button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
        font-weight: bold;
    }
    .stButton button:hover {
        background-color: #1565C0;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
    }
    .chat-message.user {
        background-color: #E3F2FD;
    }
    .chat-message.assistant {
        background-color: #F5F5F5;
    }
    .chat-message .avatar {
        width: 20%;
    }
    .chat-message .message {
        width: 80%;
    }
</style>
""", unsafe_allow_html=True)

class ChatbotApp:
    def __init__(self):
        self.init_session_state()
        
    def init_session_state(self):
        """Initialize session state variables"""
        if 'messages' not in st.session_state:
            st.session_state.messages = []
        if 'vector_store' not in st.session_state:
            st.session_state.vector_store = None
        if 'llm_handler' not in st.session_state:
            st.session_state.llm_handler = None
        if 'memory' not in st.session_state:
            st.session_state.memory = None
        if 'document_processed' not in st.session_state:
            st.session_state.document_processed = False
        if 'uploaded_file' not in st.session_state:
            st.session_state.uploaded_file = None
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
    
    def setup_sidebar(self):
        """Create sidebar with configuration options"""
        with st.sidebar:
            st.image("https://hidevs.xyz/images/logo.png", width=200)
            st.markdown("## 🛠️ Configuration")
            
            # API Key Input
            api_key = st.text_input(
                "🔑 Groq API Key",
                type="password",
                value=os.getenv("GROQ_API_KEY", ""),
                help="Get your API key from https://console.groq.com"
            )
            
            if api_key:
                os.environ["GROQ_API_KEY"] = api_key
                st.success("API Key configured!")
            
            st.divider()
            st.markdown("### 📄 Document Upload")
            
            uploaded_file = st.file_uploader(
                "Choose a PDF file",
                type="pdf",
                help="Upload a PDF document to create knowledge base"
            )
            
            if uploaded_file is not None:
                st.session_state.uploaded_file = uploaded_file
                with st.expander("Document Preview", expanded=False):
                    st.info(f"📋 **Filename:** {uploaded_file.name}")
                    st.info(f"📊 **Size:** {uploaded_file.size / 1024:.2f} KB")
            
            st.divider()
            st.markdown("### ⚙️ Settings")
            
            chunk_size = st.slider(
                "Chunk Size",
                min_value=100,
                max_value=1000,
                value=500,
                step=50,
                help="Size of text chunks for processing"
            )
            
            chunk_overlap = st.slider(
                "Chunk Overlap",
                min_value=0,
                max_value=200,
                value=100,
                step=10,
                help="Overlap between chunks for context preservation"
            )
            
            temperature = st.slider(
                "AI Temperature",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.1,
                help="Higher values = more creative, Lower = more focused"
            )
            
            st.divider()
            
            # Process Document Button
            if st.button("🚀 Process Document", type="primary", use_container_width=True):
                if uploaded_file and api_key:
                    self.process_document(uploaded_file, chunk_size, chunk_overlap, temperature)
                else:
                    st.error("Please upload a document and enter your API key")
            
            # Clear Chat Button
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.messages = []
                st.session_state.chat_history = []
                if st.session_state.memory:
                    st.session_state.memory.clear()
                st.rerun()
            
            st.divider()
            st.markdown("### 📊 Statistics")
            
            if st.session_state.vector_store:
                stats = st.session_state.vector_store.get_stats()
                st.info(f"📚 **Documents:** {stats.get('documents', 0)}")
                st.info(f"🔗 **Chunks:** {stats.get('chunks', 0)}")
                st.info(f"💾 **Memory Usage:** {len(st.session_state.chat_history)} messages")
            
            st.divider()
            st.markdown("### 🔗 Resources")
            st.markdown("- [🌐 Hidevs Website](https://hidevs.xyz)")
            st.markdown("- [🎓 Hidevs Platform](https://app.hidevs.xyz)")
            st.markdown("- [📚 Workshop Materials](https://github.com/hidevs-ai)")
            st.markdown("- [🔑 Groq Console](https://console.groq.com)")
    
    def process_document(self, uploaded_file, chunk_size, chunk_overlap, temperature):
        """Process the uploaded PDF document"""
        with st.spinner("📖 Processing document..."):
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    temp_path = tmp_file.name
                
                # Initialize document processor
                processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                
                # Load and chunk document
                chunks = processor.process_pdf(temp_path)
                
                if not chunks:
                    st.error("❌ No text could be extracted from the PDF")
                    return
                
                # Initialize vector store
                vector_store = VectorStore()
                vector_store.initialize_store()
                
                # Add documents to vector store
                vector_store.add_documents(chunks)
                
                # Initialize LLM handler
                llm_handler = LLMHandler(temperature=temperature)
                
                # Initialize memory
                memory = MemoryManager()
                
                # Store in session state
                st.session_state.vector_store = vector_store
                st.session_state.llm_handler = llm_handler
                st.session_state.memory = memory
                st.session_state.document_processed = True
                
                # Clean up temp file
                os.unlink(temp_path)
                
                st.success(f"✅ Successfully processed {len(chunks)} chunks from the document!")
                
            except Exception as e:
                st.error(f"❌ Error processing document: {str(e)}")
    
    def display_chat_messages(self):
        """Display chat messages"""
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    
    def handle_user_input(self):
        """Handle user input and generate response"""
        if prompt := st.chat_input("Ask me anything about the document..."):
            # Add user message to chat
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Check if document is processed
            if not st.session_state.document_processed:
                with st.chat_message("assistant"):
                    st.warning("⚠️ Please upload and process a document first using the sidebar.")
                return
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("🤔 Thinking..."):
                    try:
                        # Retrieve relevant context
                        vector_store = st.session_state.vector_store
                        retrieved_context = vector_store.search(prompt, top_k=3)
                        
                        # Get chat history
                        memory = st.session_state.memory
                        chat_history = memory.get_history()
                        
                        # Generate response
                        llm_handler = st.session_state.llm_handler
                        response = llm_handler.generate_response(
                            prompt=prompt,
                            context=retrieved_context,
                            chat_history=chat_history
                        )
                        
                        # Display response
                        st.markdown(response)
                        
                        # Add to messages
                        st.session_state.messages.append({"role": "assistant", "content": response})
                        
                        # Update memory
                        memory.add_interaction(prompt, response)
                        st.session_state.chat_history.append({"user": prompt, "assistant": response})
                        
                        # Show context info
                        with st.expander("🔍 See context used"):
                            for i, context in enumerate(retrieved_context[:2], 1):
                                st.markdown(f"**Context {i}:**")
                                st.markdown(f"{context[:200]}...")
                        
                    except Exception as e:
                        error_msg = f"❌ Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    def show_document_info(self):
        """Show information about the processed document"""
        if st.session_state.document_processed:
            with st.expander("📄 Document Information", expanded=False):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Status", "✅ Processed")
                with col2:
                    vector_store = st.session_state.vector_store
                    stats = vector_store.get_stats()
                    st.metric("Chunks", stats.get('chunks', 0))
                with col3:
                    st.metric("Model", "Llama 3.1")
    
    def run(self):
        """Main application runner"""
        # Header
        st.markdown('<h1 class="main-header">🤖 AI Chatbot Workshop</h1>', unsafe_allow_html=True)
        st.markdown('<p style="text-align: center; color: #666; font-size: 1.2rem;">Build, Learn, Deploy - A Complete RAG System</p>', unsafe_allow_html=True)
        
        # Setup sidebar
        self.setup_sidebar()
        
        # Main content area
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Document info
            self.show_document_info()
            
            # Chat interface
            st.markdown("### 💬 Chat with Your Document")
            
            if not st.session_state.document_processed:
                st.info("👈 Upload a PDF document and click 'Process Document' to get started!")
            
            # Display chat messages
            self.display_chat_messages()
            
            # Handle user input
            self.handle_user_input()
        
        with col2:
            # Workshop info
            st.markdown("### 🎓 Workshop Info")
            st.markdown("""
            **Day 1:** Prompt Engineering
            **Day 2:** Data Loading
            **Day 3:** Embeddings & Vector DB
            **Day 4:** RAG Implementation
            **Day 5:** Memory & Evaluation
            **Day 6:** Deployment
            **Day 7:** Project Showcase
            """)
            
            # Quick actions
            st.markdown("### ⚡ Quick Actions")
            if st.button("🔄 Test Sample Query", use_container_width=True):
                if st.session_state.document_processed:
                    st.session_state.messages.append({
                        "role": "user", 
                        "content": "What is this document about?"
                    })
                    st.rerun()
            
            if st.button("📋 View System Status", use_container_width=True):
                st.info("System is ready! Process a document to start chatting.")
            
            # Features
            st.markdown("### ✨ Features")
            features = [
                "✅ PDF Document Processing",
                "✅ Intelligent Chunking",
                "✅ Vector Search",
                "✅ Conversation Memory",
                "✅ Context-Aware Responses",
                "✅ Real-time Chat"
            ]
            for feature in features:
                st.markdown(f"• {feature}")

def main():
    app = ChatbotApp()
    app.run()

if __name__ == "__main__":
    main()

    