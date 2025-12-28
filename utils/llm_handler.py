from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from typing import List, Dict, Any
import os

class LLMHandler:
    def __init__(self, temperature: float = 0.7, model_name: str = "llama-3.1-8b-instant"):
        self.temperature = temperature
        self.model_name = model_name
        self.llm = None
        self.initialize_llm()
    
    def initialize_llm(self):
        """Initialize the LLM with Groq"""
        try:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not found in environment variables")
            
            self.llm = ChatGroq(
                temperature=self.temperature,
                model_name=self.model_name,
                groq_api_key=api_key
            )
            print(f"✅ LLM initialized with model: {self.model_name}")
        except Exception as e:
            print(f"❌ Error initializing LLM: {e}")
            self.llm = None
    
    def generate_response(self, prompt: str, context: List[str], chat_history: List[Dict] = None) -> str:
        """Generate response using LLM with context and history"""
        if not self.llm:
            return "LLM not initialized. Please check your API key."
        
        try:
            # System prompt
            system_prompt = """You are an AI assistant with access to specific knowledge from documents.
            Your task is to answer questions based on the provided context and conversation history.
            
            Guidelines:
            1. Answer clearly and concisely
            2. Base your answers on the provided context when available
            3. If the context doesn't contain relevant information, say so politely
            4. Maintain a helpful and conversational tone
            5. Reference specific parts of the context when appropriate
            6. If asked about the document, summarize key points"""
            
            # Format context
            context_text = "\n\n".join([f"[Context {i+1}] {ctx}" for i, ctx in enumerate(context)])
            
            # Format chat history
            history_text = ""
            if chat_history:
                for interaction in chat_history[-3:]:  # Last 3 interactions
                    history_text += f"User: {interaction.get('user', '')}\n"
                    history_text += f"Assistant: {interaction.get('assistant', '')}\n\n"
            
            # Create prompt
            full_prompt = f"""Previous Conversation:
{history_text if history_text else "No previous conversation."}

Knowledge Context:
{context_text}

Current Question: {prompt}

Please provide a helpful answer based on the context above:"""
            
            # Generate response
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=full_prompt)
            ]
            
            response = self.llm.invoke(messages)
            return response.content
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
        

        