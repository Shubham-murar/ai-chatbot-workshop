from typing import List, Dict, Any

class MemoryManager:
    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.conversation_history = []
    
    def add_interaction(self, user_input: str, assistant_response: str):
        """Add an interaction to memory"""
        interaction = {
            "user": user_input,
            "assistant": assistant_response,
            "timestamp": self.get_current_timestamp()
        }
        
        self.conversation_history.append(interaction)
        
        # Keep only last N interactions
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def get_history(self, last_n: int = None) -> List[Dict]:
        """Get conversation history"""
        if last_n:
            return self.conversation_history[-last_n:]
        return self.conversation_history
    
    def get_formatted_history(self) -> str:
        """Get formatted conversation history as string"""
        if not self.conversation_history:
            return "No conversation history."
        
        formatted = ""
        for i, interaction in enumerate(self.conversation_history, 1):
            formatted += f"Interaction {i}:\n"
            formatted += f"  User: {interaction['user']}\n"
            formatted += f"  Assistant: {interaction['assistant']}\n\n"
        
        return formatted
    
    def clear(self):
        """Clear conversation history"""
        self.conversation_history = []
        print("✅ Conversation memory cleared")
    
    def get_current_timestamp(self):
        """Get current timestamp (simplified)"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics"""
        return {
            "total_interactions": len(self.conversation_history),
            "max_capacity": self.max_history,
            "memory_usage_percent": (len(self.conversation_history) / self.max_history) * 100
        }