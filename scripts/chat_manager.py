"""
Advanced Chat Manager for FloatChat
Handles conversation context, memory, and intelligent responses
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ChatMessage:
    """Represents a chat message"""
    id: str
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: datetime
    data_context: Optional[Dict[str, Any]] = None
    query_results: Optional[Dict[str, Any]] = None
    visualizations: Optional[List[str]] = None
    follow_up_suggestions: Optional[List[str]] = None

@dataclass
class ChatSession:
    """Represents a chat session"""
    id: str
    title: str
    created_at: datetime
    last_updated: datetime
    messages: List[ChatMessage]
    context_summary: str = ""
    total_queries: int = 0

class ChatMemoryManager:
    """Manages chat memory and context"""
    
    def __init__(self, memory_dir: str = "data/chat_memory"):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.current_session: Optional[ChatSession] = None
        self.max_context_messages = 10  # Keep last 10 messages for context
    
    def create_new_session(self, title: str = None) -> ChatSession:
        """Create a new chat session"""
        session_id = str(uuid.uuid4())
        if not title:
            title = f"Chat Session {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        session = ChatSession(
            id=session_id,
            title=title,
            created_at=datetime.now(),
            last_updated=datetime.now(),
            messages=[]
        )
        
        self.current_session = session
        self.save_session(session)
        return session
    
    def add_message(self, role: str, content: str, **kwargs) -> ChatMessage:
        """Add a message to the current session"""
        if not self.current_session:
            self.create_new_session()
        
        message = ChatMessage(
            id=str(uuid.uuid4()),
            role=role,
            content=content,
            timestamp=datetime.now(),
            **kwargs
        )
        
        self.current_session.messages.append(message)
        self.current_session.last_updated = datetime.now()
        self.current_session.total_queries += 1 if role == 'user' else 0
        
        # Update context summary
        self.update_context_summary()
        
        # Save session
        self.save_session(self.current_session)
        
        return message
    
    def update_context_summary(self):
        """Update the context summary based on recent messages"""
        if not self.current_session or not self.current_session.messages:
            return
        
        recent_messages = self.current_session.messages[-self.max_context_messages:]
        
        # Extract key topics and data requests
        topics = set()
        data_requests = []
        
        for message in recent_messages:
            if message.role == 'user':
                # Simple keyword extraction
                content_lower = message.content.lower()
                
                # Oceanographic terms
                if any(term in content_lower for term in ['temperature', 'temp']):
                    topics.add('temperature')
                if any(term in content_lower for term in ['salinity', 'salt']):
                    topics.add('salinity')
                if any(term in content_lower for term in ['pressure', 'depth']):
                    topics.add('pressure/depth')
                
                # Geographic terms
                if any(term in content_lower for term in ['equator', 'tropical']):
                    topics.add('equatorial_regions')
                if any(term in content_lower for term in ['arabian sea', 'indian ocean']):
                    topics.add('indian_ocean')
                if any(term in content_lower for term in ['atlantic', 'pacific']):
                    topics.add('major_oceans')
                
                # Analysis types
                if any(term in content_lower for term in ['compare', 'comparison']):
                    topics.add('comparative_analysis')
                if any(term in content_lower for term in ['trend', 'time series']):
                    topics.add('temporal_analysis')
                
                data_requests.append(message.content[:100])  # First 100 chars
        
        # Create summary
        summary_parts = []
        if topics:
            summary_parts.append(f"Topics discussed: {', '.join(topics)}")
        if data_requests:
            summary_parts.append(f"Recent queries: {len(data_requests)} data requests")
        
        self.current_session.context_summary = ". ".join(summary_parts)
    
    def get_conversation_context(self, n_messages: int = 5) -> str:
        """Get conversation context for LLM"""
        if not self.current_session or not self.current_session.messages:
            return ""
        
        recent_messages = self.current_session.messages[-n_messages:]
        context_parts = []
        
        for message in recent_messages:
            role_prefix = "User" if message.role == 'user' else "Assistant"
            context_parts.append(f"{role_prefix}: {message.content}")
            
            # Add data context if available
            if message.data_context:
                data_summary = message.data_context.get('summary', '')
                if data_summary:
                    context_parts.append(f"Data found: {data_summary}")
        
        return "\n".join(context_parts)
    
    def save_session(self, session: ChatSession):
        """Save session to disk"""
        session_file = self.memory_dir / f"session_{session.id}.json"
        
        # Convert to serializable format
        session_data = {
            'id': session.id,
            'title': session.title,
            'created_at': session.created_at.isoformat(),
            'last_updated': session.last_updated.isoformat(),
            'context_summary': session.context_summary,
            'total_queries': session.total_queries,
            'messages': []
        }
        
        for message in session.messages:
            message_data = {
                'id': message.id,
                'role': message.role,
                'content': message.content,
                'timestamp': message.timestamp.isoformat(),
                'data_context': message.data_context,
                'query_results': message.query_results,
                'visualizations': message.visualizations,
                'follow_up_suggestions': message.follow_up_suggestions
            }
            session_data['messages'].append(message_data)
        
        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2, default=str)
    
    def load_session(self, session_id: str) -> Optional[ChatSession]:
        """Load session from disk"""
        session_file = self.memory_dir / f"session_{session_id}.json"
        
        if not session_file.exists():
            return None
        
        try:
            with open(session_file, 'r') as f:
                session_data = json.load(f)
            
            # Convert back to objects
            messages = []
            for msg_data in session_data.get('messages', []):
                message = ChatMessage(
                    id=msg_data['id'],
                    role=msg_data['role'],
                    content=msg_data['content'],
                    timestamp=datetime.fromisoformat(msg_data['timestamp']),
                    data_context=msg_data.get('data_context'),
                    query_results=msg_data.get('query_results'),
                    visualizations=msg_data.get('visualizations'),
                    follow_up_suggestions=msg_data.get('follow_up_suggestions')
                )
                messages.append(message)
            
            session = ChatSession(
                id=session_data['id'],
                title=session_data['title'],
                created_at=datetime.fromisoformat(session_data['created_at']),
                last_updated=datetime.fromisoformat(session_data['last_updated']),
                messages=messages,
                context_summary=session_data.get('context_summary', ''),
                total_queries=session_data.get('total_queries', 0)
            )
            
            return session
            
        except Exception as e:
            logger.error(f"Error loading session {session_id}: {e}")
            return None
    
    def list_sessions(self) -> List[Dict[str, Any]]:
        """List all available sessions"""
        sessions = []
        
        for session_file in self.memory_dir.glob("session_*.json"):
            try:
                with open(session_file, 'r') as f:
                    session_data = json.load(f)
                
                sessions.append({
                    'id': session_data['id'],
                    'title': session_data['title'],
                    'created_at': session_data['created_at'],
                    'last_updated': session_data['last_updated'],
                    'total_queries': session_data.get('total_queries', 0),
                    'message_count': len(session_data.get('messages', []))
                })
                
            except Exception as e:
                logger.error(f"Error reading session file {session_file}: {e}")
        
        # Sort by last updated
        sessions.sort(key=lambda x: x['last_updated'], reverse=True)
        return sessions

class IntelligentChatInterface:
    """Intelligent chat interface with context awareness"""
    
    def __init__(self, rag_pipeline, search_engine, query_processor):
        self.rag_pipeline = rag_pipeline
        self.search_engine = search_engine
        self.query_processor = query_processor
        self.memory_manager = ChatMemoryManager()
        
        # Initialize with a default session
        self.memory_manager.create_new_session("Default Session")
    
    def process_user_message(self, user_input: str) -> Dict[str, Any]:
        """Process user message and generate intelligent response"""
        try:
            # Add user message to memory
            user_message = self.memory_manager.add_message('user', user_input)
            
            # Get conversation context
            conversation_context = self.memory_manager.get_conversation_context()
            
            # Analyze query
            query_analysis = self.query_processor.generate_analysis_plan(user_input)
            
            # Enhanced query with context
            enhanced_query = user_input
            if conversation_context:
                enhanced_query = f"Context: {conversation_context}\n\nCurrent query: {user_input}"
            
            # Process with RAG pipeline
            if self.rag_pipeline:
                result = self.rag_pipeline.process_query(enhanced_query)
                response = result.get('response', 'I could not process your query.')
                data_found = result.get('data_found', 0)
                statistics = result.get('statistics', {})
                query_info = result.get('query_info', {})
            else:
                # Fallback without RAG
                search_results = self.search_engine.smart_search(user_input)
                stats = self.search_engine.get_profile_statistics(search_results)
                
                response = self._generate_fallback_response(user_input, search_results, stats)
                data_found = len(search_results.get('documents', [[]])[0])
                statistics = stats
                query_info = search_results.get('query_info', {})
            
            # Generate follow-up suggestions
            follow_ups = self._generate_contextual_suggestions(user_input, query_analysis, statistics)
            
            # Generate visualization suggestions
            viz_suggestions = self._suggest_visualizations(query_analysis, statistics)
            
            # Prepare data context
            data_context = {
                'data_found': data_found,
                'statistics': statistics,
                'query_info': query_info,
                'analysis_plan': query_analysis,
                'summary': f"Found {data_found} relevant data points"
            }
            
            # Add assistant message to memory
            assistant_message = self.memory_manager.add_message(
                'assistant',
                response,
                data_context=data_context,
                query_results=statistics,
                visualizations=viz_suggestions,
                follow_up_suggestions=follow_ups
            )
            
            return {
                'response': response,
                'data_found': data_found,
                'statistics': statistics,
                'follow_up_suggestions': follow_ups,
                'visualization_suggestions': viz_suggestions,
                'query_analysis': query_analysis,
                'conversation_id': self.memory_manager.current_session.id,
                'message_id': assistant_message.id
            }
            
        except Exception as e:
            logger.error(f"Error processing user message: {e}")
            
            # Add error message to memory
            error_response = f"I encountered an error while processing your query: {str(e)}"
            self.memory_manager.add_message('assistant', error_response)
            
            return {
                'response': error_response,
                'error': str(e),
                'data_found': 0,
                'follow_up_suggestions': ["Please try rephrasing your question", "Check system status"],
                'visualization_suggestions': []
            }
    
    def _generate_fallback_response(self, query: str, search_results: Dict[str, Any], stats: Dict[str, Any]) -> str:
        """Generate response when RAG pipeline is not available"""
        if not search_results.get('documents') or not search_results['documents'][0]:
            return f"I searched for data related to '{query}' but couldn't find any relevant oceanographic measurements. Please try a different query or check if data is available for your requested parameters."
        
        data_count = len(search_results['documents'][0])
        response_parts = [f"I found {data_count} relevant oceanographic measurements for your query about '{query}'."]
        
        # Add statistical information
        if stats.get('parameter_ranges'):
            response_parts.append("Here's what I found:")
            
            for param, ranges in stats['parameter_ranges'].items():
                if param == 'temperature':
                    response_parts.append(f"• Temperature ranges from {ranges['min']:.2f}°C to {ranges['max']:.2f}°C (average: {ranges['mean']:.2f}°C)")
                elif param == 'salinity':
                    response_parts.append(f"• Salinity ranges from {ranges['min']:.2f} to {ranges['max']:.2f} PSU (average: {ranges['mean']:.2f} PSU)")
                elif param == 'pressure':
                    response_parts.append(f"• Pressure ranges from {ranges['min']:.1f} to {ranges['max']:.1f} dbar (average: {ranges['mean']:.1f} dbar)")
        
        # Add geographic information
        location_bounds = stats.get('location_bounds', {})
        if all(location_bounds.get(k) is not None for k in ['lat_min', 'lat_max', 'lon_min', 'lon_max']):
            response_parts.append(f"• Geographic coverage: {location_bounds['lat_min']:.1f}°N to {location_bounds['lat_max']:.1f}°N, {location_bounds['lon_min']:.1f}°E to {location_bounds['lon_max']:.1f}°E")
        
        # Add temporal information
        date_range = stats.get('date_range', {})
        if date_range.get('start') and date_range.get('end'):
            response_parts.append(f"• Time period: {date_range['start'][:10]} to {date_range['end'][:10]}")
        
        return " ".join(response_parts)
    
    def _generate_contextual_suggestions(self, query: str, analysis: Dict[str, Any], stats: Dict[str, Any]) -> List[str]:
        """Generate contextual follow-up suggestions"""
        suggestions = []
        
        # Based on query classification
        query_types = analysis.get('classification', {}).get('query_types', [])
        
        if 'comparison' not in query_types:
            suggestions.append("Compare this data with other regions or time periods")
        
        if 'temporal_analysis' not in query_types:
            suggestions.append("Analyze temporal trends in this data")
        
        if 'spatial_analysis' not in query_types:
            suggestions.append("Explore spatial patterns and distributions")
        
        # Based on available parameters
        parameters = analysis.get('classification', {}).get('parameters', [])
        
        if 'temperature' in parameters and 'salinity' not in parameters:
            suggestions.append("Include salinity data for water mass analysis")
        
        if 'salinity' in parameters and 'temperature' not in parameters:
            suggestions.append("Add temperature data for T-S diagram analysis")
        
        # Based on data statistics
        if stats.get('total_profiles', 0) > 50:
            suggestions.append("Generate statistical summary and distribution plots")
        
        if stats.get('parameter_ranges', {}).get('pressure', {}).get('max', 0) > 1000:
            suggestions.append("Analyze deep water characteristics (>1000 dbar)")
        
        # Conversation context suggestions
        context_summary = self.memory_manager.current_session.context_summary
        if 'comparative_analysis' in context_summary:
            suggestions.append("Explore additional comparison metrics")
        
        if 'temporal_analysis' in context_summary:
            suggestions.append("Look at seasonal or interannual variations")
        
        return suggestions[:5]  # Limit to 5 suggestions
    
    def _suggest_visualizations(self, analysis: Dict[str, Any], stats: Dict[str, Any]) -> List[str]:
        """Suggest appropriate visualizations"""
        suggestions = []
        
        query_types = analysis.get('classification', {}).get('query_types', [])
        parameters = analysis.get('classification', {}).get('parameters', [])
        
        # Always suggest map if location data available
        if stats.get('location_bounds'):
            suggestions.append("Geographic map of measurement locations")
        
        # Parameter-specific visualizations
        if 'temperature' in parameters:
            suggestions.append("Temperature-depth profile plots")
        
        if 'temperature' in parameters and 'salinity' in parameters:
            suggestions.append("Temperature-Salinity (T-S) diagram")
        
        if 'pressure' in parameters:
            suggestions.append("Depth distribution histogram")
        
        # Analysis-specific visualizations
        if 'comparison' in query_types:
            suggestions.append("Side-by-side comparison plots")
            suggestions.append("Box plots for statistical comparison")
        
        if 'temporal_analysis' in query_types:
            suggestions.append("Time series plots")
            suggestions.append("Seasonal cycle analysis")
        
        if 'spatial_analysis' in query_types:
            suggestions.append("Contour maps and spatial distributions")
        
        if 'statistical_analysis' in query_types:
            suggestions.append("Histograms and distribution plots")
            suggestions.append("Correlation matrix heatmap")
        
        # Data volume specific
        if stats.get('total_profiles', 0) > 100:
            suggestions.append("3D scatter plot visualization")
            suggestions.append("Density plots and clustering analysis")
        
        return suggestions[:6]  # Limit to 6 suggestions
    
    def get_session_history(self) -> List[Dict[str, Any]]:
        """Get current session message history"""
        if not self.memory_manager.current_session:
            return []
        
        history = []
        for message in self.memory_manager.current_session.messages:
            history.append({
                'id': message.id,
                'role': message.role,
                'content': message.content,
                'timestamp': message.timestamp.isoformat(),
                'data_found': message.data_context.get('data_found', 0) if message.data_context else 0,
                'follow_up_suggestions': message.follow_up_suggestions or [],
                'visualization_suggestions': message.visualizations or []
            })
        
        return history
    
    def create_new_session(self, title: str = None) -> str:
        """Create a new chat session"""
        session = self.memory_manager.create_new_session(title)
        return session.id
    
    def load_session(self, session_id: str) -> bool:
        """Load an existing session"""
        session = self.memory_manager.load_session(session_id)
        if session:
            self.memory_manager.current_session = session
            return True
        return False
    
    def list_all_sessions(self) -> List[Dict[str, Any]]:
        """List all available chat sessions"""
        return self.memory_manager.list_sessions()

def main():
    """Test chat interface functionality"""
    # This would normally be initialized with actual components
    print("Chat interface components ready for integration with Streamlit")

if __name__ == "__main__":
    main()
