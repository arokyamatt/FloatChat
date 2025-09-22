"""
RAG Pipeline with Google Gemini for FloatChat
Handles natural language queries and generates responses using ARGO data
"""

import google.generativeai as genai
import os
import json
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime
import pandas as pd
from advanced_vector_search import AdvancedArgoSearch
from data_aggregator import ArgoDataAggregator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GeminiRAGPipeline:
    """RAG pipeline using Google Gemini for oceanographic data queries"""
    
    def __init__(self, api_key: Optional[str] = None, db_path: str = "chroma_db"):
        # Configure Gemini
        api_key = api_key or os.getenv('GOOGLE_API_KEY')
        if not api_key:
            # Use the provided API key directly
            api_key = "AIzaSyDOT4nPjKvbkdbnWvB6p_BjAWEWltzEuHM"
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Initialize search and aggregation components
        self.search_engine = AdvancedArgoSearch(db_path)
        self.aggregator = ArgoDataAggregator()
        
        # Load data summary for context
        self.data_context = self._load_data_context()
        
        # System prompt for oceanographic expertise
        self.system_prompt = self._create_system_prompt()
    
    def _load_data_context(self) -> str:
        """Load data summary for LLM context"""
        try:
            summary_file = Path("data/analysis/llm_summary.txt")
            if summary_file.exists():
                with open(summary_file, 'r') as f:
                    return f.read()
            else:
                # Generate summary if not exists
                return self.aggregator.create_summary_for_llm()
        except Exception as e:
            logger.warning(f"Could not load data context: {e}")
            return "ARGO oceanographic data is available for analysis."
    
    def _create_system_prompt(self) -> str:
        """Create system prompt for oceanographic expertise"""
        return f"""You are FloatChat, an AI assistant specialized in ARGO oceanographic data analysis and visualization. You have access to a comprehensive database of ARGO float measurements including temperature, salinity, and pressure profiles from around the world's oceans.

CURRENT DATA CONTEXT:
{self.data_context}

CAPABILITIES:
- Search and analyze oceanographic profiles by location, time, and parameters
- Provide statistical summaries and trends
- Explain oceanographic phenomena and data patterns
- Suggest data visualizations and comparisons
- Export data in various formats

RESPONSE GUIDELINES:
- Always provide specific, data-driven answers when possible
- Include relevant statistics and ranges from the search results
- Explain oceanographic concepts in accessible terms
- Suggest follow-up analyses or visualizations
- Be precise about data limitations and uncertainties
- Use scientific units (°C for temperature, PSU for salinity, dbar for pressure)

IMPORTANT: If the user asks about a specific region (like Arabian Sea, Mediterranean, etc.) and no data is found, you should:
1. Acknowledge that no data is available for that specific region
2. Suggest alternative regions where data IS available
3. Offer to analyze data from similar or nearby regions
4. Provide general oceanographic information about the requested region
5. Suggest related queries that can be answered with the available data

When users ask about oceanographic data, search the database first, then provide comprehensive analysis based on the retrieved results."""
    
    def search_and_contextualize(self, query: str, n_results: int = 15) -> Dict[str, Any]:
        """Search for relevant data and prepare context for LLM"""
        try:
            # Perform smart search
            try:
                search_results = self.search_engine.smart_search(query, n_results)
            except Exception as e:
                logger.warning(f"smart_search failed: {e}")
                search_results = {"ids": [[]], "documents": [[]], "metadatas": [[]]}
            # Get statistics
            try:
                stats = self.search_engine.get_profile_statistics(search_results)
            except Exception as e:
                logger.warning(f"get_profile_statistics failed: {e}")
                stats = {}
            # Build summary safely
            try:
                summary = self._create_context_summary(search_results, stats)
            except Exception as e:
                logger.warning(f"context summary build failed: {e}")
                summary = "No relevant oceanographic data found for this query."
            # Prepare context
            context = {
                'search_results': search_results,
                'statistics': stats,
                'query_info': search_results.get('query_info', {}),
                'context_summary': summary
            }
            return context
        except Exception as e:
            logger.warning(f"search_and_contextualize fallback used: {e}")
            return {
                'search_results': {},
                'statistics': {},
                'query_info': {},
                'context_summary': 'No data available due to an internal error.'
            }
    
    def _create_context_summary(self, search_results: Dict[str, Any], stats: Dict[str, Any]) -> str:
        """Create a summary of search results for LLM context"""
        if not search_results.get('documents') or not search_results['documents'][0]:
            return "No relevant oceanographic data found for this query."
        
        summary_parts = []
        
        # Basic counts
        total_profiles = stats.get('total_profiles', 0)
        summary_parts.append(f"Found {total_profiles} relevant oceanographic profiles.")
        
        # Temporal information
        date_range = stats.get('date_range', {})
        try:
            if date_range.get('start') and date_range.get('end'):
                start_txt = str(date_range['start'])
                end_txt = str(date_range['end'])
                summary_parts.append(f"Data spans from {start_txt[:10]} to {end_txt[:10]}.")
        except Exception:
            pass
        
        # Spatial information
        location_bounds = stats.get('location_bounds', {})
        if all(location_bounds.get(k) is not None for k in ['lat_min', 'lat_max', 'lon_min', 'lon_max']):
            try:
                summary_parts.append(
                    f"Geographic coverage: {float(location_bounds['lat_min']):.1f}°N to {float(location_bounds['lat_max']):.1f}°N, "
                    f"{float(location_bounds['lon_min']):.1f}°E to {float(location_bounds['lon_max']):.1f}°E."
                )
            except Exception:
                pass
        
        # Parameter ranges
        param_ranges = stats.get('parameter_ranges', {})
        for param, ranges in param_ranges.items():
            try:
                if param == 'temperature':
                    summary_parts.append(f"Temperature range: {ranges['min']:.2f}°C to {ranges['max']:.2f}°C (mean: {ranges['mean']:.2f}°C).")
                elif param == 'salinity':
                    summary_parts.append(f"Salinity range: {ranges['min']:.2f} to {ranges['max']:.2f} PSU (mean: {ranges['mean']:.2f} PSU).")
                elif param == 'pressure':
                    summary_parts.append(f"Pressure range: {ranges['min']:.1f} to {ranges['max']:.1f} dbar (mean: {ranges['mean']:.1f} dbar).")
            except Exception:
                continue
        
        # Sample data points (guard indexes)
        docs = search_results.get('documents', [[]])
        if isinstance(docs, list) and len(docs) > 0 and isinstance(docs[0], list) and len(docs[0]) > 0:
            sample_size = min(3, len(docs[0]))
            summary_parts.append(f"\nSample measurements:")
            for i in range(sample_size):
                try:
                    doc = str(docs[0][i])
                    summary_parts.append(f"- {doc}")
                except Exception:
                    continue
        
        return " ".join(summary_parts)
    
    def generate_response(self, query: str, context: Dict[str, Any]) -> str:
        """Generate response using Gemini with retrieved context"""
        try:
            # Prepare prompt with context
            context_text = context.get('context_summary', '')
            query_info = context.get('query_info', {})
            
            prompt = f"""User Query: {query}

Retrieved Data Context:
{context_text}

Query Analysis:
- Original query: {query_info.get('original_query', query)}
- Enhanced query: {query_info.get('enhanced_query', query)}
- Location filter: {query_info.get('location_filter', 'None')}
- Time filter: {query_info.get('time_filter', 'None')}
- Parameters: {query_info.get('parameters', 'All available')}

Please provide a comprehensive response based on the retrieved oceanographic data. Include specific statistics, explain any patterns or trends, and suggest potential follow-up analyses or visualizations that would be valuable."""
            
            # Generate response
            response = self.model.generate_content(prompt)
            # Guard missing text
            text = getattr(response, 'text', None)
            if not text:
                raise ValueError("Model returned empty response")
            return text
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            # Fallback: produce a stats-based deterministic response
            stats = context.get('statistics', {})
            lines = ["I encountered an issue generating an LLM response, but here is a summary of the data I found:"]
            total = stats.get('total_profiles', 0)
            if total:
                lines.append(f"- Profiles found: {total}")
            dr = stats.get('date_range', {})
            if dr.get('start') and dr.get('end'):
                lines.append(f"- Time span: {str(dr['start'])[:10]} to {str(dr['end'])[:10]}")
            pr = stats.get('parameter_ranges', {})
            for p, r in pr.items():
                try:
                    if p == 'temperature':
                        lines.append(f"- Temperature: {r['min']:.2f} to {r['max']:.2f} °C (mean {r['mean']:.2f})")
                    if p == 'salinity':
                        lines.append(f"- Salinity: {r['min']:.2f} to {r['max']:.2f} PSU (mean {r['mean']:.2f})")
                    if p == 'pressure':
                        lines.append(f"- Pressure: {r['min']:.1f} to {r['max']:.1f} dbar (mean {r['mean']:.1f})")
                except Exception:
                    continue
            lines.append("You can refine your question by specifying a region, time period, or parameter (temperature, salinity, pressure).")
            return "\n".join(lines)
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process a complete user query and return response with context"""
        logger.info(f"Processing query: {query}")
        
        try:
            # Search for relevant data
            context = self.search_and_contextualize(query)
        except Exception as e:
            logger.error(f"Error processing query during search: {e}")
            context = {
                'search_results': {},
                'statistics': {},
                'query_info': {},
                'context_summary': 'No data available due to an internal error.'
            }

        # Generate response (this function has its own fallback too)
        response = self.generate_response(query, context)

        # Compute data_found safely
        try:
            docs = context.get('search_results', {}).get('documents', [[]])
            data_found = len(docs[0]) if isinstance(docs, list) and len(docs) > 0 and isinstance(docs[0], list) else 0
        except Exception:
            data_found = 0

        # Prepare result
        result = {
            'query': query,
            'response': response,
            'data_found': data_found,
            'statistics': context.get('statistics', {}),
            'query_info': context.get('query_info', {}),
            'timestamp': datetime.now().isoformat()
        }

        return result
    
    def suggest_follow_up_queries(self, original_query: str, context: Dict[str, Any]) -> List[str]:
        """Suggest relevant follow-up queries based on the current context"""
        try:
            stats = context.get('statistics', {})
            query_info = context.get('query_info', {})
            
            suggestions = []
            
            # Location-based suggestions
            location_filter = query_info.get('location_filter')
            if location_filter:
                suggestions.append(f"Compare these results with data from other ocean regions")
                suggestions.append(f"Show seasonal variations in this region")
            else:
                suggestions.append(f"Focus this analysis on a specific ocean region")
            
            # Time-based suggestions
            time_filter = query_info.get('time_filter')
            if time_filter:
                suggestions.append(f"Compare with data from other time periods")
                suggestions.append(f"Show long-term trends for these parameters")
            else:
                suggestions.append(f"Analyze temporal trends in this data")
            
            # Parameter suggestions
            parameters = query_info.get('parameters', [])
            if 'temperature' in parameters and 'salinity' not in parameters:
                suggestions.append(f"Include salinity data for T-S diagram analysis")
            if 'salinity' in parameters and 'temperature' not in parameters:
                suggestions.append(f"Add temperature data for water mass analysis")
            
            # Depth analysis
            param_ranges = stats.get('parameter_ranges', {})
            if 'pressure' in param_ranges:
                pressure_range = param_ranges['pressure']
                if pressure_range['max'] > 1000:
                    suggestions.append(f"Analyze deep water characteristics (>1000 dbar)")
                suggestions.append(f"Create vertical profile plots for this data")
            
            # Statistical suggestions
            if stats.get('total_profiles', 0) > 10:
                suggestions.append(f"Generate statistical summary and distribution plots")
                suggestions.append(f"Identify outliers or unusual measurements")
            
            return suggestions[:5]  # Limit to 5 suggestions
            
        except Exception as e:
            logger.error(f"Error generating suggestions: {e}")
            return ["Explore data by different ocean regions", "Analyze seasonal patterns", "Compare different time periods"]
    
    def export_query_results(self, query_result: Dict[str, Any], format: str = 'json') -> str:
        """Export query results to file"""
        try:
            export_dir = Path("data/exports")
            export_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"query_result_{timestamp}.{format}"
            filepath = export_dir / filename
            
            if format == 'json':
                with open(filepath, 'w') as f:
                    json.dump(query_result, f, indent=2, default=str)
            elif format == 'txt':
                with open(filepath, 'w') as f:
                    f.write(f"Query: {query_result.get('query', '')}\n\n")
                    f.write(f"Response: {query_result.get('response', '')}\n\n")
                    f.write(f"Data Points Found: {query_result.get('data_found', 0)}\n\n")
                    f.write(f"Statistics: {json.dumps(query_result.get('statistics', {}), indent=2, default=str)}\n")
            
            logger.info(f"Query results exported to {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Error exporting results: {e}")
            return ""

def main():
    """Test the RAG pipeline"""
    # Initialize pipeline with direct API key
    try:
        rag = GeminiRAGPipeline(api_key="AIzaSyDOT4nPjKvbkdbnWvB6p_BjAWEWltzEuHM")
        
        # Test queries
        test_queries = [
            "Show me temperature profiles near the equator",
            "What are the salinity characteristics in the Arabian Sea?",
            "Find the deepest measurements in our dataset",
            "Compare temperature and salinity in tropical vs subtropical regions"
        ]
        
        for query in test_queries:
            print(f"\n{'='*60}")
            print(f"Query: {query}")
            print('='*60)
            
            result = rag.process_query(query)
            print(f"Response: {result['response']}")
            print(f"Data points found: {result.get('data_found', 0)}")
            
            # Generate suggestions
            context = rag.search_and_contextualize(query)
            suggestions = rag.suggest_follow_up_queries(query, context)
            print(f"\nSuggested follow-ups:")
            for i, suggestion in enumerate(suggestions, 1):
                print(f"{i}. {suggestion}")
    
    except Exception as e:
        print(f"Error: {e}")
        print("Please check the API key configuration")

if __name__ == "__main__":
    main()
