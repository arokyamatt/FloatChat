"""
Advanced Vector Search and Query Processing for FloatChat
Handles complex oceanographic queries and spatial/temporal filtering
"""

import chromadb
from chromadb.config import Settings
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import re
from geopy.distance import geodesic

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedArgoSearch:
    """Advanced search capabilities for ARGO oceanographic data"""
    
    def __init__(self, db_path: str = "chroma_db"):
        self.db_path = Path(db_path)
        
        # Initialize ChromaDB with new configuration
        settings = Settings(
            persist_directory=str(self.db_path),
            anonymized_telemetry=False
        )
        self.client = chromadb.PersistentClient(settings=settings)
        
        # Load collections safely
        try:
            self.profiles_collection = self.client.get_collection("argo_profiles")
        except Exception:
            self.profiles_collection = None
        try:
            self.metadata_collection = self.client.get_collection("argo_metadata")
        except Exception:
            self.metadata_collection = None
        
        # Initialize sentence transformer
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
    
    def parse_location_query(self, query: str) -> Optional[Dict[str, Any]]:
        """Parse location-based queries"""
        location_patterns = {
            'equator': {'lat_range': (-5, 5), 'description': 'equatorial region'},
            'arabian sea': {'lat_range': (10, 25), 'lon_range': (50, 80), 'description': 'Arabian Sea'},
            'indian ocean': {'lat_range': (-40, 30), 'lon_range': (20, 120), 'description': 'Indian Ocean'},
            'pacific': {'lat_range': (-60, 60), 'lon_range': (120, -60), 'description': 'Pacific Ocean'},
            'atlantic': {'lat_range': (-60, 60), 'lon_range': (-80, 20), 'description': 'Atlantic Ocean'},
            'mediterranean': {'lat_range': (30, 46), 'lon_range': (-6, 36), 'description': 'Mediterranean Sea'},
            'north': {'lat_range': (0, 90), 'description': 'Northern Hemisphere'},
            'south': {'lat_range': (-90, 0), 'description': 'Southern Hemisphere'},
            'tropical': {'lat_range': (-23.5, 23.5), 'description': 'Tropical region'},
            'subtropical': {'lat_range': (23.5, 35), 'description': 'Subtropical region'},
        }
        
        query_lower = query.lower()
        for location, bounds in location_patterns.items():
            if location in query_lower:
                return bounds
        
        # Try to extract coordinates
        coord_pattern = r'(-?\d+\.?\d*)[°\s]*([NS])?[,\s]+(-?\d+\.?\d*)[°\s]*([EW])?'
        match = re.search(coord_pattern, query)
        if match:
            lat = float(match.group(1))
            if match.group(2) == 'S':
                lat = -lat
            lon = float(match.group(3))
            if match.group(4) == 'W':
                lon = -lon
            
            return {
                'center': (lat, lon),
                'radius_km': 100,  # Default radius
                'description': f'near {lat}°, {lon}°'
            }
        
        return None
    
    def parse_temporal_query(self, query: str) -> Optional[Dict[str, Any]]:
        """Parse time-based queries"""
        query_lower = query.lower()
        now = datetime.now()
        
        # Month patterns
        months = {
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12
        }
        
        for month_name, month_num in months.items():
            if month_name in query_lower:
                # Extract year if present
                year_match = re.search(r'\b(20\d{2})\b', query)
                year = int(year_match.group(1)) if year_match else now.year
                
                return {
                    'start_date': datetime(year, month_num, 1),
                    'end_date': datetime(year, month_num + 1, 1) if month_num < 12 else datetime(year + 1, 1, 1),
                    'description': f'{month_name} {year}'
                }
        
        # Relative time patterns
        if 'last 6 months' in query_lower:
            return {
                'start_date': now - timedelta(days=180),
                'end_date': now,
                'description': 'last 6 months'
            }
        elif 'last year' in query_lower:
            return {
                'start_date': now - timedelta(days=365),
                'end_date': now,
                'description': 'last year'
            }
        elif 'last month' in query_lower:
            return {
                'start_date': now - timedelta(days=30),
                'end_date': now,
                'description': 'last month'
            }
        
        return None
    
    def parse_parameter_query(self, query: str) -> List[str]:
        """Parse oceanographic parameter queries"""
        parameter_mapping = {
            'temperature': ['temperature', 'temp'],
            'salinity': ['salinity', 'psal', 'salt'],
            'pressure': ['pressure', 'pres', 'depth'],
            'bgc': ['bgc', 'biochemical', 'bio-geo-chemical', 'oxygen', 'chlorophyll', 'nitrate'],
            'density': ['density', 'sigma'],
            'conductivity': ['conductivity', 'cond']
        }
        
        query_lower = query.lower()
        requested_params = []
        
        for param, keywords in parameter_mapping.items():
            if any(keyword in query_lower for keyword in keywords):
                requested_params.append(param)
        
        return requested_params if requested_params else ['temperature', 'salinity', 'pressure']
    
    def filter_by_location(self, results: Dict[str, Any], location_filter: Dict[str, Any]) -> Dict[str, Any]:
        """Filter results by location criteria"""
        if not results.get('metadatas'):
            return results
        
        filtered_indices = []
        
        for i, metadata in enumerate(results['metadatas'][0]):
            lat = metadata.get('latitude')
            lon = metadata.get('longitude')
            
            if lat is None or lon is None:
                continue
            
            # Check bounds
            if 'lat_range' in location_filter:
                lat_min, lat_max = location_filter['lat_range']
                if not (lat_min <= lat <= lat_max):
                    continue
            
            if 'lon_range' in location_filter:
                lon_min, lon_max = location_filter['lon_range']
                if lon_max < lon_min:  # Crosses 180° meridian
                    if not (lon >= lon_min or lon <= lon_max):
                        continue
                else:
                    if not (lon_min <= lon <= lon_max):
                        continue
            
            # Check radius
            if 'center' in location_filter:
                center_lat, center_lon = location_filter['center']
                distance = geodesic((lat, lon), (center_lat, center_lon)).kilometers
                if distance > location_filter.get('radius_km', 100):
                    continue
            
            filtered_indices.append(i)
        
        # Filter all result arrays
        filtered_results = {}
        for key, values in results.items():
            if isinstance(values, list) and len(values) > 0:
                if isinstance(values[0], list):
                    filtered_results[key] = [[values[0][i] for i in filtered_indices]]
                else:
                    filtered_results[key] = [values[0][i] for i in filtered_indices]
            else:
                filtered_results[key] = values
        
        return filtered_results
    
    def filter_by_time(self, results: Dict[str, Any], time_filter: Dict[str, Any]) -> Dict[str, Any]:
        """Filter results by temporal criteria"""
        if not results.get('metadatas'):
            return results
        
        filtered_indices = []
        start_date = time_filter.get('start_date')
        end_date = time_filter.get('end_date')
        
        for i, metadata in enumerate(results['metadatas'][0]):
            date_str = metadata.get('date')
            if not date_str:
                continue
            
            try:
                # Parse date string
                if 'T' in date_str:
                    date = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
                else:
                    date = datetime.strptime(date_str, '%Y-%m-%d')
                
                # Check date range
                if start_date and date < start_date:
                    continue
                if end_date and date > end_date:
                    continue
                
                filtered_indices.append(i)
                
            except Exception as e:
                logger.warning(f"Could not parse date {date_str}: {e}")
                continue
        
        # Filter all result arrays
        filtered_results = {}
        for key, values in results.items():
            if isinstance(values, list) and len(values) > 0:
                if isinstance(values[0], list):
                    filtered_results[key] = [[values[0][i] for i in filtered_indices]]
                else:
                    filtered_results[key] = [values[0][i] for i in filtered_indices]
            else:
                filtered_results[key] = values
        
        return filtered_results
    
    def smart_search(self, query: str, n_results: int = 20) -> Dict[str, Any]:
        """Perform intelligent search with automatic filtering"""
        logger.info(f"Processing query: {query}")
        
        # Parse query components
        location_filter = self.parse_location_query(query)
        time_filter = self.parse_temporal_query(query)
        parameters = self.parse_parameter_query(query)
        
        # Enhance query for better semantic search
        enhanced_query = query
        if location_filter:
            enhanced_query += f" {location_filter.get('description', '')}"
        if time_filter:
            enhanced_query += f" {time_filter.get('description', '')}"
        if parameters:
            enhanced_query += f" {' '.join(parameters)}"
        
        logger.info(f"Enhanced query: {enhanced_query}")
        
        # Perform vector search using explicit embeddings with robust fallback
        try:
            if self.profiles_collection is None:
                raise ValueError("Chroma collection 'argo_profiles' not available")
            embedding = self.model.encode(enhanced_query).tolist()
            results = self.profiles_collection.query(
                query_embeddings=[embedding],
                n_results=n_results * 2
            )
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            results = {"ids": [[]], "documents": [[]], "metadatas": [[]], "embeddings": [[]]}
        
        # Apply filters
        if location_filter:
            results = self.filter_by_location(results, location_filter)
            logger.info(f"After location filtering: {len(results.get('documents', [[]])[0])} results")
            
            # If no results after location filtering, try broader search
            if len(results.get('documents', [[]])[0]) == 0:
                logger.info("No results after location filtering, trying broader search...")
                # Try without location filter but with enhanced query
                try:
                    embedding = self.model.encode(enhanced_query).tolist()
                    results = self.profiles_collection.query(
                        query_embeddings=[embedding],
                        n_results=n_results * 2
                    )
                except Exception as e:
                    logger.error(f"Fallback vector search failed: {e}")
                    results = {"ids": [[]], "documents": [[]], "metadatas": [[]], "embeddings": [[]]}
                # Apply only time filter if available
                if time_filter:
                    results = self.filter_by_time(results, time_filter)
                    logger.info(f"After fallback time filtering: {len(results.get('documents', [[]])[0])} results")
        
        if time_filter and not location_filter:
            results = self.filter_by_time(results, time_filter)
            logger.info(f"After time filtering: {len(results.get('documents', [[]])[0])} results")
        
        # Limit to requested number of results
        if results.get('documents') and len(results['documents'][0]) > n_results:
            for key in results:
                if isinstance(results[key], list) and len(results[key]) > 0:
                    if isinstance(results[key][0], list):
                        results[key] = [results[key][0][:n_results]]
                    else:
                        results[key] = results[key][:n_results]
        
        # Add query context
        results['query_info'] = {
            'original_query': query,
            'enhanced_query': enhanced_query,
            'location_filter': location_filter,
            'time_filter': time_filter,
            'parameters': parameters
        }
        
        return results
    
    def get_profile_statistics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate statistics from search results"""
        if not results.get('metadatas'):
            return {}
        
        metadatas = results['metadatas'][0]
        stats = {
            'total_profiles': len(metadatas),
            'date_range': {'start': None, 'end': None},
            'location_bounds': {'lat_min': None, 'lat_max': None, 'lon_min': None, 'lon_max': None},
            'parameter_ranges': {}
        }
        
        dates = []
        lats = []
        lons = []
        temps = []
        sals = []
        pres = []
        
        for metadata in metadatas:
            # Collect dates
            if metadata.get('date'):
                try:
                    date = datetime.fromisoformat(metadata['date'].replace('Z', '+00:00'))
                    dates.append(date)
                except:
                    pass
            
            # Collect locations
            if metadata.get('latitude') is not None:
                lats.append(metadata['latitude'])
            if metadata.get('longitude') is not None:
                lons.append(metadata['longitude'])
            
            # Collect parameters
            if metadata.get('temperature') is not None:
                temps.append(metadata['temperature'])
            if metadata.get('salinity') is not None:
                sals.append(metadata['salinity'])
            if metadata.get('pressure') is not None:
                pres.append(metadata['pressure'])
        
        # Calculate statistics
        if dates:
            stats['date_range'] = {
                'start': min(dates).isoformat(),
                'end': max(dates).isoformat()
            }
        
        if lats:
            stats['location_bounds']['lat_min'] = min(lats)
            stats['location_bounds']['lat_max'] = max(lats)
        
        if lons:
            stats['location_bounds']['lon_min'] = min(lons)
            stats['location_bounds']['lon_max'] = max(lons)
        
        if temps:
            stats['parameter_ranges']['temperature'] = {
                'min': min(temps), 'max': max(temps), 'mean': np.mean(temps)
            }
        
        if sals:
            stats['parameter_ranges']['salinity'] = {
                'min': min(sals), 'max': max(sals), 'mean': np.mean(sals)
            }
        
        if pres:
            stats['parameter_ranges']['pressure'] = {
                'min': min(pres), 'max': max(pres), 'mean': np.mean(pres)
            }
        
        return stats

def main():
    """Test advanced search functionality"""
    search_engine = AdvancedArgoSearch()
    
    # Test queries
    test_queries = [
        "Show me salinity profiles near the equator in March 2023",
        "Temperature data in the Arabian Sea for the last 6 months",
        "BGC parameters in the Indian Ocean",
        "What are the nearest ARGO floats to 20°N, 65°E?"
    ]
    
    for query in test_queries:
        print(f"\n=== Testing Query: {query} ===")
        results = search_engine.smart_search(query, n_results=10)
        stats = search_engine.get_profile_statistics(results)
        
        print(f"Found {stats.get('total_profiles', 0)} profiles")
        if stats.get('date_range', {}).get('start'):
            print(f"Date range: {stats['date_range']['start']} to {stats['date_range']['end']}")
        if stats.get('parameter_ranges'):
            for param, ranges in stats['parameter_ranges'].items():
                print(f"{param.title()}: {ranges['min']:.2f} to {ranges['max']:.2f} (avg: {ranges['mean']:.2f})")

if __name__ == "__main__":
    main()
