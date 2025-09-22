"""
Advanced Query Processing for FloatChat
Handles complex oceanographic queries and data interpretation
"""

import re
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OceanographicQueryProcessor:
    """Process and interpret complex oceanographic queries"""
    
    def __init__(self):
        self.oceanographic_terms = self._load_oceanographic_vocabulary()
        self.unit_conversions = self._setup_unit_conversions()
        self.region_definitions = self._setup_region_definitions()
    
    def _load_oceanographic_vocabulary(self) -> Dict[str, List[str]]:
        """Load oceanographic terminology and synonyms"""
        return {
            'temperature': ['temperature', 'temp', 'thermal', 'heat', 'warming', 'cooling', 'sst', 'sea surface temperature'],
            'salinity': ['salinity', 'salt', 'psu', 'practical salinity unit', 'halocline', 'freshwater', 'saltwater'],
            'pressure': ['pressure', 'depth', 'deep', 'shallow', 'surface', 'bottom', 'dbar', 'decibar'],
            'density': ['density', 'sigma', 'buoyancy', 'stratification', 'mixed layer'],
            'water_masses': ['water mass', 'water type', 'aaiw', 'nadw', 'aabw', 'central water', 'intermediate water'],
            'currents': ['current', 'circulation', 'flow', 'transport', 'gyre', 'upwelling', 'downwelling'],
            'fronts': ['front', 'frontal', 'boundary', 'convergence', 'divergence'],
            'seasonal': ['seasonal', 'monthly', 'annual', 'winter', 'summer', 'spring', 'autumn', 'monsoon'],
            'climate': ['climate', 'enso', 'el nino', 'la nina', 'iod', 'indian ocean dipole', 'warming', 'change']
        }
    
    def _setup_unit_conversions(self) -> Dict[str, Dict[str, float]]:
        """Setup unit conversion factors"""
        return {
            'temperature': {
                'celsius': 1.0,
                'fahrenheit': lambda c: c * 9/5 + 32,
                'kelvin': lambda c: c + 273.15
            },
            'pressure': {
                'dbar': 1.0,
                'bar': 0.1,
                'psi': 1.45038,
                'meters': 1.02  # Approximate depth conversion
            },
            'salinity': {
                'psu': 1.0,
                'ppt': 1.0,  # Practical salinity units ≈ parts per thousand
                'percentage': 0.1
            }
        }
    
    def _setup_region_definitions(self) -> Dict[str, Dict[str, Any]]:
        """Define major oceanographic regions"""
        return {
            'equatorial_pacific': {
                'lat_range': (-10, 10),
                'lon_range': (120, -80),
                'description': 'Equatorial Pacific Ocean',
                'characteristics': ['ENSO variability', 'strong thermocline', 'upwelling']
            },
            'arabian_sea': {
                'lat_range': (10, 25),
                'lon_range': (50, 80),
                'description': 'Arabian Sea',
                'characteristics': ['monsoon influence', 'oxygen minimum zone', 'high salinity']
            },
            'bay_of_bengal': {
                'lat_range': (5, 22),
                'lon_range': (80, 100),
                'description': 'Bay of Bengal',
                'characteristics': ['low salinity', 'river discharge', 'cyclones']
            },
            'southern_ocean': {
                'lat_range': (-70, -40),
                'lon_range': (-180, 180),
                'description': 'Southern Ocean',
                'characteristics': ['circumpolar current', 'deep water formation', 'sea ice']
            },
            'north_atlantic': {
                'lat_range': (40, 70),
                'lon_range': (-80, 0),
                'description': 'North Atlantic Ocean',
                'characteristics': ['gulf stream', 'deep water formation', 'thermohaline circulation']
            }
        }
    
    def classify_query_type(self, query: str) -> Dict[str, Any]:
        """Classify the type of oceanographic query"""
        query_lower = query.lower()
        
        classification = {
            'query_types': [],
            'parameters': [],
            'analysis_type': 'descriptive',
            'complexity': 'simple',
            'requires_comparison': False,
            'requires_visualization': False
        }
        
        # Identify query types
        if any(word in query_lower for word in ['compare', 'versus', 'vs', 'difference', 'contrast']):
            classification['query_types'].append('comparison')
            classification['requires_comparison'] = True
            classification['complexity'] = 'complex'
        
        if any(word in query_lower for word in ['trend', 'change', 'over time', 'temporal', 'evolution']):
            classification['query_types'].append('temporal_analysis')
            classification['analysis_type'] = 'temporal'
        
        if any(word in query_lower for word in ['distribution', 'pattern', 'spatial', 'map', 'region']):
            classification['query_types'].append('spatial_analysis')
            classification['analysis_type'] = 'spatial'
        
        if any(word in query_lower for word in ['statistics', 'average', 'mean', 'median', 'std', 'correlation']):
            classification['query_types'].append('statistical_analysis')
            classification['analysis_type'] = 'statistical'
        
        if any(word in query_lower for word in ['plot', 'graph', 'chart', 'visualize', 'show']):
            classification['requires_visualization'] = True
        
        # Identify parameters
        for param, synonyms in self.oceanographic_terms.items():
            if any(synonym in query_lower for synonym in synonyms):
                classification['parameters'].append(param)
        
        # Determine complexity
        if len(classification['query_types']) > 1 or len(classification['parameters']) > 2:
            classification['complexity'] = 'complex'
        elif classification['requires_comparison'] or classification['requires_visualization']:
            classification['complexity'] = 'moderate'
        
        return classification
    
    def extract_constraints(self, query: str) -> Dict[str, Any]:
        """Extract spatial, temporal, and parameter constraints from query"""
        constraints = {
            'spatial': None,
            'temporal': None,
            'parameters': [],
            'thresholds': {},
            'quality_filters': []
        }
        
        query_lower = query.lower()
        
        # Extract spatial constraints
        for region, definition in self.region_definitions.items():
            if any(keyword in query_lower for keyword in region.split('_')):
                constraints['spatial'] = {
                    'region': region,
                    'definition': definition
                }
                break
        
        # Extract coordinate constraints
        coord_pattern = r'(-?\d+\.?\d*)[°\s]*([NS])?[,\s]+(-?\d+\.?\d*)[°\s]*([EW])?'
        coord_match = re.search(coord_pattern, query)
        if coord_match:
            lat = float(coord_match.group(1))
            if coord_match.group(2) == 'S':
                lat = -lat
            lon = float(coord_match.group(3))
            if coord_match.group(4) == 'W':
                lon = -lon
            
            constraints['spatial'] = {
                'type': 'point',
                'coordinates': (lat, lon),
                'radius_km': 100  # Default radius
            }
        
        # Extract temporal constraints
        # Year patterns
        year_pattern = r'\b(19|20)\d{2}\b'
        years = re.findall(year_pattern, query)
        if years:
            constraints['temporal'] = {
                'type': 'year',
                'years': [int(y + match) for y, match in years]
            }
        
        # Month patterns
        months = ['january', 'february', 'march', 'april', 'may', 'june',
                 'july', 'august', 'september', 'october', 'november', 'december']
        for i, month in enumerate(months, 1):
            if month in query_lower:
                constraints['temporal'] = {
                    'type': 'month',
                    'month': i,
                    'month_name': month
                }
                break
        
        # Season patterns
        seasons = {
            'winter': [12, 1, 2],
            'spring': [3, 4, 5],
            'summer': [6, 7, 8],
            'autumn': [9, 10, 11],
            'fall': [9, 10, 11]
        }
        for season, season_months in seasons.items():
            if season in query_lower:
                constraints['temporal'] = {
                    'type': 'season',
                    'season': season,
                    'months': season_months
                }
                break
        
        # Extract parameter constraints
        for param, synonyms in self.oceanographic_terms.items():
            if any(synonym in query_lower for synonym in synonyms):
                constraints['parameters'].append(param)
        
        # Extract threshold constraints
        threshold_patterns = [
            (r'temperature\s*[>]\s*(\d+\.?\d*)', 'temperature', 'min'),
            (r'temperature\s*[<]\s*(\d+\.?\d*)', 'temperature', 'max'),
            (r'salinity\s*[>]\s*(\d+\.?\d*)', 'salinity', 'min'),
            (r'salinity\s*[<]\s*(\d+\.?\d*)', 'salinity', 'max'),
            (r'depth\s*[>]\s*(\d+\.?\d*)', 'pressure', 'min'),
            (r'depth\s*[<]\s*(\d+\.?\d*)', 'pressure', 'max'),
        ]
        
        for pattern, param, constraint_type in threshold_patterns:
            match = re.search(pattern, query_lower)
            if match:
                value = float(match.group(1))
                if param not in constraints['thresholds']:
                    constraints['thresholds'][param] = {}
                constraints['thresholds'][param][constraint_type] = value
        
        return constraints
    
    def generate_analysis_plan(self, query: str) -> Dict[str, Any]:
        """Generate a comprehensive analysis plan for the query"""
        classification = self.classify_query_type(query)
        constraints = self.extract_constraints(query)
        
        plan = {
            'query': query,
            'classification': classification,
            'constraints': constraints,
            'analysis_steps': [],
            'visualization_suggestions': [],
            'expected_outputs': []
        }
        
        # Generate analysis steps based on classification
        if 'comparison' in classification['query_types']:
            plan['analysis_steps'].extend([
                'Identify comparison groups or regions',
                'Extract data for each group',
                'Calculate statistical differences',
                'Perform significance testing if applicable'
            ])
            plan['visualization_suggestions'].extend([
                'Side-by-side box plots',
                'Scatter plot comparison',
                'Difference maps'
            ])
        
        if 'temporal_analysis' in classification['query_types']:
            plan['analysis_steps'].extend([
                'Extract time series data',
                'Calculate temporal statistics',
                'Identify trends and patterns',
                'Analyze seasonal cycles'
            ])
            plan['visualization_suggestions'].extend([
                'Time series plots',
                'Seasonal cycle plots',
                'Trend analysis charts'
            ])
        
        if 'spatial_analysis' in classification['query_types']:
            plan['analysis_steps'].extend([
                'Extract spatial coordinates',
                'Calculate spatial statistics',
                'Identify spatial patterns',
                'Analyze regional differences'
            ])
            plan['visualization_suggestions'].extend([
                'Geographic maps',
                'Contour plots',
                'Spatial distribution histograms'
            ])
        
        if 'statistical_analysis' in classification['query_types']:
            plan['analysis_steps'].extend([
                'Calculate descriptive statistics',
                'Identify outliers',
                'Perform correlation analysis',
                'Generate distribution plots'
            ])
            plan['visualization_suggestions'].extend([
                'Histograms and distributions',
                'Correlation matrices',
                'Statistical summary tables'
            ])
        
        # Add parameter-specific steps
        if 'temperature' in classification['parameters']:
            plan['analysis_steps'].append('Analyze temperature profiles and gradients')
            plan['visualization_suggestions'].append('Temperature-depth profiles')
        
        if 'salinity' in classification['parameters']:
            plan['analysis_steps'].append('Analyze salinity distributions and water masses')
            plan['visualization_suggestions'].append('T-S diagrams')
        
        if len(classification['parameters']) > 1:
            plan['analysis_steps'].append('Analyze parameter relationships and correlations')
            plan['visualization_suggestions'].append('Multi-parameter scatter plots')
        
        # Define expected outputs
        plan['expected_outputs'] = [
            'Statistical summary of retrieved data',
            'Relevant oceanographic insights',
            'Data quality assessment',
            'Suggestions for further analysis'
        ]
        
        if classification['requires_visualization']:
            plan['expected_outputs'].append('Visualization recommendations')
        
        if classification['requires_comparison']:
            plan['expected_outputs'].append('Comparative analysis results')
        
        return plan
    
    def validate_query_feasibility(self, query: str, available_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate if a query can be answered with available data"""
        plan = self.generate_analysis_plan(query)
        constraints = plan['constraints']
        
        validation = {
            'feasible': True,
            'issues': [],
            'suggestions': [],
            'data_coverage': {}
        }
        
        # Check spatial coverage
        if constraints['spatial']:
            # This would need to be implemented based on actual data coverage
            validation['data_coverage']['spatial'] = 'Available'
        
        # Check temporal coverage
        if constraints['temporal']:
            validation['data_coverage']['temporal'] = 'Available'
        
        # Check parameter availability
        requested_params = constraints['parameters']
        if requested_params:
            available_params = ['temperature', 'salinity', 'pressure']  # Based on ARGO data
            missing_params = [p for p in requested_params if p not in available_params]
            
            if missing_params:
                validation['issues'].append(f"Parameters not available: {', '.join(missing_params)}")
                validation['suggestions'].append(f"Consider focusing on available parameters: {', '.join(available_params)}")
        
        # Check complexity feasibility
        if plan['classification']['complexity'] == 'complex':
            validation['suggestions'].append("This is a complex query. Consider breaking it into smaller parts.")
        
        return validation

def main():
    """Test query processing functionality"""
    processor = OceanographicQueryProcessor()
    
    test_queries = [
        "Show me temperature profiles near the equator in March 2023",
        "Compare salinity in the Arabian Sea versus Bay of Bengal",
        "What are the seasonal temperature trends in the North Atlantic?",
        "Find deep water measurements with temperature < 4°C and salinity > 34.5",
        "Analyze the spatial distribution of oxygen minimum zones"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        classification = processor.classify_query_type(query)
        print(f"Classification: {classification}")
        
        constraints = processor.extract_constraints(query)
        print(f"Constraints: {constraints}")
        
        plan = processor.generate_analysis_plan(query)
        print(f"Analysis Steps: {plan['analysis_steps']}")
        print(f"Visualization Suggestions: {plan['visualization_suggestions']}")

if __name__ == "__main__":
    main()
