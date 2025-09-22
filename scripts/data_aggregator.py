"""
Data Aggregation and Analysis Tools for FloatChat
Provides statistical analysis and data summarization capabilities
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Any, Optional
import json
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ArgoDataAggregator:
    """Aggregate and analyze ARGO oceanographic data"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.parquet_dir = self.data_dir / "parquet"
        self.analysis_dir = self.data_dir / "analysis"
        self.analysis_dir.mkdir(exist_ok=True)
    
    def load_all_data(self) -> pd.DataFrame:
        """Load all processed ARGO data"""
        parquet_files = list(self.parquet_dir.glob("*.parquet"))
        
        if not parquet_files:
            logger.warning("No parquet files found")
            return pd.DataFrame()
        
        dfs = []
        for file in parquet_files:
            try:
                df = pd.read_parquet(file)
                dfs.append(df)
            except Exception as e:
                logger.error(f"Error loading {file}: {e}")
        
        if dfs:
            combined_df = pd.concat(dfs, ignore_index=True)
            logger.info(f"Loaded {len(combined_df)} total records from {len(dfs)} files")
            return combined_df
        
        return pd.DataFrame()
    
    def create_spatial_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create spatial distribution summary"""
        if df.empty:
            return {}
        
        # Filter valid coordinates
        valid_coords = df.dropna(subset=['latitude', 'longitude'])
        
        if valid_coords.empty:
            return {}
        
        summary = {
            'total_locations': len(valid_coords),
            'unique_locations': len(valid_coords.groupby(['latitude', 'longitude'])),
            'latitude_range': {
                'min': float(valid_coords['latitude'].min()),
                'max': float(valid_coords['latitude'].max()),
                'mean': float(valid_coords['latitude'].mean())
            },
            'longitude_range': {
                'min': float(valid_coords['longitude'].min()),
                'max': float(valid_coords['longitude'].max()),
                'mean': float(valid_coords['longitude'].mean())
            },
            'geographic_regions': self._classify_regions(valid_coords)
        }
        
        return summary
    
    def _classify_regions(self, df: pd.DataFrame) -> Dict[str, int]:
        """Classify data points by geographic regions"""
        regions = {
            'Equatorial': 0,
            'Northern Hemisphere': 0,
            'Southern Hemisphere': 0,
            'Tropical': 0,
            'Subtropical': 0,
            'Polar': 0
        }
        
        for _, row in df.iterrows():
            lat = row['latitude']
            
            if -5 <= lat <= 5:
                regions['Equatorial'] += 1
            elif lat > 0:
                regions['Northern Hemisphere'] += 1
            else:
                regions['Southern Hemisphere'] += 1
            
            if -23.5 <= lat <= 23.5:
                regions['Tropical'] += 1
            elif -40 <= lat <= 40:
                regions['Subtropical'] += 1
            else:
                regions['Polar'] += 1
        
        return regions
    
    def create_temporal_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create temporal distribution summary"""
        if df.empty or 'date' not in df.columns:
            return {}
        
        # Convert dates
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        valid_dates = df.dropna(subset=['date'])
        
        if valid_dates.empty:
            return {}
        
        summary = {
            'total_records': len(valid_dates),
            'date_range': {
                'start': valid_dates['date'].min().isoformat(),
                'end': valid_dates['date'].max().isoformat(),
                'span_days': (valid_dates['date'].max() - valid_dates['date'].min()).days
            },
            'monthly_distribution': self._get_monthly_distribution(valid_dates),
            'yearly_distribution': self._get_yearly_distribution(valid_dates)
        }
        
        return summary
    
    def _get_monthly_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get distribution by month"""
        monthly = df['date'].dt.month.value_counts().sort_index()
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        return {month_names[i-1]: int(monthly.get(i, 0)) for i in range(1, 13)}
    
    def _get_yearly_distribution(self, df: pd.DataFrame) -> Dict[str, int]:
        """Get distribution by year"""
        yearly = df['date'].dt.year.value_counts().sort_index()
        return {str(year): int(count) for year, count in yearly.items()}
    
    def create_parameter_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create oceanographic parameter summary"""
        if df.empty:
            return {}
        
        parameters = ['temperature', 'salinity', 'pressure']
        summary = {}
        
        for param in parameters:
            if param in df.columns:
                valid_data = df[param].dropna()
                
                if not valid_data.empty:
                    summary[param] = {
                        'count': len(valid_data),
                        'min': float(valid_data.min()),
                        'max': float(valid_data.max()),
                        'mean': float(valid_data.mean()),
                        'median': float(valid_data.median()),
                        'std': float(valid_data.std()),
                        'percentiles': {
                            '25th': float(valid_data.quantile(0.25)),
                            '75th': float(valid_data.quantile(0.75)),
                            '95th': float(valid_data.quantile(0.95))
                        }
                    }
        
        return summary
    
    def create_depth_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze depth distribution (using pressure as proxy)"""
        if df.empty or 'pressure' not in df.columns:
            return {}
        
        valid_pressure = df['pressure'].dropna()
        
        if valid_pressure.empty:
            return {}
        
        # Convert pressure to approximate depth (1 dbar ≈ 1.02 m)
        depth = valid_pressure * 1.02
        
        depth_bins = [0, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
        depth_labels = ['0-50m', '50-100m', '100-200m', '200-500m', 
                       '500-1000m', '1000-2000m', '2000-5000m', '5000m+']
        
        depth_distribution = pd.cut(depth, bins=depth_bins, labels=depth_labels, right=False)
        depth_counts = depth_distribution.value_counts().sort_index()
        
        analysis = {
            'total_measurements': len(valid_pressure),
            'depth_range': {
                'min_depth_m': float(depth.min()),
                'max_depth_m': float(depth.max()),
                'mean_depth_m': float(depth.mean())
            },
            'depth_distribution': {label: int(count) for label, count in depth_counts.items()},
            'deep_water_percentage': float((depth > 1000).sum() / len(depth) * 100)
        }
        
        return analysis
    
    def generate_comprehensive_report(self) -> Dict[str, Any]:
        """Generate comprehensive data analysis report"""
        logger.info("Generating comprehensive data report...")
        
        # Load all data
        df = self.load_all_data()
        
        if df.empty:
            return {'error': 'No data available for analysis'}
        
        # Generate all summaries
        report = {
            'generated_at': datetime.now().isoformat(),
            'data_overview': {
                'total_records': len(df),
                'total_files': len(list(self.parquet_dir.glob("*.parquet"))),
                'unique_profiles': df['profile_id'].nunique() if 'profile_id' in df.columns else 0,
                'unique_files': df['filename'].nunique() if 'filename' in df.columns else 0
            },
            'spatial_summary': self.create_spatial_summary(df),
            'temporal_summary': self.create_temporal_summary(df),
            'parameter_summary': self.create_parameter_summary(df),
            'depth_analysis': self.create_depth_analysis(df)
        }
        
        # Save report
        report_file = self.analysis_dir / "comprehensive_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Report saved to {report_file}")
        return report
    
    def create_summary_for_llm(self, df: Optional[pd.DataFrame] = None) -> str:
        """Create a text summary suitable for LLM context"""
        if df is None:
            df = self.load_all_data()
        
        if df.empty:
            return "No ARGO oceanographic data is currently available."
        
        # Generate report
        report = self.generate_comprehensive_report()
        
        # Create text summary
        summary_parts = []
        
        # Overview
        overview = report.get('data_overview', {})
        summary_parts.append(f"ARGO Dataset Overview: {overview.get('total_records', 0)} oceanographic measurements from {overview.get('unique_profiles', 0)} float profiles across {overview.get('total_files', 0)} data files.")
        
        # Spatial coverage
        spatial = report.get('spatial_summary', {})
        if spatial:
            lat_range = spatial.get('latitude_range', {})
            lon_range = spatial.get('longitude_range', {})
            summary_parts.append(f"Geographic Coverage: Latitude {lat_range.get('min', 0):.1f}° to {lat_range.get('max', 0):.1f}°, Longitude {lon_range.get('min', 0):.1f}° to {lon_range.get('max', 0):.1f}°.")
            
            regions = spatial.get('geographic_regions', {})
            if regions:
                region_text = ", ".join([f"{region}: {count}" for region, count in regions.items() if count > 0])
                summary_parts.append(f"Regional Distribution: {region_text}.")
        
        # Temporal coverage
        temporal = report.get('temporal_summary', {})
        if temporal:
            date_range = temporal.get('date_range', {})
            summary_parts.append(f"Temporal Coverage: {date_range.get('start', 'Unknown')} to {date_range.get('end', 'Unknown')} ({date_range.get('span_days', 0)} days).")
        
        # Parameter ranges
        params = report.get('parameter_summary', {})
        if params:
            param_summaries = []
            for param, stats in params.items():
                param_summaries.append(f"{param.title()}: {stats.get('min', 0):.2f} to {stats.get('max', 0):.2f} (mean: {stats.get('mean', 0):.2f})")
            summary_parts.append(f"Parameter Ranges: {'; '.join(param_summaries)}.")
        
        # Depth analysis
        depth = report.get('depth_analysis', {})
        if depth:
            depth_range = depth.get('depth_range', {})
            summary_parts.append(f"Depth Coverage: Surface to {depth_range.get('max_depth_m', 0):.0f}m depth, with {depth.get('deep_water_percentage', 0):.1f}% of measurements from deep water (>1000m).")
        
        return " ".join(summary_parts)

def main():
    """Generate comprehensive data analysis"""
    aggregator = ArgoDataAggregator()
    
    # Generate comprehensive report
    report = aggregator.generate_comprehensive_report()
    
    # Create LLM summary
    llm_summary = aggregator.create_summary_for_llm()
    
    print("=== ARGO Data Analysis Complete ===")
    print(f"Total records analyzed: {report.get('data_overview', {}).get('total_records', 0)}")
    print("\n=== Summary for AI System ===")
    print(llm_summary)
    
    # Save LLM summary
    summary_file = Path("data/analysis/llm_summary.txt")
    with open(summary_file, 'w') as f:
        f.write(llm_summary)
    
    print(f"\nDetailed report saved to: data/analysis/comprehensive_report.json")
    print(f"LLM summary saved to: {summary_file}")

if __name__ == "__main__":
    main()
