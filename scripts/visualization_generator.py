"""
Dynamic Visualization Generator for FloatChat
Creates visualizations based on query context and data characteristics
"""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import folium
from typing import Dict, List, Any, Optional, Tuple
import logging
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
import io
import base64

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DynamicVisualizationGenerator:
    """Generate visualizations dynamically based on query context"""
    
    def __init__(self):
        self.color_palettes = {
            'temperature': 'RdYlBu_r',
            'salinity': 'viridis',
            'pressure': 'plasma',
            'depth': 'deep',
            'default': 'viridis'
        }
        
        self.plot_templates = {
            'ocean': dict(
                layout=dict(
                    font=dict(family="Arial, sans-serif", size=12),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    colorway=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
                )
            )
        }
    
    def generate_visualization_suite(self, df: pd.DataFrame, query_context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a complete suite of visualizations based on query context"""
        if df.empty:
            return {'error': 'No data available for visualization'}
        
        viz_suite = {
            'primary_plots': [],
            'secondary_plots': [],
            'interactive_maps': [],
            'statistical_plots': [],
            'metadata': {
                'data_points': len(df),
                'parameters': list(df.columns),
                'date_range': self._get_date_range(df),
                'spatial_bounds': self._get_spatial_bounds(df)
            }
        }
        
        # Analyze query to determine appropriate visualizations
        analysis = query_context.get('analysis_plan', {})
        classification = analysis.get('classification', {})
        query_types = classification.get('query_types', [])
        parameters = classification.get('parameters', [])
        
        # Generate primary visualizations
        if 'spatial_analysis' in query_types or 'geographic' in str(query_context).lower():
            viz_suite['primary_plots'].append(self.create_interactive_map(df))
        
        if 'temperature' in parameters and 'salinity' in parameters:
            viz_suite['primary_plots'].append(self.create_ts_diagram(df))
        
        if 'pressure' in parameters or 'depth' in str(query_context).lower():
            viz_suite['primary_plots'].append(self.create_depth_profile(df))
        
        # Generate secondary visualizations
        if 'temporal_analysis' in query_types:
            viz_suite['secondary_plots'].append(self.create_time_series(df))
        
        if 'comparison' in query_types:
            viz_suite['secondary_plots'].append(self.create_comparison_plots(df, query_context))
        
        # Generate statistical plots
        viz_suite['statistical_plots'].extend(self.create_statistical_suite(df, parameters))
        
        return viz_suite
    
    def create_interactive_map(self, df: pd.DataFrame, color_by: str = 'temperature') -> Dict[str, Any]:
        """Create interactive map visualization"""
        if df.empty or 'latitude' not in df.columns or 'longitude' not in df.columns:
            return {'error': 'Insufficient location data for map'}
        
        # Sample data for performance
        map_data = df.sample(n=min(500, len(df)))
        
        # Create Plotly map
        fig = px.scatter_mapbox(
            map_data,
            lat='latitude',
            lon='longitude',
            color=color_by if color_by in map_data.columns else 'temperature',
            size='pressure' if 'pressure' in map_data.columns else None,
            hover_data=['temperature', 'salinity', 'pressure'] if all(col in map_data.columns for col in ['temperature', 'salinity', 'pressure']) else None,
            color_continuous_scale=self.color_palettes.get(color_by, 'viridis'),
            title=f'ARGO Float Locations - Colored by {color_by.title()}',
            mapbox_style='open-street-map',
            height=500
        )
        
        fig.update_layout(
            mapbox=dict(
                center=dict(
                    lat=map_data['latitude'].mean(),
                    lon=map_data['longitude'].mean()
                ),
                zoom=2
            ),
            template=self.plot_templates['ocean']
        )
        
        return {
            'type': 'interactive_map',
            'title': f'Geographic Distribution - {color_by.title()}',
            'figure': fig,
            'description': f'Interactive map showing {len(map_data)} ARGO float locations colored by {color_by}',
            'insights': self._generate_map_insights(map_data, color_by)
        }
    
    def create_ts_diagram(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create Temperature-Salinity diagram"""
        if df.empty or 'temperature' not in df.columns or 'salinity' not in df.columns:
            return {'error': 'Insufficient T-S data'}
        
        # Remove invalid data
        ts_data = df.dropna(subset=['temperature', 'salinity'])
        
        if ts_data.empty:
            return {'error': 'No valid T-S data available'}
        
        fig = px.scatter(
            ts_data,
            x='salinity',
            y='temperature',
            color='pressure' if 'pressure' in ts_data.columns else 'latitude',
            title='Temperature-Salinity Diagram',
            labels={
                'salinity': 'Salinity (PSU)',
                'temperature': 'Temperature (°C)',
                'pressure': 'Pressure (dbar)',
                'latitude': 'Latitude (°)'
            },
            color_continuous_scale=self.color_palettes['pressure'],
            hover_data=['latitude', 'longitude'] if all(col in ts_data.columns for col in ['latitude', 'longitude']) else None
        )
        
        fig.update_layout(
            template=self.plot_templates['ocean'],
            height=500
        )
        
        return {
            'type': 'ts_diagram',
            'title': 'Temperature-Salinity Diagram',
            'figure': fig,
            'description': f'T-S diagram showing water mass characteristics from {len(ts_data)} measurements',
            'insights': self._generate_ts_insights(ts_data)
        }
    
    def create_depth_profile(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create depth profile visualization"""
        if df.empty or 'pressure' not in df.columns:
            return {'error': 'No pressure/depth data available'}
        
        profile_data = df.dropna(subset=['pressure'])
        
        if profile_data.empty:
            return {'error': 'No valid pressure data'}
        
        # Create depth bins and average profiles
        profile_data['depth'] = profile_data['pressure'] * 1.02  # Convert to approximate depth
        depth_bins = np.arange(0, profile_data['depth'].max() + 50, 50)
        profile_data['depth_bin'] = pd.cut(profile_data['depth'], bins=depth_bins)
        
        avg_profile = profile_data.groupby('depth_bin').agg({
            'temperature': 'mean',
            'salinity': 'mean',
            'pressure': 'mean',
            'depth': 'mean'
        }).reset_index().dropna()
        
        # Create subplot
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Temperature Profile', 'Salinity Profile'),
            shared_yaxes=True
        )
        
        # Temperature profile
        fig.add_trace(
            go.Scatter(
                x=avg_profile['temperature'],
                y=avg_profile['depth'],
                mode='lines+markers',
                name='Temperature',
                line=dict(color='red', width=3)
            ),
            row=1, col=1
        )
        
        # Salinity profile
        if 'salinity' in avg_profile.columns:
            fig.add_trace(
                go.Scatter(
                    x=avg_profile['salinity'],
                    y=avg_profile['depth'],
                    mode='lines+markers',
                    name='Salinity',
                    line=dict(color='blue', width=3)
                ),
                row=1, col=2
            )
        
        fig.update_layout(
            title='Average Oceanographic Profiles',
            template=self.plot_templates['ocean'],
            height=600
        )
        
        fig.update_yaxes(title_text="Depth (m)", autorange="reversed")
        fig.update_xaxes(title_text="Temperature (°C)", row=1, col=1)
        fig.update_xaxes(title_text="Salinity (PSU)", row=1, col=2)
        
        return {
            'type': 'depth_profile',
            'title': 'Oceanographic Depth Profiles',
            'figure': fig,
            'description': f'Average temperature and salinity profiles from {len(profile_data)} measurements',
            'insights': self._generate_profile_insights(avg_profile)
        }
    
    def create_time_series(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create time series visualization"""
        if df.empty or 'date' not in df.columns:
            return {'error': 'No temporal data available'}
        
        ts_data = df.copy()
        ts_data['date'] = pd.to_datetime(ts_data['date'], errors='coerce')
        ts_data = ts_data.dropna(subset=['date'])
        
        if ts_data.empty:
            return {'error': 'No valid date data'}
        
        # Group by date and calculate daily averages
        daily_avg = ts_data.groupby(ts_data['date'].dt.date).agg({
            'temperature': 'mean',
            'salinity': 'mean',
            'pressure': 'mean'
        }).reset_index()
        
        # Create subplot
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Temperature', 'Salinity', 'Pressure'),
            vertical_spacing=0.08
        )
        
        fig.add_trace(
            go.Scatter(
                x=daily_avg['date'],
                y=daily_avg['temperature'],
                mode='lines+markers',
                name='Temperature',
                line=dict(color='red')
            ),
            row=1, col=1
        )
        
        if 'salinity' in daily_avg.columns:
            fig.add_trace(
                go.Scatter(
                    x=daily_avg['date'],
                    y=daily_avg['salinity'],
                    mode='lines+markers',
                    name='Salinity',
                    line=dict(color='blue')
                ),
                row=2, col=1
            )
        
        fig.add_trace(
            go.Scatter(
                x=daily_avg['date'],
                y=daily_avg['pressure'],
                mode='lines+markers',
                name='Pressure',
                line=dict(color='green')
            ),
            row=3, col=1
        )
        
        fig.update_layout(
            title='Time Series of Oceanographic Parameters',
            template=self.plot_templates['ocean'],
            height=700
        )
        
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Temperature (°C)", row=1, col=1)
        fig.update_yaxes(title_text="Salinity (PSU)", row=2, col=1)
        fig.update_yaxes(title_text="Pressure (dbar)", row=3, col=1)
        
        return {
            'type': 'time_series',
            'title': 'Temporal Analysis',
            'figure': fig,
            'description': f'Time series analysis of {len(daily_avg)} daily averages',
            'insights': self._generate_temporal_insights(daily_avg)
        }
    
    def create_comparison_plots(self, df: pd.DataFrame, query_context: Dict[str, Any]) -> Dict[str, Any]:
        """Create comparison visualizations"""
        if df.empty:
            return {'error': 'No data for comparison'}
        
        # Determine comparison groups based on query context
        comparison_groups = self._identify_comparison_groups(df, query_context)
        
        if not comparison_groups:
            return {'error': 'Could not identify comparison groups'}
        
        # Create box plots for comparison
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Temperature', 'Salinity', 'Pressure')
        )
        
        group_col, groups = comparison_groups
        
        for param, col_idx in [('temperature', 1), ('salinity', 2), ('pressure', 3)]:
            if param in df.columns:
                for group in groups:
                    group_data = df[df[group_col] == group][param].dropna()
                    
                    fig.add_trace(
                        go.Box(
                            y=group_data,
                            name=f'{group}',
                            showlegend=(col_idx == 1)  # Only show legend for first subplot
                        ),
                        row=1, col=col_idx
                    )
        
        fig.update_layout(
            title=f'Parameter Comparison by {group_col.title()}',
            template=self.plot_templates['ocean'],
            height=500
        )
        
        return {
            'type': 'comparison',
            'title': f'Comparative Analysis by {group_col.title()}',
            'figure': fig,
            'description': f'Box plot comparison across {len(groups)} groups',
            'insights': self._generate_comparison_insights(df, group_col, groups)
        }
    
    def create_statistical_suite(self, df: pd.DataFrame, parameters: List[str]) -> List[Dict[str, Any]]:
        """Create suite of statistical visualizations"""
        statistical_plots = []
        
        # Parameter distributions
        for param in ['temperature', 'salinity', 'pressure']:
            if param in df.columns and param in parameters:
                fig = px.histogram(
                    df,
                    x=param,
                    nbins=30,
                    title=f'{param.title()} Distribution',
                    labels={param: f'{param.title()} ({self._get_units(param)})'},
                    template=self.plot_templates['ocean']
                )
                
                statistical_plots.append({
                    'type': 'histogram',
                    'title': f'{param.title()} Distribution',
                    'figure': fig,
                    'description': f'Distribution of {param} values',
                    'insights': self._generate_distribution_insights(df[param])
                })
        
        # Correlation matrix if multiple parameters
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 2:
            corr_matrix = df[numeric_cols].corr()
            
            fig = px.imshow(
                corr_matrix,
                title='Parameter Correlation Matrix',
                color_continuous_scale='RdBu_r',
                aspect='auto',
                template=self.plot_templates['ocean']
            )
            
            statistical_plots.append({
                'type': 'correlation',
                'title': 'Parameter Correlations',
                'figure': fig,
                'description': 'Correlation matrix of oceanographic parameters',
                'insights': self._generate_correlation_insights(corr_matrix)
            })
        
        return statistical_plots
    
    def _get_date_range(self, df: pd.DataFrame) -> Dict[str, str]:
        """Get date range from dataframe"""
        if 'date' not in df.columns:
            return {}
        
        dates = pd.to_datetime(df['date'], errors='coerce').dropna()
        if dates.empty:
            return {}
        
        return {
            'start': dates.min().isoformat(),
            'end': dates.max().isoformat(),
            'span_days': (dates.max() - dates.min()).days
        }
    
    def _get_spatial_bounds(self, df: pd.DataFrame) -> Dict[str, float]:
        """Get spatial bounds from dataframe"""
        bounds = {}
        
        if 'latitude' in df.columns:
            lat_data = df['latitude'].dropna()
            if not lat_data.empty:
                bounds.update({
                    'lat_min': float(lat_data.min()),
                    'lat_max': float(lat_data.max())
                })
        
        if 'longitude' in df.columns:
            lon_data = df['longitude'].dropna()
            if not lon_data.empty:
                bounds.update({
                    'lon_min': float(lon_data.min()),
                    'lon_max': float(lon_data.max())
                })
        
        return bounds
    
    def _identify_comparison_groups(self, df: pd.DataFrame, query_context: Dict[str, Any]) -> Optional[Tuple[str, List[str]]]:
        """Identify groups for comparison based on query context"""
        # Check for regional comparison
        if 'latitude' in df.columns:
            df_copy = df.copy()
            df_copy['region'] = 'Other'
            df_copy.loc[(df_copy['latitude'] >= -5) & (df_copy['latitude'] <= 5), 'region'] = 'Equatorial'
            df_copy.loc[df_copy['latitude'] > 23.5, 'region'] = 'Northern'
            df_copy.loc[df_copy['latitude'] < -23.5, 'region'] = 'Southern'
            
            regions = df_copy['region'].unique()
            if len(regions) > 1:
                return 'region', list(regions)
        
        # Check for seasonal comparison
        if 'date' in df.columns:
            df_copy = df.copy()
            df_copy['date'] = pd.to_datetime(df_copy['date'], errors='coerce')
            df_copy = df_copy.dropna(subset=['date'])
            
            if not df_copy.empty:
                df_copy['season'] = df_copy['date'].dt.month.map({
                    12: 'Winter', 1: 'Winter', 2: 'Winter',
                    3: 'Spring', 4: 'Spring', 5: 'Spring',
                    6: 'Summer', 7: 'Summer', 8: 'Summer',
                    9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
                })
                
                seasons = df_copy['season'].unique()
                if len(seasons) > 1:
                    return 'season', list(seasons)
        
        return None
    
    def _get_units(self, parameter: str) -> str:
        """Get units for oceanographic parameters"""
        units = {
            'temperature': '°C',
            'salinity': 'PSU',
            'pressure': 'dbar',
            'depth': 'm',
            'latitude': '°',
            'longitude': '°'
        }
        return units.get(parameter, '')
    
    def _generate_map_insights(self, df: pd.DataFrame, color_by: str) -> List[str]:
        """Generate insights for map visualization"""
        insights = []
        
        if color_by in df.columns:
            param_data = df[color_by].dropna()
            if not param_data.empty:
                insights.append(f"Data spans {param_data.min():.2f} to {param_data.max():.2f} {self._get_units(color_by)}")
                insights.append(f"Average {color_by}: {param_data.mean():.2f} {self._get_units(color_by)}")
        
        # Geographic insights
        if 'latitude' in df.columns:
            lat_range = df['latitude'].max() - df['latitude'].min()
            insights.append(f"Covers {lat_range:.1f}° of latitude")
        
        return insights
    
    def _generate_ts_insights(self, df: pd.DataFrame) -> List[str]:
        """Generate insights for T-S diagram"""
        insights = []
        
        if 'temperature' in df.columns and 'salinity' in df.columns:
            temp_range = df['temperature'].max() - df['temperature'].min()
            sal_range = df['salinity'].max() - df['salinity'].min()
            
            insights.append(f"Temperature range: {temp_range:.2f}°C")
            insights.append(f"Salinity range: {sal_range:.2f} PSU")
            
            # Water mass identification (simplified)
            if df['temperature'].mean() > 20 and df['salinity'].mean() > 35:
                insights.append("Characteristics suggest warm, saline surface waters")
            elif df['temperature'].mean() < 5:
                insights.append("Cold water characteristics, possibly deep water masses")
        
        return insights
    
    def _generate_profile_insights(self, df: pd.DataFrame) -> List[str]:
        """Generate insights for depth profiles"""
        insights = []
        
        if 'depth' in df.columns:
            max_depth = df['depth'].max()
            insights.append(f"Profiles extend to {max_depth:.0f}m depth")
            
            if 'temperature' in df.columns:
                surface_temp = df[df['depth'] < 50]['temperature'].mean()
                deep_temp = df[df['depth'] > 1000]['temperature'].mean()
                
                if not pd.isna(surface_temp):
                    insights.append(f"Surface temperature: {surface_temp:.1f}°C")
                if not pd.isna(deep_temp):
                    insights.append(f"Deep water temperature: {deep_temp:.1f}°C")
        
        return insights
    
    def _generate_temporal_insights(self, df: pd.DataFrame) -> List[str]:
        """Generate insights for time series"""
        insights = []
        
        if 'date' in df.columns:
            date_span = (df['date'].max() - df['date'].min()).days
            insights.append(f"Time series spans {date_span} days")
        
        for param in ['temperature', 'salinity', 'pressure']:
            if param in df.columns:
                param_std = df[param].std()
                insights.append(f"{param.title()} variability: {param_std:.2f} {self._get_units(param)}")
        
        return insights
    
    def _generate_comparison_insights(self, df: pd.DataFrame, group_col: str, groups: List[str]) -> List[str]:
        """Generate insights for comparison plots"""
        insights = []
        
        for param in ['temperature', 'salinity', 'pressure']:
            if param in df.columns:
                group_means = df.groupby(group_col)[param].mean()
                max_group = group_means.idxmax()
                min_group = group_means.idxmin()
                
                insights.append(f"Highest {param}: {max_group} ({group_means[max_group]:.2f} {self._get_units(param)})")
                insights.append(f"Lowest {param}: {min_group} ({group_means[min_group]:.2f} {self._get_units(param)})")
        
        return insights
    
    def _generate_distribution_insights(self, series: pd.Series) -> List[str]:
        """Generate insights for distribution plots"""
        insights = []
        
        if not series.empty:
            insights.append(f"Mean: {series.mean():.2f}")
            insights.append(f"Standard deviation: {series.std():.2f}")
            insights.append(f"Range: {series.min():.2f} to {series.max():.2f}")
            
            # Check for skewness
            skewness = series.skew()
            if abs(skewness) > 1:
                skew_direction = "right" if skewness > 0 else "left"
                insights.append(f"Distribution is {skew_direction}-skewed")
        
        return insights
    
    def _generate_correlation_insights(self, corr_matrix: pd.DataFrame) -> List[str]:
        """Generate insights for correlation matrix"""
        insights = []
        
        # Find strongest correlations
        corr_values = corr_matrix.values
        np.fill_diagonal(corr_values, 0)  # Remove self-correlations
        
        max_corr_idx = np.unravel_index(np.argmax(np.abs(corr_values)), corr_values.shape)
        max_corr = corr_values[max_corr_idx]
        
        param1 = corr_matrix.index[max_corr_idx[0]]
        param2 = corr_matrix.columns[max_corr_idx[1]]
        
        correlation_strength = "strong" if abs(max_corr) > 0.7 else "moderate" if abs(max_corr) > 0.3 else "weak"
        correlation_direction = "positive" if max_corr > 0 else "negative"
        
        insights.append(f"Strongest correlation: {param1} vs {param2} ({correlation_strength} {correlation_direction})")
        insights.append(f"Correlation coefficient: {max_corr:.3f}")
        
        return insights

def main():
    """Test visualization generator"""
    print("Visualization generator ready for integration")

if __name__ == "__main__":
    main()
