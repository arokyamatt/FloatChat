"""
Utility functions for Streamlit dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from datetime import datetime, timedelta
import json
from pathlib import Path

def create_advanced_map(df, color_by='temperature', size_by='pressure'):
    """Create advanced interactive map with customizable coloring and sizing"""
    if df.empty:
        return None
    
    # Sample data for performance
    map_data = df.sample(n=min(300, len(df)))
    
    # Create base map
    center_lat = map_data['latitude'].mean()
    center_lon = map_data['longitude'].mean()
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=3,
        tiles='CartoDB positron'
    )
    
    # Normalize values for color and size
    if color_by in map_data.columns:
        color_values = map_data[color_by]
        color_norm = (color_values - color_values.min()) / (color_values.max() - color_values.min())
    else:
        color_norm = np.zeros(len(map_data))
    
    if size_by in map_data.columns:
        size_values = map_data[size_by]
        size_norm = (size_values - size_values.min()) / (size_values.max() - size_values.min())
        sizes = 3 + size_norm * 7  # Size range 3-10
    else:
        sizes = np.full(len(map_data), 5)
    
    # Color map
    colors = px.colors.sequential.Viridis
    
    # Add points to map
    for i, (_, row) in enumerate(map_data.iterrows()):
        color_idx = int(color_norm.iloc[i] * (len(colors) - 1))
        color = colors[color_idx]
        
        popup_text = f"""
        <b>ARGO Profile</b><br>
        Lat: {row['latitude']:.2f}°<br>
        Lon: {row['longitude']:.2f}°<br>
        Temp: {row['temperature']:.1f}°C<br>
        Salinity: {row['salinity']:.1f} PSU<br>
        Pressure: {row['pressure']:.0f} dbar<br>
        Date: {row['date'].strftime('%Y-%m-%d') if pd.notna(row['date']) else 'N/A'}
        """
        
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=sizes[i],
            popup=popup_text,
            color=color,
            fill=True,
            fillOpacity=0.7,
            weight=2
        ).add_to(m)
    
    return m

def create_3d_scatter(df, x_col='longitude', y_col='latitude', z_col='pressure', color_col='temperature'):
    """Create 3D scatter plot"""
    if df.empty:
        return None
    
    # Sample data for performance
    plot_data = df.sample(n=min(500, len(df)))
    
    fig = go.Figure(data=[go.Scatter3d(
        x=plot_data[x_col],
        y=plot_data[y_col],
        z=plot_data[z_col],
        mode='markers',
        marker=dict(
            size=5,
            color=plot_data[color_col],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title=color_col.title())
        ),
        text=[f"Temp: {t:.1f}°C<br>Sal: {s:.1f} PSU<br>Pres: {p:.0f} dbar" 
              for t, s, p in zip(plot_data['temperature'], plot_data['salinity'], plot_data['pressure'])],
        hovertemplate='%{text}<extra></extra>'
    )])
    
    fig.update_layout(
        title=f'3D Ocean Data Visualization',
        scene=dict(
            xaxis_title=x_col.title(),
            yaxis_title=y_col.title(),
            zaxis_title=z_col.title(),
            zaxis=dict(autorange="reversed") if z_col == 'pressure' else dict()
        ),
        height=600
    )
    
    return fig

def create_water_mass_analysis(df):
    """Create water mass analysis plots"""
    if df.empty:
        return None, None
    
    # T-S diagram with density contours
    fig1 = go.Figure()
    
    # Add scatter points
    fig1.add_trace(go.Scatter(
        x=df['salinity'],
        y=df['temperature'],
        mode='markers',
        marker=dict(
            color=df['pressure'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title='Pressure (dbar)')
        ),
        text=[f"Lat: {lat:.1f}°<br>Lon: {lon:.1f}°<br>Pres: {p:.0f} dbar" 
              for lat, lon, p in zip(df['latitude'], df['longitude'], df['pressure'])],
        hovertemplate='Sal: %{x:.2f} PSU<br>Temp: %{y:.2f}°C<br>%{text}<extra></extra>',
        name='Data Points'
    ))
    
    # Add density contours (simplified)
    sal_range = np.linspace(df['salinity'].min(), df['salinity'].max(), 50)
    temp_range = np.linspace(df['temperature'].min(), df['temperature'].max(), 50)
    
    fig1.update_layout(
        title='Temperature-Salinity Diagram',
        xaxis_title='Salinity (PSU)',
        yaxis_title='Temperature (°C)',
        height=500
    )
    
    # Depth profile
    fig2 = go.Figure()
    
    # Group by depth bins and calculate averages
    df_copy = df.copy()
    df_copy['depth'] = df_copy['pressure'] * 1.02
    depth_bins = np.arange(0, df_copy['depth'].max() + 100, 100)
    df_copy['depth_bin'] = pd.cut(df_copy['depth'], bins=depth_bins)
    
    depth_profile = df_copy.groupby('depth_bin').agg({
        'temperature': 'mean',
        'salinity': 'mean',
        'pressure': 'mean'
    }).reset_index()
    
    depth_profile['depth_center'] = depth_profile['pressure'] * 1.02
    
    fig2.add_trace(go.Scatter(
        x=depth_profile['temperature'],
        y=depth_profile['depth_center'],
        mode='lines+markers',
        name='Temperature',
        line=dict(color='red')
    ))
    
    fig2.add_trace(go.Scatter(
        x=depth_profile['salinity'],
        y=depth_profile['depth_center'],
        mode='lines+markers',
        name='Salinity',
        yaxis='y',
        xaxis='x2',
        line=dict(color='blue')
    ))
    
    fig2.update_layout(
        title='Average Depth Profiles',
        xaxis=dict(title='Temperature (°C)', side='bottom'),
        xaxis2=dict(title='Salinity (PSU)', overlaying='x', side='top'),
        yaxis=dict(title='Depth (m)', autorange='reversed'),
        height=500
    )
    
    return fig1, fig2

def create_seasonal_analysis(df):
    """Create seasonal analysis plots"""
    if df.empty or 'date' not in df.columns:
        return None
    
    df_copy = df.copy()
    df_copy['date'] = pd.to_datetime(df_copy['date'])
    df_copy['month'] = df_copy['date'].dt.month
    df_copy['season'] = df_copy['month'].map({
        12: 'Winter', 1: 'Winter', 2: 'Winter',
        3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer',
        9: 'Autumn', 10: 'Autumn', 11: 'Autumn'
    })
    
    # Monthly averages
    monthly_avg = df_copy.groupby('month').agg({
        'temperature': 'mean',
        'salinity': 'mean',
        'pressure': 'mean'
    }).reset_index()
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Monthly Temperature', 'Monthly Salinity', 'Seasonal Temperature', 'Seasonal Salinity'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Monthly plots
    fig.add_trace(
        go.Scatter(x=monthly_avg['month'], y=monthly_avg['temperature'], 
                  mode='lines+markers', name='Temperature'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=monthly_avg['month'], y=monthly_avg['salinity'], 
                  mode='lines+markers', name='Salinity'),
        row=1, col=2
    )
    
    # Seasonal box plots
    seasonal_temp = px.box(df_copy, x='season', y='temperature')
    seasonal_sal = px.box(df_copy, x='season', y='salinity')
    
    for trace in seasonal_temp.data:
        fig.add_trace(trace, row=2, col=1)
    
    for trace in seasonal_sal.data:
        fig.add_trace(trace, row=2, col=2)
    
    fig.update_layout(height=600, title_text="Seasonal Analysis")
    
    return fig

def export_data(df, format='csv', filename=None):
    """Export data in various formats"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"argo_data_{timestamp}"
    
    export_dir = Path("data/exports")
    export_dir.mkdir(parents=True, exist_ok=True)
    
    if format == 'csv':
        filepath = export_dir / f"{filename}.csv"
        df.to_csv(filepath, index=False)
    elif format == 'json':
        filepath = export_dir / f"{filename}.json"
        df.to_json(filepath, orient='records', date_format='iso')
    elif format == 'parquet':
        filepath = export_dir / f"{filename}.parquet"
        df.to_parquet(filepath, index=False)
    elif format == 'excel':
        filepath = export_dir / f"{filename}.xlsx"
        df.to_excel(filepath, index=False)
    
    return str(filepath)

def create_data_quality_report(df):
    """Create data quality assessment"""
    if df.empty:
        return {}
    
    quality_report = {
        'total_records': len(df),
        'missing_values': {},
        'outliers': {},
        'data_ranges': {},
        'quality_score': 0
    }
    
    # Check missing values
    for col in ['temperature', 'salinity', 'pressure', 'latitude', 'longitude']:
        if col in df.columns:
            missing_count = df[col].isna().sum()
            missing_pct = (missing_count / len(df)) * 100
            quality_report['missing_values'][col] = {
                'count': int(missing_count),
                'percentage': round(missing_pct, 2)
            }
    
    # Check for outliers (using IQR method)
    for col in ['temperature', 'salinity', 'pressure']:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            quality_report['outliers'][col] = {
                'count': len(outliers),
                'percentage': round((len(outliers) / len(df)) * 100, 2),
                'bounds': [float(lower_bound), float(upper_bound)]
            }
    
    # Data ranges
    for col in ['temperature', 'salinity', 'pressure']:
        if col in df.columns:
            quality_report['data_ranges'][col] = {
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'mean': float(df[col].mean()),
                'std': float(df[col].std())
            }
    
    # Calculate overall quality score
    missing_penalty = sum([info['percentage'] for info in quality_report['missing_values'].values()]) / len(quality_report['missing_values'])
    outlier_penalty = sum([info['percentage'] for info in quality_report['outliers'].values()]) / len(quality_report['outliers'])
    
    quality_score = max(0, 100 - missing_penalty - outlier_penalty)
    quality_report['quality_score'] = round(quality_score, 1)
    
    return quality_report
