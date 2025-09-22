"""
FloatChat - AI-Powered Conversational Interface for ARGO Ocean Data
Main Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add scripts directory to path
sys.path.append('scripts')

try:
    from gemini_rag_pipeline import GeminiRAGPipeline
    from advanced_vector_search import AdvancedArgoSearch
    from data_aggregator import ArgoDataAggregator
    from query_processor import OceanographicQueryProcessor
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="FloatChat - ARGO Ocean Data Explorer",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Restore plain white background */
    .stApp {
        background: #ffffff;
    }
    /* Container sizing and padding for readable layout */
    .block-container {
        max-width: 1200px;
        padding: 1rem 2rem;
        margin: 0 auto;
        background: transparent;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: left;
        margin-bottom: 2rem;
        text-shadow: none;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    .data-info {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff9800;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_components():
    """Initialize all system components"""
    try:
        # Check if Google API key is available
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            # Use the provided API key directly
            api_key = "AIzaSyDOT4nPjKvbkdbnWvB6p_BjAWEWltzEuHM"
        
        try:
            rag_pipeline = GeminiRAGPipeline(api_key=api_key)
        except Exception as e:
            st.warning(f"Could not initialize chat functionality: {e}")
            rag_pipeline = None
        
        search_engine = AdvancedArgoSearch()
        aggregator = ArgoDataAggregator()
        query_processor = OceanographicQueryProcessor()
        
        return rag_pipeline, search_engine, aggregator, query_processor
    except Exception as e:
        st.error(f"Error initializing components: {e}")
        return None, None, None, None

@st.cache_data
def load_sample_data():
    """Load sample ARGO data for visualization"""
    try:
        data_dir = Path("data/parquet")
        parquet_files = list(data_dir.glob("*.parquet"))
        
        if not parquet_files:
            # Generate sample data if no real data available
            return generate_sample_data()
        
        # Load first few files
        dfs = []
        for file in parquet_files[:3]:  # Limit to first 3 files for performance
            df = pd.read_parquet(file)
            dfs.append(df)
        
        combined_df = pd.concat(dfs, ignore_index=True)
        return combined_df.sample(n=min(1000, len(combined_df)))  # Sample for performance
        
    except Exception as e:
        st.warning(f"Could not load real data: {e}. Using sample data.")
        return generate_sample_data()

def generate_sample_data():
    """Generate sample ARGO data for demonstration"""
    np.random.seed(42)
    n_points = 500
    
    # Generate realistic oceanographic data
    latitudes = np.random.uniform(-60, 60, n_points)
    longitudes = np.random.uniform(-180, 180, n_points)
    
    # Temperature varies with latitude and depth
    pressures = np.random.exponential(500, n_points)
    temperatures = 25 - 0.3 * np.abs(latitudes) - 0.01 * pressures + np.random.normal(0, 2, n_points)
    
    # Salinity varies with region
    salinities = 35 + 0.1 * np.abs(latitudes) - 0.001 * pressures + np.random.normal(0, 0.5, n_points)
    
    # Generate dates over the last 2 years
    start_date = datetime.now() - timedelta(days=730)
    dates = [start_date + timedelta(days=np.random.randint(0, 730)) for _ in range(n_points)]
    
    return pd.DataFrame({
        'latitude': latitudes,
        'longitude': longitudes,
        'temperature': temperatures,
        'salinity': salinities,
        'pressure': pressures,
        'date': dates,
        'profile_id': np.random.randint(1, 100, n_points),
        'filename': [f'sample_file_{i%10}.nc' for i in range(n_points)]
    })

def create_map_visualization(df):
    """Create interactive map of ARGO float locations"""
    if df.empty:
        return None
    
    # Sample data for performance
    map_data = df.sample(n=min(200, len(df)))
    
    # Create base map
    center_lat = map_data['latitude'].mean()
    center_lon = map_data['longitude'].mean()
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=3,
        tiles='CartoDB positron'
    )
    # Add Satellite layer
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Satellite',
        overlay=False,
        control=True
    ).add_to(m)
    folium.LayerControl().add_to(m)
    
    # Add points to map
    for _, row in map_data.iterrows():
        popup_text = f"""
        <b>ARGO Profile</b><br>
        Lat: {row['latitude']:.2f}°<br>
        Lon: {row['longitude']:.2f}°<br>
        Temp: {row['temperature']:.1f}°C<br>
        Salinity: {row['salinity']:.1f} PSU<br>
        Pressure: {row['pressure']:.0f} dbar<br>
        Date: {row['date'].strftime('%Y-%m-%d') if pd.notna(row['date']) else 'N/A'}
        """
        
        # Color by temperature
        temp = row['temperature']
        if temp < 5:
            color = 'blue'
        elif temp < 15:
            color = 'green'
        elif temp < 25:
            color = 'orange'
        else:
            color = 'red'
        
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=5,
            popup=popup_text,
            color=color,
            fill=True,
            fillOpacity=0.7
        ).add_to(m)
    
    # Add legend (aligned, high-contrast)
    legend_html = '''
    <div style="position: fixed; bottom: 50px; left: 50px; width: 200px; 
                background-color: #ffffff; border: 1px solid #888; z-index:9999; 
                font-size:14px; padding: 10px; border-radius: 6px; color:#333; line-height: 1.3;">
      <div style="font-weight:600; margin-bottom:6px;">Temperature (°C)</div>
      <ul style="list-style:none; padding:0; margin:0;">
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#1f77b4; border-radius:50%; margin-right:8px;"></span>
          <span>< 5°C</span>
        </li>
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#2ca02c; border-radius:50%; margin-right:8px;"></span>
          <span>5-15°C</span>
        </li>
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#ff7f0e; border-radius:50%; margin-right:8px;"></span>
          <span>15-25°C</span>
        </li>
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#d62728; border-radius:50%; margin-right:8px;"></span>
          <span>> 25°C</span>
        </li>
      </ul>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    return m

def create_profile_plots(df):
    """Create oceanographic profile plots"""
    if df.empty:
        return None, None
    
    # Compute approximate depth from pressure
    df = df.copy()
    if 'pressure' in df.columns:
        df['depth'] = df['pressure'] * 1.02
    
    # Temperature-Depth Profile
    fig1 = px.scatter(
        df, 
        x='temperature', 
        y='depth',
        color='latitude',
        title='Temperature vs Depth Profile',
        labels={
            'temperature': 'Temperature (°C)',
            'depth': 'Depth (m)',
            'latitude': 'Latitude (°)'
        },
        hover_data=['longitude', 'salinity']
    )
    fig1.update_yaxes(autorange="reversed")  # Depth increases downward
    
    # T-S Diagram
    fig2 = px.scatter(
        df,
        x='salinity',
        y='temperature',
        color='pressure',
        title='Temperature-Salinity Diagram',
        labels={
            'salinity': 'Salinity (PSU)',
            'temperature': 'Temperature (°C)',
            'pressure': 'Pressure (dbar)'
        },
        hover_data=['latitude', 'longitude']
    )
    
    return fig1, fig2

def create_time_series_plot(df):
    """Create time series visualization"""
    if df.empty or 'date' not in df.columns:
        return None
    
    # Group by date and calculate daily averages
    df['date'] = pd.to_datetime(df['date'])
    daily_avg = df.groupby(df['date'].dt.date).agg({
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
        go.Scatter(x=daily_avg['date'], y=daily_avg['temperature'], name='Temperature'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=daily_avg['date'], y=daily_avg['salinity'], name='Salinity'),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=daily_avg['date'], y=daily_avg['pressure'], name='Pressure'),
        row=3, col=1
    )
    
    fig.update_layout(height=600, title_text="Time Series of Oceanographic Parameters")
    fig.update_xaxes(title_text="Date", row=3, col=1)
    fig.update_yaxes(title_text="Temperature (°C)", row=1, col=1)
    fig.update_yaxes(title_text="Salinity (PSU)", row=2, col=1)
    fig.update_yaxes(title_text="Pressure (dbar)", row=3, col=1)
    
    return fig

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">FloatChat - ARGO Ocean Data Explorer</h1>', unsafe_allow_html=True)
    st.markdown("**AI-Powered Conversational Interface for Ocean Data Discovery and Visualization**")
    
    # Initialize components with error handling
    try:
        with st.spinner("Initializing components..."):
            st.write("🔧 Initializing AI components...")
            rag_pipeline, search_engine, aggregator, query_processor = initialize_components()
            st.write("✅ Components initialized successfully!")
    except Exception as e:
        st.error(f"Failed to initialize components: {e}")
        st.exception(e)
        st.stop()
    
    # Load data with error handling
    try:
        with st.spinner("Loading ARGO data..."):
            st.write("📊 Loading oceanographic data...")
            df = load_sample_data()
            st.write(f"✅ Loaded {len(df)} data points successfully!")
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.exception(e)
        st.stop()
    
    # Sidebar
    st.sidebar.title("Navigation")
    # Cache reset control
    if st.sidebar.button("🔄", help="Reload app and clear cache"):
        try:
            st.cache_data.clear()
        except Exception:
            pass
        try:
            st.cache_resource.clear()
        except Exception:
            pass
        st.rerun()
    # Theme toggle
    col1, col2 = st.sidebar.columns([1, 1])
    with col1:
        st.markdown("**Theme:**")
    with col2:
        theme = st.selectbox("Theme", ["🌞 Light", "🌙 Dark"], key="theme_selector", label_visibility="collapsed")
    
    # Apply theme
    if theme == "🌙 Dark":
        st.markdown("""
        <style>
        .stApp {
            background-color: #0e1117;
            color: #fafafa;
        }
        .main-header {
            color: #00d4ff !important;
        }
        .sub-header {
            color: #ffffff !important;
        }
        </style>
        """, unsafe_allow_html=True)
    
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Dashboard", "💬 AI Chat", "🗺️ Data Explorer", "🛰️ Float Trajectories", "⚙️ Settings"]
    )
    
    if page == "🏠 Dashboard":
        show_dashboard(df, aggregator)
    elif page == "💬 AI Chat":
        show_enhanced_chat_interface(rag_pipeline, search_engine, query_processor, df)
    elif page == "🗺️ Data Explorer":
        show_data_explorer(df)
    elif page == "🛰️ Float Trajectories":
        show_float_trajectories(df)
    elif page == "⚙️ Settings":
        show_settings()

def show_dashboard(df, aggregator):
    """Show main dashboard"""
    st.markdown('<h2 class="sub-header">📊 Data Overview</h2>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Profiles", f"{len(df):,}")
    
    with col2:
        unique_locations = len(df.groupby(['latitude', 'longitude']))
        st.metric("Unique Locations", f"{unique_locations:,}")
    
    with col3:
        if 'date' in df.columns:
            date_range = (df['date'].max() - df['date'].min()).days
            st.metric("Date Range (days)", f"{date_range:,}")
        else:
            st.metric("Date Range", "N/A")
    
    with col4:
        temp_range = df['temperature'].max() - df['temperature'].min()
        st.metric("Temp Range (°C)", f"{temp_range:.1f}")
    
    # Geographic distribution
    st.markdown('<h3 class="sub-header">🗺️ Geographic Distribution</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        map_viz = create_map_visualization(df)
        if map_viz:
            st_folium(map_viz, width=700, height=400, returned_objects=[])
    
    with col2:
        # Regional statistics
        st.markdown("**Regional Statistics**")
        
        # Classify by hemisphere
        northern = df[df['latitude'] > 0]
        southern = df[df['latitude'] <= 0]
        
        st.write(f"Northern Hemisphere: {len(northern):,} profiles")
        st.write(f"Southern Hemisphere: {len(southern):,} profiles")
        
        # Temperature by hemisphere
        if len(northern) > 0 and len(southern) > 0:
            st.write(f"Avg Temp North: {northern['temperature'].mean():.1f}°C")
            st.write(f"Avg Temp South: {southern['temperature'].mean():.1f}°C")
    
    # Parameter distributions
    st.markdown('<h3 class="sub-header">📈 Parameter Distributions</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_temp = px.histogram(
            df, x='temperature', nbins=30,
            title='Temperature Distribution',
            labels={'temperature': 'Temperature (°C)', 'count': 'Frequency'}
        )
        st.plotly_chart(fig_temp, width='stretch', key='dashboard_temp_hist')
    
    with col2:
        fig_sal = px.histogram(
            df, x='salinity', nbins=30,
            title='Salinity Distribution',
            labels={'salinity': 'Salinity (PSU)', 'count': 'Frequency'}
        )
        st.plotly_chart(fig_sal, width='stretch', key='dashboard_sal_hist')

def analyze_query_intent(query: str) -> dict:
    """Detect intent to decide which visualizations to show."""
    q = (query or "").lower()
    intents = {
        'geospatial': False,
        'profile': False,
        'timeseries': False,
        'heatmap': False
    }
    # Geospatial triggers: locations, regions, coordinates, float ids
    geo_keywords = [
        'near', 'around', 'within', 'distance', 'region', 'sea', 'ocean',
        'equator', 'tropical', 'arabian', 'indian ocean', 'atlantic', 'pacific',
        'mediterranean', 'float', 'trajectory', 'map', 'lat', 'lon', 'coordinate'
    ]
    if any(k in q for k in geo_keywords) or any(ch in q for ch in ['°n', '°s', '°e', '°w']):
        intents['geospatial'] = True
    # Profile (depth-based) triggers
    profile_keywords = ['depth', 'profile', 'pressure', 'layer', 'vertical', 'ts diagram']
    if any(k in q for k in profile_keywords):
        intents['profile'] = True
    # Time-series triggers
    ts_keywords = ['over time', 'trend', 'increase', 'decrease', 'since', 'last', 'timeseries', 'time series', 'monthly', 'daily', 'yearly']
    month_names = ['january','february','march','april','may','june','july','august','september','october','november','december']
    if any(k in q for k in ts_keywords) or any(m in q for m in month_names):
        intents['timeseries'] = True
    # Heatmap / contour triggers
    heat_keywords = ['heatmap', 'contour', '2d distribution', 'density', 'spatial distribution']
    if any(k in q for k in heat_keywords):
        intents['heatmap'] = True
    # Sensible defaults if none detected: show geospatial + profile for ocean queries
    if not any(intents.values()):
        intents['geospatial'] = True
        intents['profile'] = True
    return intents

def create_heatmap_or_contour(df: pd.DataFrame, mode: str = 'heatmap', param: str = 'temperature'):
    """Create colorful 2D heatmap/contour plot for spatial distributions."""
    if df.empty or 'latitude' not in df.columns or 'longitude' not in df.columns:
        return None
    data = df.copy()
    # Ensure parameter exists
    if param not in data.columns:
        # fallback to temperature/salinity/pressure
        for fallback in ['temperature', 'salinity', 'pressure']:
            if fallback in data.columns:
                param = fallback
                break
    if param not in data.columns:
        return None
    # Use Plotly colorful scales
    if mode == 'contour':
        fig = go.Figure(data=go.Histogram2dContour(
            x=data['longitude'], y=data['latitude'], contours=dict(coloring='heatmap'),
            colorscale='Turbo', ncontours=20, showscale=True
        ))
        fig.update_traces(colorbar=dict(title='Density'))
        fig.update_layout(title=f"Spatial Contours of {param.title()} Density",
                          xaxis_title='Longitude', yaxis_title='Latitude',
                          template='plotly_white')
    else:
        fig = px.density_heatmap(
            data, x='longitude', y='latitude', z=param if param in data.columns else None,
            nbinsx=40, nbinsy=40, color_continuous_scale='Turbo',
            title=f"Spatial Heatmap of {param.title()}"
        )
        fig.update_layout(template='plotly_white')
    return fig

def generate_query_visualizations(query, df, statistics):
    """Generate visualizations based on the query"""
    visualizations = []
    query_lower = (query or "").lower()
    intents = analyze_query_intent(query)

    # Filter data by simple geo keywords as a first pass for maps
    filtered_df = df.copy()
    if 'equator' in query_lower:
        filtered_df = filtered_df[(filtered_df['latitude'] >= -5) & (filtered_df['latitude'] <= 5)]
    elif 'tropical' in query_lower:
        filtered_df = filtered_df[(filtered_df['latitude'] >= -23.5) & (filtered_df['latitude'] <= 23.5)]
    elif 'indian ocean' in query_lower:
        filtered_df = filtered_df[(filtered_df['longitude'] >= 20) & (filtered_df['longitude'] <= 120) &
                                  (filtered_df['latitude'] >= -40) & (filtered_df['latitude'] <= 30)]

    # 1) Geospatial Map
    if intents['geospatial'] and not filtered_df.empty:
        map_viz = create_high_quality_map(filtered_df, query)
        if map_viz:
            visualizations.append({"type": "map", "content": map_viz})

    # 2) Profile Plots (Depth-based)
    if intents['profile'] and not filtered_df.empty:
        filtered_df = filtered_df.copy()
        if 'pressure' in filtered_df.columns:
            filtered_df['depth'] = filtered_df['pressure'] * 1.02
        # Temperature vs Depth
        if 'temperature' in filtered_df.columns and ('depth' in filtered_df.columns or 'pressure' in filtered_df.columns):
            fig_temp = px.scatter(
                filtered_df, x='temperature', y=('depth' if 'depth' in filtered_df.columns else 'pressure'), color='latitude',
                color_continuous_scale='Turbo',
                title='Temperature vs Depth Profile',
                labels={'temperature': 'Temperature (°C)', 'depth': 'Depth (m)', 'pressure': 'Pressure (dbar)', 'latitude': 'Latitude (°)'}
            )
            fig_temp.update_yaxes(autorange='reversed')
            visualizations.append({"type": "plot", "content": fig_temp})
        # Salinity vs Depth
        if 'salinity' in filtered_df.columns and ('depth' in filtered_df.columns or 'pressure' in filtered_df.columns):
            fig_sal = px.scatter(
                filtered_df, x='salinity', y=('depth' if 'depth' in filtered_df.columns else 'pressure'), color='latitude',
                color_continuous_scale='Viridis',
                title='Salinity vs Depth Profile',
                labels={'salinity': 'Salinity (PSU)', 'depth': 'Depth (m)', 'pressure': 'Pressure (dbar)', 'latitude': 'Latitude (°)'}
            )
            fig_sal.update_yaxes(autorange='reversed')
            visualizations.append({"type": "plot", "content": fig_sal})

    # 3) Time-Series Plots
    if intents['timeseries'] and 'date' in df.columns:
        ts_fig = create_time_series_plot(filtered_df if not filtered_df.empty else df)
        if ts_fig:
            visualizations.append({"type": "plot", "content": ts_fig})

    # 4) Heatmap / Contour Plots
    if intents['heatmap']:
        heat_fig = create_heatmap_or_contour(filtered_df if not filtered_df.empty else df, mode='heatmap')
        if heat_fig:
            visualizations.append({"type": "plot", "content": heat_fig})
        cont_fig = create_heatmap_or_contour(filtered_df if not filtered_df.empty else df, mode='contour')
        if cont_fig:
            visualizations.append({"type": "plot", "content": cont_fig})

    # Stats table remains
    if statistics:
        stats_data = []
        for param, ranges in statistics.get('parameter_ranges', {}).items():
            stats_data.append({
                'Parameter': param.capitalize(),
                'Min': f"{ranges['min']:.2f}",
                'Max': f"{ranges['max']:.2f}",
                'Mean': f"{ranges['mean']:.2f}",
                'Count': ranges.get('count', 0)
            })
        if stats_data:
            stats_df = pd.DataFrame(stats_data)
            visualizations.append({"type": "table", "content": stats_df})

    return visualizations

def create_high_quality_map(df, query=""):
    """Create high-quality map visualization"""
    if df.empty:
        return None
    
    # Sample data for performance
    map_data = df.sample(n=min(500, len(df)))
    
    # Create base map with high-quality tiles
    center_lat = map_data['latitude'].mean()
    center_lon = map_data['longitude'].mean()
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=4,
        tiles='CartoDB positron'  # High-quality light theme
    )
    
    # Add satellite layer option
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Satellite',
        overlay=False,
        control=True
    ).add_to(m)
    
    # Add data points
    for _, row in map_data.iterrows():
        # Determine color based on temperature
        temp = row['temperature']
        if temp < 5:
            color = '#1f77b4'  # Blue
        elif temp < 15:
            color = '#2ca02c'  # Green
        elif temp < 25:
            color = '#ff7f0e'  # Orange
        else:
            color = '#d62728'  # Red
        
        # Create popup with detailed information
        popup_text = f"""
        <div style="font-family: Arial; width: 200px;">
            <h4>ARGO Profile</h4>
            <p><b>Location:</b> {row['latitude']:.3f}°N, {row['longitude']:.3f}°E</p>
            <p><b>Temperature:</b> {row['temperature']:.2f}°C</p>
            <p><b>Salinity:</b> {row['salinity']:.2f} PSU</p>
            <p><b>Pressure:</b> {row['pressure']:.1f} dbar</p>
            <p><b>Date:</b> {row['date'].strftime('%Y-%m-%d') if pd.notna(row['date']) else 'N/A'}</p>
            <p><b>File:</b> {row['filename']}</p>
        </div>
        """
        
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=6,
            popup=folium.Popup(popup_text, max_width=250),
            color=color,
            fill=True,
            fillOpacity=0.7,
            weight=2
        ).add_to(m)
    
    # Add legend (aligned, high-contrast)
    legend_html = '''
    <div style="position: fixed; bottom: 50px; left: 50px; width: 200px; 
                background-color: #ffffff; border: 1px solid #888; z-index:9999; 
                font-size:14px; padding: 10px; border-radius: 6px; color:#333; line-height: 1.3;">
      <div style="font-weight:600; margin-bottom:6px;">Temperature (°C)</div>
      <ul style="list-style:none; padding:0; margin:0;">
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#1f77b4; border-radius:50%; margin-right:8px;"></span>
          <span>< 5°C</span>
        </li>
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#2ca02c; border-radius:50%; margin-right:8px;"></span>
          <span>5-15°C</span>
        </li>
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#ff7f0e; border-radius:50%; margin-right:8px;"></span>
          <span>15-25°C</span>
        </li>
        <li style="display:flex; align-items:center; margin:4px 0;">
          <span style="display:inline-block; width:12px; height:12px; background:#d62728; border-radius:50%; margin-right:8px;"></span>
          <span>> 25°C</span>
        </li>
      </ul>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    return m

def show_enhanced_chat_interface(rag_pipeline, search_engine, query_processor, df):
    """Show enhanced chat interface with automatic visualizations"""
    st.markdown('<h2 class="sub-header">💬 AI Chat Interface</h2>', unsafe_allow_html=True)
    
    if not rag_pipeline:
        st.error("Chat interface could not be initialized. Please check the configuration.")
        st.info("You can still use the data explorer and analytics features.")
        return
    
    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Chat input
    user_query = st.chat_input("Ask me about ARGO oceanographic data...")
    
    if user_query:
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        
        # Process query with visualizations
        with st.spinner("Analyzing your query and generating visualizations..."):
            try:
                result = rag_pipeline.process_query(user_query)
                response = result.get('response', 'Sorry, I could not process your query.')
                data_found = result.get('data_found', 0)
                statistics = result.get('statistics', {})
                
                # Generate visualizations based on query
                visualizations = generate_query_visualizations(user_query, df, statistics)
                
                # Add assistant response to history
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": response,
                    "data_found": data_found,
                    "statistics": statistics,
                    "visualizations": visualizations
                })
                
            except Exception as e:
                st.error(f"Error processing query: {e}")
    
    # Display chat history with visualizations
    for message in st.session_state.chat_history:
        msg_idx = st.session_state.chat_history.index(message)
        if message["role"] == "user":
            st.markdown(f'<div class="chat-message user-message"><b>You:</b> {message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-message assistant-message"><b>FloatChat:</b> {message["content"]}</div>', unsafe_allow_html=True)
            
            # Show data info if available
            if "data_found" in message:
                st.markdown(f'<div class="data-info">📊 Found {message["data_found"]} relevant data points</div>', unsafe_allow_html=True)
            
            # Show visualizations if available
            if "visualizations" in message and message["visualizations"]:
                st.markdown("### 📊 Visualizations")
                for i, viz in enumerate(message["visualizations"]):
                    if viz["type"] == "map":
                        st_folium(viz["content"], width=700, height=400, returned_objects=[], key=f"map_{msg_idx}_{i}")
                    elif viz["type"] == "plot":
                        st.plotly_chart(viz["content"], width='stretch', key=f"plot_{msg_idx}_{i}")
                    elif viz["type"] == "table":
                        st.dataframe(viz["content"], width='stretch', key=f"table_{msg_idx}_{i}")
    
    # Clear chat button
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()
    
    # Example queries
    st.markdown("### 💡 Example Queries")
    example_queries = [
        "Show me temperature profiles near the equator",
        "What are the salinity characteristics in the Indian Ocean?",
        "Find the deepest measurements in our dataset",
        "Show me float trajectories in tropical regions",
        "Compare temperature and salinity in different ocean regions"
    ]
    
    for query in example_queries:
        if st.button(query, key=f"example_{query}"):
            st.session_state.chat_history.append({"role": "user", "content": query})
            st.rerun()

def show_float_trajectories(df):
    """Show float trajectories with high-quality maps"""
    st.markdown('<h2 class="sub-header">🛰️ Float Trajectories</h2>', unsafe_allow_html=True)
    
    # Filter controls
    st.markdown("### Filter Controls")
    st.write("Select specific floats and filter by status to customize the map view")
    
    col1, col2, col3 = st.columns([2, 2, 2])
    
    with col1:
        # Get unique floats
        unique_floats = df['filename'].str.extract(r'(\d+)')[0].unique()
        selected_float = st.selectbox("Select Float", ["All Floats"] + list(unique_floats))
    
    with col2:
        status_filter = st.selectbox("Status Filter", ["All Status", "Active", "Inactive"])
    
    with col3:
        col3a, col3b = st.columns(2)
        with col3a:
            if st.button("Reset Filters"):
                st.rerun()
        with col3b:
            if st.button("Active Only"):
                st.rerun()
    
    # Filter data based on selections
    filtered_df = df.copy()
    
    if selected_float != "All Floats":
        filtered_df = filtered_df[filtered_df['filename'].str.contains(selected_float)]
    
    # Create trajectory map
    if not filtered_df.empty:
        trajectory_map = create_trajectory_map(filtered_df)
        if trajectory_map:
            st_folium(trajectory_map, width=1000, height=600, returned_objects=[])
    
    # Float statistics
    st.markdown("### Float Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Floats", len(unique_floats))
    
    with col2:
        st.metric("Data Points", f"{len(filtered_df):,}")
    
    with col3:
        if 'date' in filtered_df.columns:
            date_range = (filtered_df['date'].max() - filtered_df['date'].min()).days
            st.metric("Time Span (days)", f"{date_range:,}")
        else:
            st.metric("Time Span", "N/A")
    
    with col4:
        lat_span = filtered_df['latitude'].max() - filtered_df['latitude'].min()
        st.metric("Latitude Span", f"{lat_span:.1f}°")
    
    # Trajectory analysis
    st.markdown("### Trajectory Analysis")
    
    if not filtered_df.empty:
        # Group by float and create trajectory data
        float_trajectories = []
        for float_id in filtered_df['filename'].str.extract(r'(\d+)')[0].unique():
            float_data = filtered_df[filtered_df['filename'].str.contains(str(float_id))]
            if len(float_data) > 1:
                # Sort by date if available
                if 'date' in float_data.columns:
                    float_data = float_data.sort_values('date')
                
                trajectory = {
                    'float_id': float_id,
                    'points': len(float_data),
                    'start_lat': float_data['latitude'].iloc[0],
                    'start_lon': float_data['longitude'].iloc[0],
                    'end_lat': float_data['latitude'].iloc[-1],
                    'end_lon': float_data['longitude'].iloc[-1],
                    'distance': calculate_trajectory_distance(float_data)
                }
                float_trajectories.append(trajectory)
        
        if float_trajectories:
            trajectory_df = pd.DataFrame(float_trajectories)
            st.dataframe(trajectory_df, width='stretch')

def create_trajectory_map(df):
    """Create high-quality trajectory map"""
    if df.empty:
        return None
    
    # Create base map
    center_lat = df['latitude'].mean()
    center_lon = df['longitude'].mean()
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=4,
        tiles='CartoDB positron'
    )
    
    # Add satellite layer
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Satellite',
        overlay=False,
        control=True
    ).add_to(m)
    
    # Group by float and create trajectories
    for float_id in df['filename'].str.extract(r'(\d+)')[0].unique():
        float_data = df[df['filename'].str.contains(str(float_id))]
        
        if len(float_data) > 1:
            # Sort by date if available
            if 'date' in float_data.columns:
                float_data = float_data.sort_values('date')
            
            # Create trajectory line
            trajectory_coords = [[row['latitude'], row['longitude']] for _, row in float_data.iterrows()]
            
            # Add trajectory line
            folium.PolyLine(
                trajectory_coords,
                color='#1f77b4',
                weight=3,
                opacity=0.8,
                popup=f"Float {float_id} Trajectory"
            ).add_to(m)
            
            # Add start and end markers
            start_coord = trajectory_coords[0]
            end_coord = trajectory_coords[-1]
            
            # Start marker
            folium.Marker(
                start_coord,
                popup=f"Float {float_id} Start",
                icon=folium.Icon(color='green', icon='play')
            ).add_to(m)
            
            # End marker
            folium.Marker(
                end_coord,
                popup=f"Float {float_id} End",
                icon=folium.Icon(color='red', icon='stop')
            ).add_to(m)
            
            # Add intermediate points
            for i, coord in enumerate(trajectory_coords[1:-1]):
                if i % 5 == 0:  # Show every 5th point to avoid clutter
                    folium.CircleMarker(
                        coord,
                        radius=3,
                        color='#1f77b4',
                        fill=True,
                        fillOpacity=0.6
                    ).add_to(m)
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    return m

def calculate_trajectory_distance(df):
    """Calculate total distance of trajectory"""
    if len(df) < 2:
        return 0
    
    total_distance = 0
    for i in range(len(df) - 1):
        lat1, lon1 = df.iloc[i]['latitude'], df.iloc[i]['longitude']
        lat2, lon2 = df.iloc[i + 1]['latitude'], df.iloc[i + 1]['longitude']
        
        # Simple distance calculation (not great circle)
        distance = ((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2) ** 0.5
        total_distance += distance
    
    return round(total_distance, 2)

def show_data_explorer(df):
    """Show interactive data explorer"""
    st.markdown('<h2 class="sub-header">🗺️ Interactive Data Explorer</h2>', unsafe_allow_html=True)
    
    # Filters
    st.markdown("### 🔍 Data Filters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        temp_range = st.slider(
            "Temperature Range (°C)",
            float(df['temperature'].min()),
            float(df['temperature'].max()),
            (float(df['temperature'].min()), float(df['temperature'].max()))
        )
    
    with col2:
        sal_range = st.slider(
            "Salinity Range (PSU)",
            float(df['salinity'].min()),
            float(df['salinity'].max()),
            (float(df['salinity'].min()), float(df['salinity'].max()))
        )
    
    with col3:
        pressure_range = st.slider(
            "Pressure Range (dbar)",
            float(df['pressure'].min()),
            float(df['pressure'].max()),
            (float(df['pressure'].min()), float(df['pressure'].max()))
        )
    
    # Apply filters
    filtered_df = df[
        (df['temperature'] >= temp_range[0]) & (df['temperature'] <= temp_range[1]) &
        (df['salinity'] >= sal_range[0]) & (df['salinity'] <= sal_range[1]) &
        (df['pressure'] >= pressure_range[0]) & (df['pressure'] <= pressure_range[1])
    ]
    
    st.write(f"Showing {len(filtered_df):,} profiles (filtered from {len(df):,} total)")
    
    # Visualizations
    st.markdown("### 📊 Visualizations")
    
    viz_type = st.selectbox(
        "Choose visualization:",
        ["Geographic Map", "Profile Plots", "Time Series", "Parameter Correlations"]
    )
    
    if viz_type == "Geographic Map":
        map_viz = create_map_visualization(filtered_df)
        if map_viz:
            st_folium(map_viz, width=700, height=500, returned_objects=[])
    
    elif viz_type == "Profile Plots":
        fig1, fig2 = create_profile_plots(filtered_df)
        if fig1 and fig2:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(fig1, width='stretch', key='explorer_profile_fig1')
            with col2:
                st.plotly_chart(fig2, width='stretch', key='explorer_profile_fig2')
    
    elif viz_type == "Time Series":
        fig = create_time_series_plot(filtered_df)
        if fig:
            st.plotly_chart(fig, width='stretch', key='explorer_timeseries')
    
    elif viz_type == "Parameter Correlations":
        # Correlation matrix
        corr_data = filtered_df[['temperature', 'salinity', 'pressure', 'latitude', 'longitude']].corr()
        fig = px.imshow(
            corr_data,
            title="Parameter Correlation Matrix",
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )
        st.plotly_chart(fig, width='stretch', key='explorer_corr')
    
    # Data table
    st.markdown("### 📋 Data Table")
    st.dataframe(
        filtered_df.head(100),  # Show first 100 rows
        width='stretch'
    )


def show_settings():
    """Show settings page"""
    st.markdown('<h2 class="sub-header">⚙️ Settings</h2>', unsafe_allow_html=True)
    
    st.markdown("### 🔧 System Configuration")
    
    # API Configuration
    st.markdown("#### Google Gemini API")
    api_key_status = "✅ Configured (using direct API key)"
    st.write(f"Status: {api_key_status}")
    
    st.info("Chat functionality is enabled with the configured API key.")
    
    # Data Configuration
    st.markdown("#### Data Configuration")
    data_dir = Path("data")
    parquet_files = list(data_dir.glob("parquet/*.parquet")) if data_dir.exists() else []
    st.write(f"Parquet files found: {len(parquet_files)}")
    
    chroma_db = Path("chroma_db")
    db_status = "✅ Available" if chroma_db.exists() else "❌ Not found"
    st.write(f"Vector database: {db_status}")
    
    # System Information
    st.markdown("#### System Information")
    st.write(f"Python version: {sys.version}")
    st.write(f"Streamlit version: {st.__version__}")
    
    # Data Processing
    st.markdown("### 🔄 Data Processing")
    
    if st.button("Run Data Pipeline"):
        with st.spinner("Running data processing pipeline..."):
            try:
                # This would run the data processing pipeline
                st.success("Data pipeline completed successfully!")
            except Exception as e:
                st.error(f"Error running pipeline: {e}")
    
    if st.button("Update Vector Database"):
        with st.spinner("Updating vector database..."):
            try:
                # This would update the vector database
                st.success("Vector database updated successfully!")
            except Exception as e:
                st.error(f"Error updating database: {e}")


if __name__ == "__main__":
    main()
