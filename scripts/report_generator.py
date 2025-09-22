import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json
import os
from typing import Dict, List, Optional, Tuple
import logging
from jinja2 import Template

class ReportGenerator:
    """Generate comprehensive reports and summaries for ARGO data analysis"""
    
    def __init__(self, data_dir: str = "data", reports_dir: str = "reports"):
        self.data_dir = data_dir
        self.reports_dir = reports_dir
        self.logger = logging.getLogger(__name__)
        
        # Create reports directory
        os.makedirs(reports_dir, exist_ok=True)
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def generate_data_summary_report(self, data: pd.DataFrame, 
                                   title: str = "ARGO Data Summary") -> str:
        """Generate a comprehensive data summary report"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_filename = f"data_summary_{timestamp}.html"
            report_path = os.path.join(self.reports_dir, report_filename)
            
            # Calculate statistics
            stats = self._calculate_data_statistics(data)
            
            # Generate plots
            plots = self._generate_summary_plots(data)
            
            # Create HTML report
            html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>{{ title }}</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .header { background-color: #2c3e50; color: white; padding: 20px; border-radius: 5px; }
        .section { margin: 20px 0; padding: 15px; border-left: 4px solid #3498db; }
        .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }
        .stat-card { background: #f8f9fa; padding: 15px; border-radius: 5px; text-align: center; }
        .plot-container { text-align: center; margin: 20px 0; }
        table { width: 100%; border-collapse: collapse; margin: 10px 0; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
    </style>
</head>
<body>
    <div class="header">
        <h1>{{ title }}</h1>
        <p>Generated on {{ timestamp }}</p>
    </div>
    
    <div class="section">
        <h2>Dataset Overview</h2>
        <div class="stats-grid">
            <div class="stat-card">
                <h3>{{ stats.total_profiles }}</h3>
                <p>Total Profiles</p>
            </div>
            <div class="stat-card">
                <h3>{{ stats.unique_floats }}</h3>
                <p>Unique Floats</p>
            </div>
            <div class="stat-card">
                <h3>{{ stats.date_range }}</h3>
                <p>Date Range</p>
            </div>
            <div class="stat-card">
                <h3>{{ stats.geographic_coverage }}</h3>
                <p>Geographic Coverage</p>
            </div>
        </div>
    </div>
    
    <div class="section">
        <h2>Parameter Statistics</h2>
        <table>
            <tr><th>Parameter</th><th>Mean</th><th>Std Dev</th><th>Min</th><th>Max</th><th>Count</th></tr>
            {% for param, values in stats.parameters.items() %}
            <tr>
                <td>{{ param }}</td>
                <td>{{ "%.3f"|format(values.mean) }}</td>
                <td>{{ "%.3f"|format(values.std) }}</td>
                <td>{{ "%.3f"|format(values.min) }}</td>
                <td>{{ "%.3f"|format(values.max) }}</td>
                <td>{{ values.count }}</td>
            </tr>
            {% endfor %}
        </table>
    </div>
    
    <div class="section">
        <h2>Data Quality Assessment</h2>
        <p><strong>Completeness:</strong> {{ "%.1f"|format(stats.completeness) }}%</p>
        <p><strong>Missing Values:</strong> {{ stats.missing_values }} ({{ "%.2f"|format(stats.missing_percentage) }}%)</p>
        <p><strong>Outliers Detected:</strong> {{ stats.outliers_count }}</p>
    </div>
    
    <div class="section">
        <h2>Temporal Distribution</h2>
        <div class="plot-container">
            <img src="{{ plots.temporal_plot }}" alt="Temporal Distribution" style="max-width: 100%;">
        </div>
    </div>
    
    <div class="section">
        <h2>Spatial Distribution</h2>
        <div class="plot-container">
            <img src="{{ plots.spatial_plot }}" alt="Spatial Distribution" style="max-width: 100%;">
        </div>
    </div>
    
    <div class="section">
        <h2>Parameter Correlations</h2>
        <div class="plot-container">
            <img src="{{ plots.correlation_plot }}" alt="Parameter Correlations" style="max-width: 100%;">
        </div>
    </div>
</body>
</html>
            """
            
            template = Template(html_template)
            html_content = template.render(
                title=title,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                stats=stats,
                plots=plots
            )
            
            with open(report_path, 'w') as f:
                f.write(html_content)
            
            self.logger.info(f"Data summary report generated: {report_path}")
            return report_path
            
        except Exception as e:
            self.logger.error(f"Error generating data summary report: {e}")
            raise
    
    def _calculate_data_statistics(self, data: pd.DataFrame) -> object:
        """Calculate comprehensive statistics for the dataset"""
        class DataStats:
            pass
        
        stats = DataStats()
        
        # Basic counts
        stats.total_profiles = len(data)
        stats.unique_floats = data['float_id'].nunique() if 'float_id' in data.columns else 'N/A'
        
        # Date range
        if 'date' in data.columns:
            date_col = pd.to_datetime(data['date'])
            stats.date_range = f"{date_col.min().strftime('%Y-%m-%d')} to {date_col.max().strftime('%Y-%m-%d')}"
        else:
            stats.date_range = 'N/A'
        
        # Geographic coverage
        if 'latitude' in data.columns and 'longitude' in data.columns:
            lat_range = data['latitude'].max() - data['latitude'].min()
            lon_range = data['longitude'].max() - data['longitude'].min()
            stats.geographic_coverage = f"{lat_range:.1f}° × {lon_range:.1f}°"
        else:
            stats.geographic_coverage = 'N/A'
        
        # Parameter statistics
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        stats.parameters = {}
        
        for col in numeric_columns:
            if col not in ['float_id', 'profile_id']:
                param_stats = {
                    'mean': data[col].mean(),
                    'std': data[col].std(),
                    'min': data[col].min(),
                    'max': data[col].max(),
                    'count': data[col].count()
                }
                stats.parameters[col] = type('obj', (object,), param_stats)
        
        # Data quality metrics
        total_cells = data.size
        missing_cells = data.isnull().sum().sum()
        stats.missing_values = missing_cells
        stats.missing_percentage = (missing_cells / total_cells) * 100
        stats.completeness = 100 - stats.missing_percentage
        
        # Outlier detection (simple IQR method)
        outliers_count = 0
        for col in numeric_columns:
            if col not in ['float_id', 'profile_id']:
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = data[(data[col] < (Q1 - 1.5 * IQR)) | (data[col] > (Q3 + 1.5 * IQR))]
                outliers_count += len(outliers)
        
        stats.outliers_count = outliers_count
        
        return stats
    
    def _generate_summary_plots(self, data: pd.DataFrame) -> object:
        """Generate summary plots for the report"""
        class Plots:
            pass
        
        plots = Plots()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Temporal distribution plot
        if 'date' in data.columns:
            plt.figure(figsize=(12, 6))
            date_col = pd.to_datetime(data['date'])
            date_col.hist(bins=50, alpha=0.7)
            plt.title('Temporal Distribution of Profiles')
            plt.xlabel('Date')
            plt.ylabel('Number of Profiles')
            plt.xticks(rotation=45)
            plt.tight_layout()
            temporal_plot_path = os.path.join(self.reports_dir, f'temporal_dist_{timestamp}.png')
            plt.savefig(temporal_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            plots.temporal_plot = os.path.basename(temporal_plot_path)
        else:
            plots.temporal_plot = None
        
        # Spatial distribution plot
        if 'latitude' in data.columns and 'longitude' in data.columns:
            plt.figure(figsize=(12, 8))
            plt.scatter(data['longitude'], data['latitude'], alpha=0.6, s=20)
            plt.title('Spatial Distribution of Profiles')
            plt.xlabel('Longitude')
            plt.ylabel('Latitude')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            spatial_plot_path = os.path.join(self.reports_dir, f'spatial_dist_{timestamp}.png')
            plt.savefig(spatial_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            plots.spatial_plot = os.path.basename(spatial_plot_path)
        else:
            plots.spatial_plot = None
        
        # Correlation matrix
        numeric_data = data.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 1:
            plt.figure(figsize=(10, 8))
            correlation_matrix = numeric_data.corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, fmt='.2f')
            plt.title('Parameter Correlations')
            plt.tight_layout()
            correlation_plot_path = os.path.join(self.reports_dir, f'correlations_{timestamp}.png')
            plt.savefig(correlation_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            plots.correlation_plot = os.path.basename(correlation_plot_path)
        else:
            plots.correlation_plot = None
        
        return plots
    
    def generate_query_report(self, query_text: str, results: Dict, 
                            analysis_results: Optional[Dict] = None) -> str:
        """Generate a report for specific query results"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_filename = f"query_report_{timestamp}.html"
            report_path = os.path.join(self.reports_dir, report_filename)
            
            # Convert results to DataFrame if needed
            if 'profiles' in results:
                df = pd.DataFrame(results['profiles'])
            else:
                df = pd.DataFrame(results)
            
            # Generate summary statistics
            stats = self._calculate_data_statistics(df)
            
            # Create HTML report
            html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Query Results Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .header { background-color: #27ae60; color: white; padding: 20px; border-radius: 5px; }
        .query-box { background-color: #ecf0f1; padding: 15px; border-radius: 5px; margin: 20px 0; }
        .section { margin: 20px 0; padding: 15px; border-left: 4px solid #27ae60; }
        .results-summary { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }
        .result-card { background: #f8f9fa; padding: 15px; border-radius: 5px; text-align: center; }
        table { width: 100%; border-collapse: collapse; margin: 10px 0; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
    </style>
</head>
<body>
    <div class="header">
        <h1>Query Results Report</h1>
        <p>Generated on {{ timestamp }}</p>
    </div>
    
    <div class="query-box">
        <h3>Query:</h3>
        <p><em>"{{ query_text }}"</em></p>
    </div>
    
    <div class="section">
        <h2>Results Summary</h2>
        <div class="results-summary">
            <div class="result-card">
                <h3>{{ results_count }}</h3>
                <p>Results Found</p>
            </div>
            <div class="result-card">
                <h3>{{ processing_time }}</h3>
                <p>Processing Time</p>
            </div>
            <div class="result-card">
                <h3>{{ data_quality }}</h3>
                <p>Data Quality</p>
            </div>
        </div>
    </div>
    
    {% if analysis_results %}
    <div class="section">
        <h2>Analysis Results</h2>
        <p>{{ analysis_results.summary }}</p>
        {% if analysis_results.insights %}
        <h3>Key Insights:</h3>
        <ul>
        {% for insight in analysis_results.insights %}
            <li>{{ insight }}</li>
        {% endfor %}
        </ul>
        {% endif %}
    </div>
    {% endif %}
    
    <div class="section">
        <h2>Data Preview</h2>
        {{ data_table | safe }}
    </div>
</body>
</html>
            """
            
            # Prepare data table
            data_table = df.head(10).to_html(classes='table', table_id='data-preview')
            
            template = Template(html_template)
            html_content = template.render(
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                query_text=query_text,
                results_count=len(df),
                processing_time=results.get('processing_time', 'N/A'),
                data_quality=f"{stats.completeness:.1f}%",
                analysis_results=analysis_results,
                data_table=data_table
            )
            
            with open(report_path, 'w') as f:
                f.write(html_content)
            
            self.logger.info(f"Query report generated: {report_path}")
            return report_path
            
        except Exception as e:
            self.logger.error(f"Error generating query report: {e}")
            raise

# Example usage
if __name__ == "__main__":
    # Initialize report generator
    reporter = ReportGenerator()
    
    # Create sample data
    sample_data = pd.DataFrame({
        'float_id': range(1, 101),
        'latitude': np.random.uniform(-60, 60, 100),
        'longitude': np.random.uniform(-180, 180, 100),
        'temperature': np.random.normal(15, 5, 100),
        'salinity': np.random.normal(34, 2, 100),
        'pressure': np.random.uniform(0, 2000, 100),
        'date': pd.date_range('2024-01-01', periods=100, freq='D')
    })
    
    # Generate summary report
    try:
        report_path = reporter.generate_data_summary_report(sample_data, "Test ARGO Data Summary")
        print(f"Report generated: {report_path}")
    except Exception as e:
        print(f"Report generation failed: {e}")
