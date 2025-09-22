import pandas as pd
import xarray as xr
import numpy as np
import os
from datetime import datetime
import json
import zipfile
from typing import Dict, List, Optional, Union
import logging

class DataExporter:
    """Comprehensive data export functionality for ARGO oceanographic data"""
    
    def __init__(self, data_dir: str = "data", export_dir: str = "exports"):
        self.data_dir = data_dir
        self.export_dir = export_dir
        self.logger = logging.getLogger(__name__)
        
        # Create export directory if it doesn't exist
        os.makedirs(export_dir, exist_ok=True)
        
    def export_to_csv(self, data: Union[pd.DataFrame, xr.Dataset], 
                     filename: str, metadata: Optional[Dict] = None) -> str:
        """Export data to CSV format with optional metadata"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_filename = f"{filename}_{timestamp}.csv"
            csv_path = os.path.join(self.export_dir, csv_filename)
            
            if isinstance(data, xr.Dataset):
                # Convert xarray Dataset to DataFrame
                df = data.to_dataframe().reset_index()
            else:
                df = data.copy()
            
            # Add metadata as comments if provided
            if metadata:
                metadata_str = "\n".join([f"# {k}: {v}" for k, v in metadata.items()])
                with open(csv_path, 'w') as f:
                    f.write(f"# ARGO Data Export - {datetime.now().isoformat()}\n")
                    f.write(f"{metadata_str}\n")
                    f.write("# Data begins below\n")
                    df.to_csv(f, index=False)
            else:
                df.to_csv(csv_path, index=False)
            
            self.logger.info(f"Data exported to CSV: {csv_path}")
            return csv_path
            
        except Exception as e:
            self.logger.error(f"Error exporting to CSV: {e}")
            raise
    
    def export_to_netcdf(self, data: Union[xr.Dataset, pd.DataFrame], 
                        filename: str, metadata: Optional[Dict] = None) -> str:
        """Export data to NetCDF format"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            nc_filename = f"{filename}_{timestamp}.nc"
            nc_path = os.path.join(self.export_dir, nc_filename)
            
            if isinstance(data, pd.DataFrame):
                # Convert DataFrame to xarray Dataset
                ds = xr.Dataset.from_dataframe(data)
            else:
                ds = data.copy()
            
            # Add metadata attributes
            if metadata:
                ds.attrs.update(metadata)
            
            # Add standard attributes
            ds.attrs.update({
                'title': 'ARGO Oceanographic Data Export',
                'institution': 'FloatChat AI System',
                'source': 'ARGO Float Network',
                'history': f'Created on {datetime.now().isoformat()}',
                'conventions': 'CF-1.6'
            })
            
            # Save to NetCDF
            ds.to_netcdf(nc_path)
            
            self.logger.info(f"Data exported to NetCDF: {nc_path}")
            return nc_path
            
        except Exception as e:
            self.logger.error(f"Error exporting to NetCDF: {e}")
            raise
    
    def export_to_json(self, data: Union[Dict, List, pd.DataFrame], 
                      filename: str, metadata: Optional[Dict] = None) -> str:
        """Export data to JSON format"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            json_filename = f"{filename}_{timestamp}.json"
            json_path = os.path.join(self.export_dir, json_filename)
            
            if isinstance(data, pd.DataFrame):
                data_dict = data.to_dict('records')
            else:
                data_dict = data
            
            export_data = {
                'metadata': metadata or {},
                'export_info': {
                    'timestamp': datetime.now().isoformat(),
                    'source': 'FloatChat AI System',
                    'format': 'JSON'
                },
                'data': data_dict
            }
            
            with open(json_path, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
            
            self.logger.info(f"Data exported to JSON: {json_path}")
            return json_path
            
        except Exception as e:
            self.logger.error(f"Error exporting to JSON: {e}")
            raise
    
    def export_query_results(self, query_results: Dict, query_text: str, 
                           formats: List[str] = ['csv', 'json']) -> Dict[str, str]:
        """Export query results in multiple formats"""
        exported_files = {}
        
        try:
            # Prepare metadata
            metadata = {
                'query': query_text,
                'timestamp': datetime.now().isoformat(),
                'num_results': len(query_results.get('profiles', [])),
                'source': 'ARGO Float Network'
            }
            
            # Convert results to DataFrame for easier export
            if 'profiles' in query_results:
                df = pd.DataFrame(query_results['profiles'])
                
                for format_type in formats:
                    if format_type.lower() == 'csv':
                        file_path = self.export_to_csv(df, 'query_results', metadata)
                        exported_files['csv'] = file_path
                    elif format_type.lower() == 'json':
                        file_path = self.export_to_json(query_results, 'query_results', metadata)
                        exported_files['json'] = file_path
                    elif format_type.lower() == 'netcdf':
                        file_path = self.export_to_netcdf(df, 'query_results', metadata)
                        exported_files['netcdf'] = file_path
            
            return exported_files
            
        except Exception as e:
            self.logger.error(f"Error exporting query results: {e}")
            raise
    
    def create_data_package(self, files: List[str], package_name: str) -> str:
        """Create a ZIP package containing multiple exported files"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_filename = f"{package_name}_{timestamp}.zip"
            zip_path = os.path.join(self.export_dir, zip_filename)
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in files:
                    if os.path.exists(file_path):
                        arcname = os.path.basename(file_path)
                        zipf.write(file_path, arcname)
                
                # Add README file
                readme_content = f"""
ARGO Data Export Package
========================

Generated: {datetime.now().isoformat()}
Source: FloatChat AI System
Package: {package_name}

Files included:
{chr(10).join([f"- {os.path.basename(f)}" for f in files if os.path.exists(f)])}

For more information about ARGO data, visit:
https://argo.ucsd.edu/
"""
                zipf.writestr("README.txt", readme_content)
            
            self.logger.info(f"Data package created: {zip_path}")
            return zip_path
            
        except Exception as e:
            self.logger.error(f"Error creating data package: {e}")
            raise
    
    def export_visualization_data(self, viz_data: Dict, viz_type: str) -> str:
        """Export data used for visualizations"""
        try:
            filename = f"visualization_{viz_type}"
            metadata = {
                'visualization_type': viz_type,
                'data_points': len(viz_data.get('data', [])),
                'parameters': viz_data.get('parameters', [])
            }
            
            return self.export_to_json(viz_data, filename, metadata)
            
        except Exception as e:
            self.logger.error(f"Error exporting visualization data: {e}")
            raise
    
    def get_export_summary(self) -> Dict:
        """Get summary of all exported files"""
        try:
            export_files = []
            total_size = 0
            
            for filename in os.listdir(self.export_dir):
                file_path = os.path.join(self.export_dir, filename)
                if os.path.isfile(file_path):
                    file_size = os.path.getsize(file_path)
                    file_info = {
                        'filename': filename,
                        'size_bytes': file_size,
                        'size_mb': round(file_size / (1024 * 1024), 2),
                        'created': datetime.fromtimestamp(os.path.getctime(file_path)).isoformat(),
                        'format': filename.split('.')[-1].upper()
                    }
                    export_files.append(file_info)
                    total_size += file_size
            
            return {
                'total_files': len(export_files),
                'total_size_mb': round(total_size / (1024 * 1024), 2),
                'files': sorted(export_files, key=lambda x: x['created'], reverse=True)
            }
            
        except Exception as e:
            self.logger.error(f"Error getting export summary: {e}")
            return {'error': str(e)}

# Example usage and testing
if __name__ == "__main__":
    # Initialize exporter
    exporter = DataExporter()
    
    # Create sample data for testing
    sample_data = pd.DataFrame({
        'float_id': [1, 2, 3, 4, 5],
        'latitude': [45.5, 46.2, 44.8, 45.9, 46.1],
        'longitude': [-125.3, -124.8, -125.7, -125.1, -124.9],
        'temperature': [15.2, 14.8, 15.5, 15.1, 14.9],
        'salinity': [34.2, 34.1, 34.3, 34.2, 34.1],
        'pressure': [10.5, 12.3, 9.8, 11.2, 10.9]
    })
    
    metadata = {
        'region': 'North Pacific',
        'date_range': '2024-01-01 to 2024-12-31',
        'parameters': ['temperature', 'salinity', 'pressure']
    }
    
    # Test exports
    try:
        csv_file = exporter.export_to_csv(sample_data, 'test_data', metadata)
        json_file = exporter.export_to_json(sample_data, 'test_data', metadata)
        
        # Create data package
        package_file = exporter.create_data_package([csv_file, json_file], 'test_package')
        
        # Get summary
        summary = exporter.get_export_summary()
        print("Export Summary:", json.dumps(summary, indent=2))
        
    except Exception as e:
        print(f"Export test failed: {e}")
