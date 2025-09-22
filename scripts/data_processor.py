"""
FloatChat Data Processing Pipeline
Processes ARGO NetCDF files and converts them to structured formats
"""

import os
import requests
import xarray as xr
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import List, Dict, Any
from urllib.parse import urljoin
import re
import json

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ArgoDataProcessor:
    """Process ARGO NetCDF files from IFREMER data sources"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.parquet_dir = self.data_dir / "parquet"
        
        # Create directories
        for dir_path in [self.raw_dir, self.processed_dir, self.parquet_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def discover_float_folders(self, base_urls: List[str], max_floats: int = 20) -> List[Dict[str, Any]]:
        """Discover complete float folders from ARGO data sources"""
        float_folders = []
        
        for base_url in base_urls:
            try:
                logger.info(f"Discovering float folders from {base_url}")
                
                # Get the list of float directories
                float_dirs = self._get_float_directories(base_url)
                logger.info(f"Found {len(float_dirs)} float directories")
                
                # Process each float directory to get all files
                for float_dir in float_dirs[:max_floats]:
                    float_url = urljoin(base_url, float_dir + "/")
                    nc_files = self._get_netcdf_files_from_float(float_url)
                    
                    if nc_files:  # Only add floats that have files
                        float_folders.append({
                            'float_id': float_dir,
                            'float_url': float_url,
                            'files': nc_files,
                            'file_count': len(nc_files)
                        })
                        
                        if len(float_folders) >= max_floats:
                            break
                    
            except Exception as e:
                logger.error(f"Error discovering float folders from {base_url}: {e}")
        
        logger.info(f"Discovered {len(float_folders)} complete float folders")
        return float_folders
    
    def _get_float_directories(self, base_url: str) -> List[str]:
        """Get list of float directories from base URL"""
        try:
            response = requests.get(base_url, timeout=30)
            response.raise_for_status()
            
            # Parse HTML to find directory links (ending with /)
            content = response.text
            dir_pattern = r'href="([^"]*/\s*)"'
            matches = re.findall(dir_pattern, content)
            
            # Filter out parent directory and other non-float directories
            float_dirs = []
            for match in matches:
                dir_name = match.strip().rstrip('/')
                # ARGO float IDs are typically 7-digit numbers
                if re.match(r'^\d{7}$', dir_name):
                    float_dirs.append(dir_name)
            
            return sorted(float_dirs)
            
        except Exception as e:
            logger.error(f"Error getting float directories from {base_url}: {e}")
            return []
    
    def _get_netcdf_files_from_float(self, float_url: str) -> List[str]:
        """Get NetCDF files from a specific float directory"""
        try:
            response = requests.get(float_url, timeout=30)
            response.raise_for_status()
            
            # Parse HTML to find .nc files
            content = response.text
            nc_pattern = r'href="([^"]*\.nc)"'
            matches = re.findall(nc_pattern, content)
            
            # Convert relative URLs to absolute URLs
            nc_files = []
            for match in matches:
                if not match.startswith('http'):
                    file_url = urljoin(float_url, match)
                else:
                    file_url = match
                nc_files.append(file_url)
            
            return nc_files
            
        except Exception as e:
            logger.error(f"Error getting NetCDF files from {float_url}: {e}")
            return []
    
    def download_netcdf_file(self, url: str) -> Path:
        """Download a single NetCDF file"""
        filename = url.split('/')[-1]
        local_path = self.raw_dir / filename
        
        if local_path.exists():
            logger.info(f"File {filename} already exists, skipping download")
            return local_path
        
        try:
            logger.info(f"Downloading {filename}")
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
            
            with open(local_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            logger.info(f"Downloaded {filename}")
            return local_path
            
        except Exception as e:
            logger.error(f"Error downloading {url}: {e}")
            return None
    
    def process_netcdf_file(self, file_path: Path) -> Dict[str, Any]:
        """Process a single NetCDF file and extract metadata"""
        try:
            # Open NetCDF file with xarray
            ds = xr.open_dataset(file_path)
            
            # Extract basic metadata
            metadata = {
                'filename': file_path.name,
                'file_path': str(file_path),
                'variables': list(ds.variables.keys()),
                'dimensions': dict(ds.sizes),  # Use sizes instead of dims
                'global_attrs': dict(ds.attrs),
                'data_summary': {}
            }
            
            # Extract key oceanographic variables
            key_vars = ['TEMP', 'PSAL', 'PRES', 'LATITUDE', 'LONGITUDE', 'JULD']
            available_vars = [var for var in key_vars if var in ds.variables]
            
            for var in available_vars:
                var_data = ds[var]
                # Helper function to safely convert to float
                def safe_float_summary(value):
                    if value is None or pd.isna(value):
                        return None
                    try:
                        return float(value)
                    except (ValueError, TypeError):
                        return None
                
                metadata['data_summary'][var] = {
                    'shape': var_data.shape,
                    'dtype': str(var_data.dtype),
                    'min': safe_float_summary(var_data.min().values) if var_data.size > 0 else None,
                    'max': safe_float_summary(var_data.max().values) if var_data.size > 0 else None,
                    'mean': safe_float_summary(var_data.mean().values) if var_data.size > 0 else None,
                    'units': var_data.attrs.get('units', ''),
                    'long_name': var_data.attrs.get('long_name', '')
                }
            
            # Convert to DataFrame for easier processing
            df_data = []
            
            if all(var in ds.variables for var in ['TEMP', 'PSAL', 'PRES']):
                # Extract profile data
                n_prof = ds.sizes.get('N_PROF', 1)
                n_levels = ds.sizes.get('N_LEVELS', 1)
                for i in range(n_prof):
                    for j in range(n_levels):
                        try:
                            # Helper function to safely convert to float
                            def safe_float(value):
                                if value is None or pd.isna(value):
                                    return None
                                try:
                                    return float(value)
                                except (ValueError, TypeError):
                                    return None
                            
                            row = {
                                'profile_id': i,
                                'level': j,
                                'temperature': safe_float(ds['TEMP'][i, j].values) if 'TEMP' in ds else None,
                                'salinity': safe_float(ds['PSAL'][i, j].values) if 'PSAL' in ds else None,
                                'pressure': safe_float(ds['PRES'][i, j].values) if 'PRES' in ds else None,
                                'latitude': safe_float(ds['LATITUDE'][i].values) if 'LATITUDE' in ds else None,
                                'longitude': safe_float(ds['LONGITUDE'][i].values) if 'LONGITUDE' in ds else None,
                                'date': pd.to_datetime(ds['JULD'][i].values) if 'JULD' in ds else None,
                                'filename': file_path.name
                            }
                            
                            # Only add valid data points
                            if any(v is not None and not np.isnan(v) for v in [row['temperature'], row['salinity'], row['pressure']]):
                                df_data.append(row)
                                
                        except Exception as e:
                            continue
            
            # Create DataFrame
            df = pd.DataFrame(df_data)
            
            # Save as Parquet
            if not df.empty:
                parquet_path = self.parquet_dir / f"{file_path.stem}.parquet"
                df.to_parquet(parquet_path, index=False)
                metadata['parquet_path'] = str(parquet_path)
                metadata['record_count'] = len(df)
            
            ds.close()
            return metadata
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            return None
    
    def process_all_float_folders(self, base_urls: List[str], max_floats: int = 20) -> List[Dict[str, Any]]:
        """Process complete float folders from the data sources"""
        # Discover float folders
        float_folders = self.discover_float_folders(base_urls, max_floats)
        
        processed_metadata = []
        
        for float_folder in float_folders:
            float_id = float_folder['float_id']
            files = float_folder['files']
            
            logger.info(f"Processing float {float_id} with {len(files)} files")
            
            # Create float directory
            float_dir = self.raw_dir / float_id
            float_dir.mkdir(exist_ok=True)
            
            float_metadata = {
                'float_id': float_id,
                'float_url': float_folder['float_url'],
                'total_files': len(files),
                'processed_files': 0,
                'files': []
            }
            
            # Download and process all files in this float folder
            for file_url in files:
                # Download file to float-specific directory
                filename = file_url.split('/')[-1]
                local_path = float_dir / filename
                
                if not local_path.exists():
                    try:
                        logger.info(f"Downloading {filename} for float {float_id}")
                        response = requests.get(file_url, stream=True, timeout=60)
                        response.raise_for_status()
                        
                        with open(local_path, 'wb') as f:
                            for chunk in response.iter_content(chunk_size=8192):
                                f.write(chunk)
                        
                        logger.info(f"Downloaded {filename}")
                    except Exception as e:
                        logger.error(f"Error downloading {file_url}: {e}")
                        continue
                
                # Process file
                file_metadata = self.process_netcdf_file(local_path)
                if file_metadata:
                    file_metadata['float_id'] = float_id
                    file_metadata['float_dir'] = str(float_dir)
                    processed_metadata.append(file_metadata)
                    float_metadata['files'].append(file_metadata)
                    float_metadata['processed_files'] += 1
            
            # Save float summary
            float_summary_path = self.processed_dir / f"float_{float_id}_summary.json"
            with open(float_summary_path, 'w') as f:
                json.dump(float_metadata, f, indent=2, default=str)
        
        # Save overall metadata summary
        if processed_metadata:
            metadata_df = pd.DataFrame(processed_metadata)
            metadata_df.to_csv(self.processed_dir / "file_metadata.csv", index=False)
            logger.info(f"Processed {len(processed_metadata)} files from {len(float_folders)} floats successfully")
        
        return processed_metadata

def main():
    """Main processing function"""
    import sys
    import os
    from dotenv import load_dotenv
    
    # Load environment variables
    load_dotenv()
    
    # Check for command line arguments
    config_name = os.getenv('ARGO_DOWNLOAD_MODE', 'small')  # Default from .env
    if len(sys.argv) > 1:
        config_name = sys.argv[1]
    
    # Handle special commands
    if config_name == "list":
        print("Available download configurations:")
        print("=" * 50)
        print("test     - 5 complete float folders")
        print("small    - 20 complete float folders (default)")
        print("medium   - 100 complete float folders")
        print("large    - 500 complete float folders")
        print("full     - 1000 complete float folders")
        print()
        print("Configure in .env file:")
        print("ARGO_DOWNLOAD_MODE=small")
        print("ARGO_FLOATS_SMALL=20")
        print()
        print("Usage: python scripts/data_processor.py [test|small|medium|large|full]")
        return
    
    # Get configuration from .env file
    float_counts = {
        'test': int(os.getenv('ARGO_FLOATS_TEST', 5)),
        'small': int(os.getenv('ARGO_FLOATS_SMALL', 20)),
        'medium': int(os.getenv('ARGO_FLOATS_MEDIUM', 100)),
        'large': int(os.getenv('ARGO_FLOATS_LARGE', 500)),
        'full': int(os.getenv('ARGO_FLOATS_FULL', 1000))
    }
    
    max_floats = float_counts.get(config_name, 20)
    
    print(f"Using configuration: {config_name}")
    print(f"Downloading {max_floats} complete float folders")
    print("Each float folder contains: _prof.nc, _meta.nc, _Rtraj.nc, _tech.nc")
    print()
    
    # ARGO data sources
    base_urls = [
        "https://data-argo.ifremer.fr/dac/incois/",
        "https://data-argo.ifremer.fr/dac/coriolis/"
    ]
    
    processor = ArgoDataProcessor()
    
    # Process float folders
    print("Starting ARGO float folder discovery and processing...")
    metadata = processor.process_all_float_folders(base_urls, max_floats=max_floats)
    
    print(f"Successfully processed {len(metadata)} files from {max_floats} float folders")
    
    if len(metadata) > 0:
        print("Data processing pipeline completed successfully!")
        print(f"Raw data saved to: {processor.raw_dir}")
        print(f"Processed files saved to: {processor.processed_dir}")
        print(f"Parquet files saved to: {processor.parquet_dir}")
        
        # Show some statistics
        total_records = sum(m.get('record_count', 0) for m in metadata)
        unique_floats = len(set(m.get('float_id', '') for m in metadata))
        print(f"Total oceanographic measurements: {total_records:,}")
        print(f"Unique floats processed: {unique_floats}")
    else:
        print("No files were processed. Please check the data sources and network connection.")
    
    print("Data processing pipeline completed!")
    print("\nTo change download settings, edit the .env file:")
    print("ARGO_DOWNLOAD_MODE=medium  # Change mode")
    print("ARGO_FLOATS_MEDIUM=100     # Change number of floats")
    print("\nCurrent .env configuration:")
    print(f"ARGO_DOWNLOAD_MODE={os.getenv('ARGO_DOWNLOAD_MODE', 'small')}")
    for mode in ['test', 'small', 'medium', 'large', 'full']:
        count = os.getenv(f'ARGO_FLOATS_{mode.upper()}', 'N/A')
        print(f"ARGO_FLOATS_{mode.upper()}={count}")

if __name__ == "__main__":
    main()
