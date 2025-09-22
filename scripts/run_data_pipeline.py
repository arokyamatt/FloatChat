"""
Run the complete data processing pipeline
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from data_processor import main as process_data
from vector_db_setup import main as setup_vector_db

def main():
    """Run the complete data pipeline"""
    print("=== FloatChat Data Pipeline ===")
    
    print("\n1. Processing ARGO NetCDF files...")
    process_data()
    
    print("\n2. Setting up vector database...")
    setup_vector_db()
    
    print("\n=== Pipeline Complete ===")
    print("Data is ready for the FloatChat AI system!")

if __name__ == "__main__":
    main()
