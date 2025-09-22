"""
Vector Database Setup for FloatChat
Creates ChromaDB collections and indexes ARGO data
"""

import os
# Set environment variables to avoid .env file issues
os.environ.setdefault('CHROMA_DISABLE_TELEMETRY', '1')

import chromadb
from chromadb.config import Settings
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json
import logging
from typing import List, Dict, Any
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ArgoVectorDB:
    """Vector database for ARGO oceanographic data"""
    
    def __init__(self, db_path: str = "chroma_db", model_name: str = "all-MiniLM-L6-v2"):
        self.db_path = Path(db_path)
        self.db_path.mkdir(exist_ok=True)
        
        # Initialize ChromaDB with new configuration
        settings = Settings(
            persist_directory=str(self.db_path),
            anonymized_telemetry=False
        )
        self.client = chromadb.PersistentClient(settings=settings)
        
        # Initialize sentence transformer
        self.model = SentenceTransformer(model_name)
        
        # Create collections
        self.profiles_collection = self.client.get_or_create_collection(
            name="argo_profiles",
            metadata={"description": "ARGO float profiles with oceanographic data"}
        )
        
        self.metadata_collection = self.client.get_or_create_collection(
            name="argo_metadata",
            metadata={"description": "ARGO file metadata and summaries"}
        )
    
    def create_profile_embeddings(self, df: pd.DataFrame) -> List[str]:
        """Create text descriptions for oceanographic profiles"""
        descriptions = []
        
        for _, row in df.iterrows():
            # Create descriptive text for each profile
            desc_parts = []
            
            if pd.notna(row.get('latitude')) and pd.notna(row.get('longitude')):
                desc_parts.append(f"Location: {row['latitude']:.2f}°N, {row['longitude']:.2f}°E")
            
            if pd.notna(row.get('date')):
                desc_parts.append(f"Date: {row['date']}")
            
            if pd.notna(row.get('temperature')):
                desc_parts.append(f"Temperature: {row['temperature']:.2f}°C")
            
            if pd.notna(row.get('salinity')):
                desc_parts.append(f"Salinity: {row['salinity']:.2f} PSU")
            
            if pd.notna(row.get('pressure')):
                desc_parts.append(f"Pressure: {row['pressure']:.1f} dbar")
                depth = row['pressure'] * 1.02  # Approximate depth conversion
                desc_parts.append(f"Depth: ~{depth:.0f}m")
            
            description = f"Oceanographic profile: {', '.join(desc_parts)}"
            descriptions.append(description)
        
        return descriptions
    
    def add_profiles_to_db(self, parquet_files: List[Path]):
        """Add profile data to vector database"""
        all_profiles = []
        
        for parquet_file in parquet_files:
            try:
                df = pd.read_parquet(parquet_file)
                
                # Sample data if too large
                if len(df) > 1000:
                    df = df.sample(n=1000, random_state=42)
                
                # Create embeddings
                descriptions = self.create_profile_embeddings(df)
                embeddings = self.model.encode(descriptions)
                
                # Prepare data for ChromaDB
                ids = [str(uuid.uuid4()) for _ in range(len(df))]
                metadatas = []
                
                for _, row in df.iterrows():
                    metadata = {
                        'filename': str(row.get('filename', '')),
                        'latitude': float(row.get('latitude', 0)) if pd.notna(row.get('latitude')) else None,
                        'longitude': float(row.get('longitude', 0)) if pd.notna(row.get('longitude')) else None,
                        'temperature': float(row.get('temperature', 0)) if pd.notna(row.get('temperature')) else None,
                        'salinity': float(row.get('salinity', 0)) if pd.notna(row.get('salinity')) else None,
                        'pressure': float(row.get('pressure', 0)) if pd.notna(row.get('pressure')) else None,
                        'date': str(row.get('date', '')) if pd.notna(row.get('date')) else None,
                        'profile_id': int(row.get('profile_id', 0)) if pd.notna(row.get('profile_id')) else None
                    }
                    metadatas.append(metadata)
                
                # Add to collection
                self.profiles_collection.add(
                    embeddings=embeddings.tolist(),
                    documents=descriptions,
                    metadatas=metadatas,
                    ids=ids
                )
                
                logger.info(f"Added {len(df)} profiles from {parquet_file.name}")
                
            except Exception as e:
                logger.error(f"Error processing {parquet_file}: {e}")
    
    def add_metadata_to_db(self, metadata_file: Path):
        """Add file metadata to vector database"""
        try:
            df = pd.read_csv(metadata_file)
            
            descriptions = []
            metadatas = []
            
            for _, row in df.iterrows():
                # Create summary description
                desc_parts = [f"ARGO data file: {row['filename']}"]
                
                if 'record_count' in row and pd.notna(row['record_count']):
                    desc_parts.append(f"{int(row['record_count'])} oceanographic measurements")
                
                if 'variables' in row:
                    variables = eval(row['variables']) if isinstance(row['variables'], str) else row['variables']
                    if isinstance(variables, list):
                        desc_parts.append(f"Variables: {', '.join(variables[:5])}")
                
                description = '. '.join(desc_parts)
                descriptions.append(description)
                
                metadata = {
                    'filename': str(row['filename']),
                    'record_count': int(row.get('record_count', 0)) if pd.notna(row.get('record_count')) else 0,
                    'file_path': str(row.get('file_path', '')),
                    'parquet_path': str(row.get('parquet_path', ''))
                }
                metadatas.append(metadata)
            
            # Create embeddings
            embeddings = self.model.encode(descriptions)
            ids = [str(uuid.uuid4()) for _ in range(len(df))]
            
            # Add to collection
            self.metadata_collection.add(
                embeddings=embeddings.tolist(),
                documents=descriptions,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Added metadata for {len(df)} files")
            
        except Exception as e:
            logger.error(f"Error adding metadata: {e}")
    
    def search_profiles(self, query: str, n_results: int = 10) -> Dict[str, Any]:
        """Search for relevant oceanographic profiles"""
        try:
            results = self.profiles_collection.query(
                query_texts=[query],
                n_results=n_results
            )
            return results
        except Exception as e:
            logger.error(f"Error searching profiles: {e}")
            return {}
    
    def search_metadata(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """Search for relevant file metadata"""
        try:
            results = self.metadata_collection.query(
                query_texts=[query],
                n_results=n_results
            )
            return results
        except Exception as e:
            logger.error(f"Error searching metadata: {e}")
            return {}

def main():
    """Setup vector database with processed ARGO data"""
    data_dir = Path("data")
    parquet_dir = data_dir / "parquet"
    processed_dir = data_dir / "processed"
    
    # Initialize vector database
    vector_db = ArgoVectorDB()
    
    # Add parquet files to database
    parquet_files = list(parquet_dir.glob("*.parquet"))
    if parquet_files:
        logger.info(f"Adding {len(parquet_files)} parquet files to vector database")
        vector_db.add_profiles_to_db(parquet_files)
    
    # Add metadata
    metadata_file = processed_dir / "file_metadata.csv"
    if metadata_file.exists():
        logger.info("Adding file metadata to vector database")
        vector_db.add_metadata_to_db(metadata_file)
    
    # Test search
    test_query = "temperature profiles near equator"
    results = vector_db.search_profiles(test_query)
    logger.info(f"Test search returned {len(results.get('documents', []))} results")
    
    print("Vector database setup completed!")

if __name__ == "__main__":
    main()
