import os
import sys
import subprocess
import json
import logging
from pathlib import Path
from typing import List, Dict
import shutil

class FloatChatSetup:
    """Complete setup script for FloatChat AI system"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.project_root = Path.cwd()
        self.required_dirs = [
            "data", "data/raw", "data/processed", "data/parquet",
            "exports", "reports", "visualizations", "logs",
            "config", "chroma_db", "scripts"
        ]
        
    def setup_directories(self):
        """Create required directory structure"""
        print("Setting up directory structure...")
        
        for dir_path in self.required_dirs:
            full_path = self.project_root / dir_path
            full_path.mkdir(parents=True, exist_ok=True)
            print(f"✓ Created directory: {dir_path}")
    
    def install_dependencies(self):
        """Install Python dependencies"""
        print("\nInstalling Python dependencies...")
        
        try:
            # Install requirements
            subprocess.run([
                sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
            ], check=True)
            print("✓ Python dependencies installed successfully")
            
        except subprocess.CalledProcessError as e:
            print(f"✗ Error installing dependencies: {e}")
            return False
        
        return True
    
    def setup_environment(self):
        """Setup environment variables"""
        print("\nSetting up environment variables...")
        
        env_template = """# FloatChat AI System Environment Variables

# Google Gemini API
GOOGLE_API_KEY=your_gemini_api_key_here

# Data Sources
ARGO_DATA_BASE_URL=https://data-argo.ifremer.fr/dac/
INCOIS_DATA_URL=https://data-argo.ifremer.fr/dac/incois/
CORIOLIS_DATA_URL=https://data-argo.ifremer.fr/dac/coriolis/

# Database Configuration
CHROMA_DB_PATH=./chroma_db
VECTOR_DB_COLLECTION=argo_profiles

# Server Configuration
MCP_SERVER_HOST=localhost
MCP_SERVER_PORT=8765
STREAMLIT_PORT=8501

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/floatchat.log

# Data Processing
MAX_CONCURRENT_DOWNLOADS=5
CHUNK_SIZE=1000
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Export Settings
EXPORT_DIR=exports
REPORT_DIR=reports
VIZ_DIR=visualizations
"""
        
        env_path = self.project_root / ".env"
        if not env_path.exists():
            with open(env_path, "w") as f:
                f.write(env_template)
            print("✓ Created .env file template")
            print("  Please edit .env file and add your API keys")
        else:
            print("✓ .env file already exists")
    
    def setup_logging(self):
        """Setup logging configuration"""
        print("\nSetting up logging...")
        
        log_config = {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                },
                "detailed": {
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s"
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "level": "INFO",
                    "formatter": "standard",
                    "stream": "ext://sys.stdout"
                },
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "level": "DEBUG",
                    "formatter": "detailed",
                    "filename": "logs/floatchat.log",
                    "maxBytes": 10485760,
                    "backupCount": 5
                }
            },
            "loggers": {
                "": {
                    "handlers": ["console", "file"],
                    "level": "DEBUG",
                    "propagate": False
                }
            }
        }
        
        config_path = self.project_root / "config" / "logging.json"
        with open(config_path, "w") as f:
            json.dump(log_config, f, indent=2)
        
        print("✓ Logging configuration created")
    
    def create_startup_scripts(self):
        """Create startup scripts for different components"""
        print("\nCreating startup scripts...")
        
        # Main startup script
        startup_script = """#!/bin/bash
# FloatChat AI System Startup Script

echo "Starting FloatChat AI System..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install/update dependencies
pip install -r requirements.txt

# Run data processing pipeline (if needed)
echo "Checking data pipeline..."
python scripts/run_data_pipeline.py --check

# Start MCP server in background
echo "Starting MCP server..."
python scripts/mcp_integration.py &
MCP_PID=$!

# Start Streamlit dashboard
echo "Starting Streamlit dashboard..."
streamlit run streamlit_app.py --server.port 8501 &
STREAMLIT_PID=$!

echo "FloatChat AI System started successfully!"
echo "MCP Server PID: $MCP_PID"
echo "Streamlit PID: $STREAMLIT_PID"
echo "Dashboard available at: http://localhost:8501"

# Wait for user input to stop
read -p "Press Enter to stop all services..."

# Stop services
kill $MCP_PID $STREAMLIT_PID
echo "FloatChat AI System stopped."
"""
        
        with open("start_floatchat.sh", "w") as f:
            f.write(startup_script)
        
        # Make executable
        os.chmod("start_floatchat.sh", 0o755)
        
        # Windows batch file
        windows_script = """@echo off
REM FloatChat AI System Startup Script for Windows

echo Starting FloatChat AI System...

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
call venv\\Scripts\\activate.bat

REM Install/update dependencies
pip install -r requirements.txt

REM Start MCP server
echo Starting MCP server...
start /B python scripts/mcp_integration.py

REM Start Streamlit dashboard
echo Starting Streamlit dashboard...
start /B streamlit run streamlit_app.py --server.port 8501

echo FloatChat AI System started successfully!
echo Dashboard available at: http://localhost:8501

pause
"""
        
        with open("start_floatchat.bat", "w") as f:
            f.write(windows_script)
        
        print("✓ Startup scripts created (start_floatchat.sh and start_floatchat.bat)")
    
    def create_docker_setup(self):
        """Create Docker configuration"""
        print("\nCreating Docker configuration...")
        
        dockerfile = """FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p data exports reports visualizations logs config chroma_db

# Expose ports
EXPOSE 8501 8765

# Set environment variables
ENV PYTHONPATH=/app
ENV STREAMLIT_SERVER_PORT=8501
ENV MCP_SERVER_PORT=8765

# Start script
COPY docker-entrypoint.sh /
RUN chmod +x /docker-entrypoint.sh

ENTRYPOINT ["/docker-entrypoint.sh"]
"""
        
        with open("Dockerfile", "w") as f:
            f.write(dockerfile)
        
        # Docker Compose
        docker_compose = """version: '3.8'

services:
  floatchat:
    build: .
    ports:
      - "8501:8501"  # Streamlit
      - "8765:8765"  # MCP Server
    volumes:
      - ./data:/app/data
      - ./exports:/app/exports
      - ./reports:/app/reports
      - ./visualizations:/app/visualizations
      - ./logs:/app/logs
      - ./chroma_db:/app/chroma_db
    environment:
      - GOOGLE_API_KEY=${GOOGLE_API_KEY}
      - CHROMA_DB_PATH=/app/chroma_db
      - LOG_LEVEL=INFO
    restart: unless-stopped

  # Optional: Add a reverse proxy
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - floatchat
    restart: unless-stopped
"""
        
        with open("docker-compose.yml", "w") as f:
            f.write(docker_compose)
        
        # Docker entrypoint
        entrypoint = """#!/bin/bash
set -e

echo "Starting FloatChat AI System in Docker..."

# Initialize data if needed
python scripts/run_data_pipeline.py --check

# Start MCP server in background
python scripts/mcp_integration.py &

# Start Streamlit
exec streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
"""
        
        with open("docker-entrypoint.sh", "w") as f:
            f.write(entrypoint)
        
        print("✓ Docker configuration created")
    
    def run_initial_setup(self):
        """Run initial data setup"""
        print("\nRunning initial setup...")
        
        try:
            # Test imports
            print("Testing Python imports...")
            test_script = """
import sys
try:
    import pandas as pd
    import numpy as np
    import xarray as xr
    import chromadb
    import streamlit as st
    import google.generativeai as genai
    print("✓ All required packages imported successfully")
except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)
"""
            
            with open("test_imports.py", "w") as f:
                f.write(test_script)
            
            result = subprocess.run([sys.executable, "test_imports.py"], 
                                  capture_output=True, text=True)
            
            if result.returncode == 0:
                print(result.stdout)
            else:
                print(f"✗ Import test failed: {result.stderr}")
                return False
            
            # Clean up test file
            os.remove("test_imports.py")
            
            print("✓ Initial setup completed successfully")
            return True
            
        except Exception as e:
            print(f"✗ Initial setup failed: {e}")
            return False
    
    def print_next_steps(self):
        """Print next steps for the user"""
        print("\n" + "="*60)
        print("FloatChat AI System Setup Complete!")
        print("="*60)
        print("\nNext Steps:")
        print("1. Edit the .env file and add your Google Gemini API key")
        print("2. Run the data pipeline: python scripts/run_data_pipeline.py")
        print("3. Start the system:")
        print("   - Linux/Mac: ./start_floatchat.sh")
        print("   - Windows: start_floatchat.bat")
        print("   - Docker: docker-compose up")
        print("\n4. Access the dashboard at: http://localhost:8501")
        print("5. MCP server will be available at: ws://localhost:8765")
        print("\nFor more information, see the README.md file.")
        print("="*60)
    
    def run_complete_setup(self):
        """Run the complete setup process"""
        print("FloatChat AI System Setup")
        print("="*40)
        
        steps = [
            ("Setting up directories", self.setup_directories),
            ("Installing dependencies", self.install_dependencies),
            ("Setting up environment", self.setup_environment),
            ("Setting up logging", self.setup_logging),
            ("Creating startup scripts", self.create_startup_scripts),
            ("Creating Docker setup", self.create_docker_setup),
            ("Running initial setup", self.run_initial_setup)
        ]
        
        for step_name, step_func in steps:
            try:
                if step_func() is False:
                    print(f"\n✗ Setup failed at: {step_name}")
                    return False
            except Exception as e:
                print(f"\n✗ Error in {step_name}: {e}")
                return False
        
        self.print_next_steps()
        return True

if __name__ == "__main__":
    setup = FloatChatSetup()
    success = setup.run_complete_setup()
    
    if success:
        print("\n🎉 Setup completed successfully!")
    else:
        print("\n❌ Setup failed. Please check the errors above.")
        sys.exit(1)
