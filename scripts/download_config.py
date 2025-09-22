#!/usr/bin/env python3
"""
Configuration for ARGO data download
"""

# Download configuration options
DOWNLOAD_CONFIGS = {
    "test": {
        "max_files": 5,
        "description": "Quick test - 5 files from different floats"
    },
    "small": {
        "max_files": 20,
        "description": "Small dataset - 20 files for development"
    },
    "medium": {
        "max_files": 100,
        "description": "Medium dataset - 100 files for testing"
    },
    "large": {
        "max_files": 500,
        "description": "Large dataset - 500 files for production"
    },
    "full": {
        "max_files": 10000,
        "description": "Full dataset - up to 10,000 files (WARNING: Very large!)"
    }
}

def get_config(config_name="small"):
    """Get download configuration by name"""
    return DOWNLOAD_CONFIGS.get(config_name, DOWNLOAD_CONFIGS["small"])

def list_configs():
    """List all available configurations"""
    print("Available download configurations:")
    print("=" * 50)
    for name, config in DOWNLOAD_CONFIGS.items():
        print(f"{name:8} - {config['description']}")
        print(f"         Max files: {config['max_files']:,}")
        print()

if __name__ == "__main__":
    list_configs()
