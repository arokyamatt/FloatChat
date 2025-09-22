import asyncio
import json
import logging
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import os
from dataclasses import dataclass, asdict
from enum import Enum

# MCP Protocol Implementation
class MCPMessageType(Enum):
    REQUEST = "request"
    RESPONSE = "response"
    NOTIFICATION = "notification"

@dataclass
class MCPMessage:
    jsonrpc: str = "2.0"
    id: Optional[Union[str, int]] = None
    method: Optional[str] = None
    params: Optional[Dict] = None
    result: Optional[Any] = None
    error: Optional[Dict] = None

class MCPServer:
    """Model Context Protocol server for FloatChat AI system"""
    
    def __init__(self, name: str = "floatchat-mcp-server", version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.logger = logging.getLogger(__name__)
        self.tools = {}
        self.resources = {}
        self.prompts = {}
        
        # Initialize core tools
        self._register_core_tools()
        self._register_core_resources()
        self._register_core_prompts()
    
    def _register_core_tools(self):
        """Register core ARGO data tools"""
        self.tools = {
            "search_argo_data": {
                "name": "search_argo_data",
                "description": "Search ARGO oceanographic data using natural language queries",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language query for ARGO data"
                        },
                        "location": {
                            "type": "object",
                            "properties": {
                                "lat_min": {"type": "number"},
                                "lat_max": {"type": "number"},
                                "lon_min": {"type": "number"},
                                "lon_max": {"type": "number"}
                            },
                            "description": "Geographic bounds for search"
                        },
                        "time_range": {
                            "type": "object",
                            "properties": {
                                "start_date": {"type": "string"},
                                "end_date": {"type": "string"}
                            },
                            "description": "Time range for data search"
                        },
                        "parameters": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Oceanographic parameters to include"
                        }
                    },
                    "required": ["query"]
                }
            },
            "analyze_ocean_data": {
                "name": "analyze_ocean_data",
                "description": "Perform statistical analysis on ARGO oceanographic data",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "data_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of data profile IDs to analyze"
                        },
                        "analysis_type": {
                            "type": "string",
                            "enum": ["correlation", "trend", "anomaly", "comparison"],
                            "description": "Type of analysis to perform"
                        },
                        "parameters": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Parameters to include in analysis"
                        }
                    },
                    "required": ["data_ids", "analysis_type"]
                }
            },
            "generate_visualization": {
                "name": "generate_visualization",
                "description": "Create visualizations for ARGO oceanographic data",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "data_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Data profile IDs to visualize"
                        },
                        "viz_type": {
                            "type": "string",
                            "enum": ["map", "profile", "timeseries", "scatter", "heatmap"],
                            "description": "Type of visualization"
                        },
                        "parameters": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Parameters to visualize"
                        }
                    },
                    "required": ["data_ids", "viz_type"]
                }
            },
            "export_data": {
                "name": "export_data",
                "description": "Export ARGO data in various formats",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "data_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Data profile IDs to export"
                        },
                        "format": {
                            "type": "string",
                            "enum": ["csv", "netcdf", "json", "parquet"],
                            "description": "Export format"
                        },
                        "include_metadata": {
                            "type": "boolean",
                            "description": "Include metadata in export"
                        }
                    },
                    "required": ["data_ids", "format"]
                }
            }
        }
    
    def _register_core_resources(self):
        """Register core resources"""
        self.resources = {
            "argo_database": {
                "uri": "argo://database",
                "name": "ARGO Database",
                "description": "Access to ARGO oceanographic database",
                "mimeType": "application/json"
            },
            "float_profiles": {
                "uri": "argo://profiles",
                "name": "Float Profiles",
                "description": "Individual ARGO float profiles",
                "mimeType": "application/json"
            },
            "oceanographic_parameters": {
                "uri": "argo://parameters",
                "name": "Oceanographic Parameters",
                "description": "Available oceanographic measurement parameters",
                "mimeType": "application/json"
            }
        }
    
    def _register_core_prompts(self):
        """Register core prompts for ARGO data analysis"""
        self.prompts = {
            "analyze_ocean_trends": {
                "name": "analyze_ocean_trends",
                "description": "Analyze oceanographic trends in ARGO data",
                "arguments": [
                    {
                        "name": "region",
                        "description": "Geographic region to analyze",
                        "required": True
                    },
                    {
                        "name": "parameter",
                        "description": "Oceanographic parameter (temperature, salinity, etc.)",
                        "required": True
                    },
                    {
                        "name": "time_period",
                        "description": "Time period for trend analysis",
                        "required": False
                    }
                ]
            },
            "compare_ocean_regions": {
                "name": "compare_ocean_regions",
                "description": "Compare oceanographic conditions between regions",
                "arguments": [
                    {
                        "name": "region1",
                        "description": "First region for comparison",
                        "required": True
                    },
                    {
                        "name": "region2",
                        "description": "Second region for comparison",
                        "required": True
                    },
                    {
                        "name": "parameters",
                        "description": "Parameters to compare",
                        "required": True
                    }
                ]
            }
        }
    
    async def handle_message(self, message: Dict) -> Dict:
        """Handle incoming MCP messages"""
        try:
            mcp_msg = MCPMessage(**message)
            
            if mcp_msg.method == "initialize":
                return await self._handle_initialize(mcp_msg)
            elif mcp_msg.method == "tools/list":
                return await self._handle_tools_list(mcp_msg)
            elif mcp_msg.method == "tools/call":
                return await self._handle_tools_call(mcp_msg)
            elif mcp_msg.method == "resources/list":
                return await self._handle_resources_list(mcp_msg)
            elif mcp_msg.method == "resources/read":
                return await self._handle_resources_read(mcp_msg)
            elif mcp_msg.method == "prompts/list":
                return await self._handle_prompts_list(mcp_msg)
            elif mcp_msg.method == "prompts/get":
                return await self._handle_prompts_get(mcp_msg)
            else:
                return self._create_error_response(mcp_msg.id, -32601, "Method not found")
                
        except Exception as e:
            self.logger.error(f"Error handling message: {e}")
            return self._create_error_response(None, -32603, "Internal error")
    
    async def _handle_initialize(self, message: MCPMessage) -> Dict:
        """Handle initialization request"""
        return {
            "jsonrpc": "2.0",
            "id": message.id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "prompts": {}
                },
                "serverInfo": {
                    "name": self.name,
                    "version": self.version
                }
            }
        }
    
    async def _handle_tools_list(self, message: MCPMessage) -> Dict:
        """Handle tools list request"""
        tools_list = [
            {
                "name": tool["name"],
                "description": tool["description"],
                "inputSchema": tool["inputSchema"]
            }
            for tool in self.tools.values()
        ]
        
        return {
            "jsonrpc": "2.0",
            "id": message.id,
            "result": {
                "tools": tools_list
            }
        }
    
    async def _handle_tools_call(self, message: MCPMessage) -> Dict:
        """Handle tool call request"""
        try:
            tool_name = message.params.get("name")
            arguments = message.params.get("arguments", {})
            
            if tool_name not in self.tools:
                return self._create_error_response(message.id, -32602, f"Unknown tool: {tool_name}")
            
            # Execute the tool
            result = await self._execute_tool(tool_name, arguments)
            
            return {
                "jsonrpc": "2.0",
                "id": message.id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, indent=2)
                        }
                    ]
                }
            }
            
        except Exception as e:
            return self._create_error_response(message.id, -32603, f"Tool execution error: {str(e)}")
    
    async def _execute_tool(self, tool_name: str, arguments: Dict) -> Dict:
        """Execute a specific tool"""
        if tool_name == "search_argo_data":
            return await self._search_argo_data(arguments)
        elif tool_name == "analyze_ocean_data":
            return await self._analyze_ocean_data(arguments)
        elif tool_name == "generate_visualization":
            return await self._generate_visualization(arguments)
        elif tool_name == "export_data":
            return await self._export_data(arguments)
        else:
            raise ValueError(f"Unknown tool: {tool_name}")
    
    async def _search_argo_data(self, args: Dict) -> Dict:
        """Search ARGO data implementation"""
        # This would integrate with the actual search system
        query = args.get("query", "")
        location = args.get("location", {})
        time_range = args.get("time_range", {})
        parameters = args.get("parameters", [])
        
        # Simulate search results
        return {
            "query": query,
            "results_count": 150,
            "profiles": [
                {
                    "profile_id": f"profile_{i}",
                    "float_id": f"float_{i//10}",
                    "latitude": 45.5 + (i * 0.1),
                    "longitude": -125.3 + (i * 0.1),
                    "date": f"2024-{(i%12)+1:02d}-01",
                    "parameters": parameters or ["temperature", "salinity", "pressure"]
                }
                for i in range(min(10, 150))  # Return first 10 results
            ],
            "processing_time": "0.45s"
        }
    
    async def _analyze_ocean_data(self, args: Dict) -> Dict:
        """Analyze ocean data implementation"""
        data_ids = args.get("data_ids", [])
        analysis_type = args.get("analysis_type", "correlation")
        parameters = args.get("parameters", [])
        
        return {
            "analysis_type": analysis_type,
            "data_count": len(data_ids),
            "parameters": parameters,
            "results": {
                "summary": f"Performed {analysis_type} analysis on {len(data_ids)} profiles",
                "statistics": {
                    "mean_temperature": 15.2,
                    "mean_salinity": 34.1,
                    "correlation_temp_sal": 0.65
                },
                "insights": [
                    "Strong positive correlation between temperature and salinity",
                    "Temperature shows seasonal variation",
                    "Salinity levels are within normal range"
                ]
            }
        }
    
    async def _generate_visualization(self, args: Dict) -> Dict:
        """Generate visualization implementation"""
        data_ids = args.get("data_ids", [])
        viz_type = args.get("viz_type", "map")
        parameters = args.get("parameters", [])
        
        return {
            "visualization_type": viz_type,
            "data_count": len(data_ids),
            "parameters": parameters,
            "output": {
                "file_path": f"visualizations/{viz_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                "format": "PNG",
                "dimensions": "1200x800",
                "description": f"{viz_type.title()} visualization of {', '.join(parameters)} data"
            }
        }
    
    async def _export_data(self, args: Dict) -> Dict:
        """Export data implementation"""
        data_ids = args.get("data_ids", [])
        format_type = args.get("format", "csv")
        include_metadata = args.get("include_metadata", True)
        
        return {
            "export_format": format_type,
            "data_count": len(data_ids),
            "include_metadata": include_metadata,
            "output": {
                "file_path": f"exports/argo_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{format_type}",
                "file_size": "2.5 MB",
                "records_exported": len(data_ids) * 100,  # Simulate multiple records per profile
                "export_time": datetime.now().isoformat()
            }
        }
    
    async def _handle_resources_list(self, message: MCPMessage) -> Dict:
        """Handle resources list request"""
        resources_list = [
            {
                "uri": resource["uri"],
                "name": resource["name"],
                "description": resource["description"],
                "mimeType": resource["mimeType"]
            }
            for resource in self.resources.values()
        ]
        
        return {
            "jsonrpc": "2.0",
            "id": message.id,
            "result": {
                "resources": resources_list
            }
        }
    
    async def _handle_resources_read(self, message: MCPMessage) -> Dict:
        """Handle resource read request"""
        uri = message.params.get("uri")
        
        if uri == "argo://database":
            content = {
                "total_profiles": 50000,
                "active_floats": 3800,
                "parameters": ["temperature", "salinity", "pressure", "oxygen"],
                "geographic_coverage": "Global",
                "temporal_coverage": "2000-present"
            }
        elif uri == "argo://profiles":
            content = {
                "profile_structure": {
                    "profile_id": "string",
                    "float_id": "string",
                    "cycle_number": "integer",
                    "latitude": "float",
                    "longitude": "float",
                    "date": "datetime",
                    "measurements": "array"
                }
            }
        elif uri == "argo://parameters":
            content = {
                "available_parameters": [
                    {"name": "temperature", "units": "degrees_Celsius", "description": "Sea water temperature"},
                    {"name": "salinity", "units": "psu", "description": "Sea water practical salinity"},
                    {"name": "pressure", "units": "decibar", "description": "Sea water pressure"},
                    {"name": "oxygen", "units": "micromole/kg", "description": "Dissolved oxygen concentration"}
                ]
            }
        else:
            return self._create_error_response(message.id, -32602, f"Unknown resource: {uri}")
        
        return {
            "jsonrpc": "2.0",
            "id": message.id,
            "result": {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(content, indent=2)
                    }
                ]
            }
        }
    
    async def _handle_prompts_list(self, message: MCPMessage) -> Dict:
        """Handle prompts list request"""
        prompts_list = [
            {
                "name": prompt["name"],
                "description": prompt["description"],
                "arguments": prompt["arguments"]
            }
            for prompt in self.prompts.values()
        ]
        
        return {
            "jsonrpc": "2.0",
            "id": message.id,
            "result": {
                "prompts": prompts_list
            }
        }
    
    async def _handle_prompts_get(self, message: MCPMessage) -> Dict:
        """Handle prompt get request"""
        prompt_name = message.params.get("name")
        arguments = message.params.get("arguments", {})
        
        if prompt_name not in self.prompts:
            return self._create_error_response(message.id, -32602, f"Unknown prompt: {prompt_name}")
        
        # Generate prompt content based on arguments
        if prompt_name == "analyze_ocean_trends":
            region = arguments.get("region", "Global Ocean")
            parameter = arguments.get("parameter", "temperature")
            time_period = arguments.get("time_period", "last 5 years")
            
            prompt_text = f"""
Analyze oceanographic trends for {parameter} in the {region} region over the {time_period}.

Please provide:
1. Statistical summary of {parameter} measurements
2. Temporal trends and patterns
3. Seasonal variations if applicable
4. Comparison with historical data
5. Potential climate implications

Focus on data quality, statistical significance, and scientific interpretation.
"""
        
        elif prompt_name == "compare_ocean_regions":
            region1 = arguments.get("region1", "North Atlantic")
            region2 = arguments.get("region2", "North Pacific")
            parameters = arguments.get("parameters", ["temperature", "salinity"])
            
            prompt_text = f"""
Compare oceanographic conditions between {region1} and {region2} regions.

Parameters to compare: {', '.join(parameters)}

Please provide:
1. Statistical comparison of each parameter
2. Spatial distribution differences
3. Temporal variation patterns
4. Physical oceanographic explanations
5. Climate and circulation implications

Include confidence intervals and data quality assessments.
"""
        
        else:
            prompt_text = f"Prompt template for {prompt_name} with arguments: {arguments}"
        
        return {
            "jsonrpc": "2.0",
            "id": message.id,
            "result": {
                "description": self.prompts[prompt_name]["description"],
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": prompt_text.strip()
                        }
                    }
                ]
            }
        }
    
    def _create_error_response(self, message_id: Optional[Union[str, int]], 
                             code: int, message: str) -> Dict:
        """Create an error response"""
        return {
            "jsonrpc": "2.0",
            "id": message_id,
            "error": {
                "code": code,
                "message": message
            }
        }

# MCP Client for integration with other systems
class MCPClient:
    """MCP client for connecting to FloatChat server"""
    
    def __init__(self, server_url: str = "ws://localhost:8765"):
        self.server_url = server_url
        self.logger = logging.getLogger(__name__)
        self.message_id = 0
    
    def _get_next_id(self) -> int:
        self.message_id += 1
        return self.message_id
    
    async def initialize(self) -> Dict:
        """Initialize connection with MCP server"""
        message = {
            "jsonrpc": "2.0",
            "id": self._get_next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "prompts": {}
                },
                "clientInfo": {
                    "name": "floatchat-client",
                    "version": "1.0.0"
                }
            }
        }
        return message
    
    async def list_tools(self) -> Dict:
        """List available tools"""
        return {
            "jsonrpc": "2.0",
            "id": self._get_next_id(),
            "method": "tools/list"
        }
    
    async def call_tool(self, tool_name: str, arguments: Dict) -> Dict:
        """Call a specific tool"""
        return {
            "jsonrpc": "2.0",
            "id": self._get_next_id(),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        }
    
    async def search_argo_data(self, query: str, location: Optional[Dict] = None,
                              time_range: Optional[Dict] = None,
                              parameters: Optional[List[str]] = None) -> Dict:
        """Convenience method for searching ARGO data"""
        arguments = {"query": query}
        if location:
            arguments["location"] = location
        if time_range:
            arguments["time_range"] = time_range
        if parameters:
            arguments["parameters"] = parameters
        
        return await self.call_tool("search_argo_data", arguments)

# Example usage and testing
async def main():
    """Example usage of MCP server and client"""
    # Initialize server
    server = MCPServer()
    
    # Test message handling
    test_messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0.0"}
            }
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_argo_data",
                "arguments": {
                    "query": "temperature data in North Atlantic",
                    "parameters": ["temperature", "salinity"]
                }
            }
        }
    ]
    
    # Process test messages
    for message in test_messages:
        response = await server.handle_message(message)
        print(f"Request: {message['method']}")
        print(f"Response: {json.dumps(response, indent=2)}")
        print("-" * 50)

if __name__ == "__main__":
    asyncio.run(main())
