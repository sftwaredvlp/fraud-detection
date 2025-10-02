"""
I/O Utilities for Data Lake Operations
Provides consistent read/write operations with proper error handling
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType
import tempfile
from datetime import datetime


def read_csv(spark: SparkSession, 
             file_path: str, 
             schema: Optional[StructType] = None,
             header: bool = True,
             delimiter: str = ",",
             infer_schema: bool = False) -> DataFrame:
    """
    Read CSV file with proper error handling
    
    Args:
        spark: SparkSession
        file_path: Path to CSV file
        schema: Optional schema definition
        header: Whether CSV has header
        delimiter: CSV delimiter
        infer_schema: Whether to infer schema
        
    Returns:
        Spark DataFrame
    """
    if not Path(file_path).exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    
    reader = spark.read.option("header", header).option("delimiter", delimiter)
    
    if schema:
        reader = reader.schema(schema)
    elif infer_schema:
        reader = reader.option("inferSchema", "true")
    
    try:
        df = reader.csv(file_path)
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to read CSV from {file_path}: {str(e)}")


def read_parquet(spark: SparkSession, path: str) -> DataFrame:
    """
    Read Parquet files with error handling
    
    Args:
        spark: SparkSession
        path: Path to Parquet file(s)
        
    Returns:
        Spark DataFrame
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Parquet path not found: {path}")
    
    try:
        df = spark.read.parquet(path)
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to read Parquet from {path}: {str(e)}")


def write_parquet_partitioned(df: DataFrame, 
                             output_path: str,
                             partition_cols: Optional[List[str]] = None,
                             mode: str = "overwrite",
                             coalesce_partitions: Optional[int] = None) -> None:
    """
    Write DataFrame to Parquet with partitioning
    
    Args:
        df: DataFrame to write
        output_path: Output path
        partition_cols: Columns to partition by
        mode: Write mode (overwrite, append, etc.)
        coalesce_partitions: Number of partitions to coalesce to
    """
    try:
        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Coalesce if specified
        if coalesce_partitions:
            df = df.coalesce(coalesce_partitions)
        
        writer = df.write.mode(mode)
        
        if partition_cols:
            writer = writer.partitionBy(*partition_cols)
        
        writer.parquet(output_path)
        
    except Exception as e:
        raise RuntimeError(f"Failed to write Parquet to {output_path}: {str(e)}")


def atomic_overwrite(df: DataFrame, 
                    target_path: str,
                    partition_cols: Optional[List[str]] = None,
                    coalesce_partitions: Optional[int] = None) -> None:
    """
    Atomic overwrite using temp directory and rename
    
    Args:
        df: DataFrame to write
        target_path: Final target path
        partition_cols: Columns to partition by
        coalesce_partitions: Number of partitions to coalesce to
    """
    target_dir = Path(target_path)
    temp_dir = target_dir.parent / f"{target_dir.name}_temp_{int(datetime.now().timestamp())}"
    
    try:
        # Write to temporary location
        write_parquet_partitioned(
            df, str(temp_dir), partition_cols, "overwrite", coalesce_partitions
        )
        
        # Remove existing target if it exists
        if target_dir.exists():
            shutil.rmtree(str(target_dir))
        
        # Atomic rename
        shutil.move(str(temp_dir), str(target_dir))
        
    except Exception as e:
        # Clean up temp directory on failure
        if temp_dir.exists():
            shutil.rmtree(str(temp_dir))
        raise RuntimeError(f"Atomic write failed for {target_path}: {str(e)}")


def read_json(file_path: str) -> Dict[str, Any]:
    """
    Read JSON file with error handling
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        Dictionary from JSON
    """
    if not Path(file_path).exists():
        raise FileNotFoundError(f"JSON file not found: {file_path}")
    
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to read JSON from {file_path}: {str(e)}")


def write_json(data: Dict[str, Any], file_path: str, indent: int = 2) -> None:
    """
    Write dictionary to JSON file with error handling
    
    Args:
        data: Dictionary to write
        file_path: Output file path
        indent: JSON indentation
    """
    try:
        # Ensure directory exists
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=indent, default=str)
            
    except Exception as e:
        raise RuntimeError(f"Failed to write JSON to {file_path}: {str(e)}")


def ensure_directory(path: str) -> None:
    """
    Ensure directory exists, create if necessary
    
    Args:
        path: Directory path to create
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def list_files(directory: str, pattern: str = "*") -> List[str]:
    """
    List files in directory matching pattern
    
    Args:
        directory: Directory to search
        pattern: File pattern to match
        
    Returns:
        List of file paths
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        return []
    
    return [str(f) for f in dir_path.glob(pattern) if f.is_file()]


def get_file_size(file_path: str) -> int:
    """
    Get file size in bytes
    
    Args:
        file_path: Path to file
        
    Returns:
        File size in bytes
    """
    return Path(file_path).stat().st_size if Path(file_path).exists() else 0


def check_path_exists(path: str) -> bool:
    """
    Check if path exists
    
    Args:
        path: Path to check
        
    Returns:
        True if path exists
    """
    return Path(path).exists()


def get_dataframe_info(df: DataFrame) -> Dict[str, Any]:
    """
    Get information about DataFrame
    
    Args:
        df: Spark DataFrame
        
    Returns:
        Dictionary with DataFrame info
    """
    try:
        count = df.count()
        num_partitions = df.rdd.getNumPartitions()
        columns = df.columns
        
        return {
            'row_count': count,
            'column_count': len(columns),
            'columns': columns,
            'num_partitions': num_partitions,
            'schema': str(df.schema)
        }
    except Exception as e:
        return {
            'error': f"Failed to get DataFrame info: {str(e)}",
            'columns': df.columns if hasattr(df, 'columns') else [],
            'schema': str(df.schema) if hasattr(df, 'schema') else 'unknown'
        }
