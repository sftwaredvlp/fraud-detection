"""
Spark Session Builder and Configuration Management
Provides centralized Spark session creation with proper configuration
"""

import os
from typing import Dict, Any, Optional
from pyspark.sql import SparkSession
from pyspark.conf import SparkConf
import yaml
from pathlib import Path


def load_config(config_path: str = "/config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)


def build_spark_session(config: Optional[Dict[str, Any]] = None, 
                       app_name: Optional[str] = None,
                       master: Optional[str] = None) -> SparkSession:
    """
    Build Spark session with optimized configuration
    
    Args:
        config: Configuration dictionary from YAML
        app_name: Override application name
        master: Override master URL
        
    Returns:
        Configured SparkSession
    """
    if config is None:
        config = load_config()
    
    spark_config = config.get('spark', {})
    
    # Use provided values or fall back to config
    final_app_name = app_name or spark_config.get('app_name', 'FraudDetectionETL')
    final_master = master or spark_config.get('master', 'local[*]')
    
    # Create Spark configuration
    conf = SparkConf()
    conf.setAppName(final_app_name)
    conf.setMaster(final_master)
    
    # Driver configuration
    driver_config = spark_config.get('driver', {})
    if driver_config.get('memory'):
        conf.set('spark.driver.memory', driver_config['memory'])
    if driver_config.get('max_result_size'):
        conf.set('spark.driver.maxResultSize', driver_config['max_result_size'])
    
    # Executor configuration
    executor_config = spark_config.get('executor', {})
    if executor_config.get('memory'):
        conf.set('spark.executor.memory', executor_config['memory'])
    if executor_config.get('cores'):
        conf.set('spark.executor.cores', str(executor_config['cores']))
    if executor_config.get('instances'):
        conf.set('spark.executor.instances', str(executor_config['instances']))
    
    # SQL configuration
    sql_config = spark_config.get('sql', {})
    if sql_config.get('adaptive', {}).get('enabled', True):
        conf.set('spark.sql.adaptive.enabled', 'true')
        conf.set('spark.sql.adaptive.coalescePartitions.enabled', 'true')
    
    # Serialization
    if spark_config.get('serializer'):
        conf.set('spark.serializer', spark_config['serializer'])
    
    # Performance tuning from config
    performance_config = config.get('performance', {})
    if performance_config.get('shuffle_partitions'):
        conf.set('spark.sql.shuffle.partitions', str(performance_config['shuffle_partitions']))
    
    if performance_config.get('broadcast_threshold'):
        conf.set('spark.sql.autoBroadcastJoinThreshold', performance_config['broadcast_threshold'])
    
    if performance_config.get('enable_arrow', True):
        conf.set('spark.sql.execution.arrow.pyspark.enabled', 'true')
    
    # Additional configuration from config file
    additional_conf = spark_config.get('conf', {})
    for key, value in additional_conf.items():
        conf.set(key, str(value))
    
    # Set Python executable for consistency
    python_path = os.environ.get('PYSPARK_PYTHON', 'python')
    conf.set('spark.pyspark.python', python_path)
    conf.set('spark.pyspark.driver.python', python_path)
    
    # Create session
    spark = SparkSession.builder.config(conf=conf).getOrCreate()
    
    # Set checkpoint directory if configured
    checkpoint_dir = spark_config.get('checkpoint_dir')
    if checkpoint_dir:
        spark.sparkContext.setCheckpointDir(checkpoint_dir)
    
    # Set log level
    log_level = config.get('logging', {}).get('level', 'INFO')
    spark.sparkContext.setLogLevel(log_level)
    
    return spark


def stop_spark_session(spark: SparkSession) -> None:
    """Properly stop Spark session"""
    if spark:
        spark.stop()


def get_spark_context_info(spark: SparkSession) -> Dict[str, Any]:
    """Get information about current Spark context"""
    sc = spark.sparkContext
    return {
        'app_name': sc.appName,
        'master': sc.master,
        'spark_version': sc.version,
        'python_version': sc.pythonVer,
        'default_parallelism': sc.defaultParallelism,
        'application_id': sc.applicationId
    }
