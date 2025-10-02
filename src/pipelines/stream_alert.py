#!/usr/bin/env python3
"""
Real-time Streaming Fraud Detection Pipeline
Processes streaming transactions and generates real-time alerts
"""

import argparse
import sys
import time
import json
import numpy as np
from typing import Dict, Any

# Add src to path for imports
sys.path.append('/app/src')

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, current_timestamp, lit, udf, when, from_json, to_json,
    struct, window, count, sum, avg, max, min, stddev
)
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, IntegerType,
    TimestampType, BooleanType
)
from pyspark.ml.clustering import KMeansModel
from pyspark.ml.feature import VectorAssembler

from utils.spark_session import build_spark_session, load_config
from utils.logging_utils import get_logger, log_execution_time, generate_execution_id
from utils.io_utils import read_json
from utils.metrics_utils import MetricsCollector


def get_streaming_schema() -> StructType:
    """
    Define schema for streaming transaction data
    
    Returns:
        StructType schema for JSON parsing
    """
    return StructType([
        StructField("step", IntegerType(), True),
        StructField("type", StringType(), True),
        StructField("amount", DoubleType(), True),
        StructField("nameOrig", StringType(), True),
        StructField("oldbalanceOrg", DoubleType(), True),
        StructField("newbalanceOrig", DoubleType(), True),
        StructField("nameDest", StringType(), True),
        StructField("oldbalanceDest", DoubleType(), True),
        StructField("newbalanceDest", DoubleType(), True),
        StructField("isFraud", IntegerType(), True),
        StructField("isFlaggedFraud", IntegerType(), True),
        StructField("timestamp", TimestampType(), True)
    ])


def create_feature_pipeline_for_streaming(spark: SparkSession,
                                        config: Dict[str, Any],
                                        logger) -> tuple:
    """
    Load feature pipeline and model for streaming
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Tuple of (feature_pipeline, model, threshold, cluster_stats)
    """
    artifacts_base = config.get('data', {}).get('artifacts', {}).get('base', '/artifacts')
    
    # Load feature pipeline
    try:
        from pyspark.ml import Pipeline
        feature_pipeline_path = f"{artifacts_base}/feature_pipeline"
        feature_pipeline = Pipeline.load(feature_pipeline_path)
        logger.info(f"Feature pipeline loaded from {feature_pipeline_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load feature pipeline: {str(e)}")
    
    # Load model
    try:
        model_path = f"{artifacts_base}/kmeans_model"
        model = KMeansModel.load(model_path)
        logger.info(f"Model loaded from {model_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")
    
    # Load threshold
    try:
        threshold_path = f"{artifacts_base}/threshold.json"
        threshold_data = read_json(threshold_path)
        threshold = threshold_data.get('anomaly_threshold')
        logger.info(f"Threshold loaded: {threshold}")
    except Exception as e:
        raise RuntimeError(f"Failed to load threshold: {str(e)}")
    
    # Load cluster statistics
    try:
        cluster_stats_path = f"{artifacts_base}/cluster_stats.json"
        cluster_data = read_json(cluster_stats_path)
        cluster_stats = cluster_data.get('cluster_statistics', {})
        logger.info(f"Cluster statistics loaded for {len(cluster_stats)} clusters")
    except Exception as e:
        logger.warning(f"Failed to load cluster statistics: {str(e)}")
        cluster_stats = {}
    
    return feature_pipeline, model, threshold, cluster_stats


def create_streaming_transformation_pipeline(feature_pipeline,
                                            model,
                                            threshold: float,
                                            cluster_stats: Dict[str, Any],
                                            config: Dict[str, Any],
                                            logger):
    """
    Create transformation function for streaming data
    
    Args:
        feature_pipeline: Fitted feature pipeline
        model: Trained KMeans model
        threshold: Anomaly threshold
        cluster_stats: Cluster statistics
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Function to transform streaming batch
    """
    def transform_streaming_batch(df: DataFrame, batch_id: int) -> DataFrame:
        """Transform a streaming batch"""
        logger.info(f"Processing streaming batch {batch_id}")
        
        if df.rdd.isEmpty():
            logger.info(f"Batch {batch_id} is empty")
            return df
        
        try:
            # Apply feature engineering
            features_df = feature_pipeline.transform(df)
            
            # Make predictions
            predictions_df = model.transform(features_df)
            
            # Calculate anomaly scores
            centers = model.clusterCenters()
            
            def calculate_anomaly_score(features, prediction):
                if features is None or prediction is None:
                    return 0.0
                    
                try:
                    center = centers[int(prediction)]
                    feature_array = features.toArray()
                    distance = float(np.sqrt(np.sum((feature_array - center) ** 2)))
                    
                    # Normalize by cluster std if available
                    if str(prediction) in cluster_stats:
                        cluster_std = cluster_stats[str(prediction)].get('std_distance', 1.0)
                        if cluster_std > 0:
                            distance = distance / cluster_std
                    
                    # Convert to anomaly score
                    anomaly_score = min(1.0, max(0.0, distance / 10.0))
                    return float(anomaly_score)
                    
                except Exception as e:
                    logger.warning(f"Error calculating anomaly score: {str(e)}")
                    return 0.0
            
            # Create UDF for anomaly score
            anomaly_score_udf = udf(calculate_anomaly_score, DoubleType())
            
            # Add anomaly score and alert flag
            result_df = predictions_df.withColumn(
                "anomaly_score", 
                anomaly_score_udf(col("scaled_features"), col("prediction"))
            ).withColumn(
                "is_anomaly",
                when(col("anomaly_score") > threshold, 1).otherwise(0)
            ).withColumn(
                "alert_threshold", lit(threshold)
            ).withColumn(
                "processing_timestamp", current_timestamp()
            ).withColumn(
                "batch_id", lit(batch_id)
            )
            
            # Count metrics for this batch
            total_count = result_df.count()
            alert_count = result_df.filter(col("is_anomaly") == 1).count()
            
            logger.info(f"Batch {batch_id} processed",
                       total_records=total_count,
                       alerts=alert_count,
                       alert_rate=round(alert_count / total_count * 100, 2) if total_count > 0 else 0)
            
            return result_df
            
        except Exception as e:
            logger.error(f"Error processing batch {batch_id}: {str(e)}")
            return df
    
    return transform_streaming_batch


def setup_streaming_source(spark: SparkSession,
                          config: Dict[str, Any],
                          logger) -> DataFrame:
    """
    Setup streaming source (Kafka or file-based)
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Streaming DataFrame
    """
    streaming_config = config.get('streaming', {})
    source_type = streaming_config.get('source', {}).get('type', 'socket')
    schema = get_streaming_schema()
    
    if source_type == 'kafka':
        # Kafka source configuration
        kafka_config = streaming_config.get('source', {}).get('kafka', {})
        bootstrap_servers = kafka_config.get('bootstrap_servers', 'localhost:9092')
        topic = kafka_config.get('topic', 'fraud-transactions')
        
        logger.info(f"Setting up Kafka source: {bootstrap_servers}, topic: {topic}")
        
        # Read from Kafka
        kafka_stream = spark.readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", bootstrap_servers) \
            .option("subscribe", topic) \
            .option("startingOffsets", "latest") \
            .load()
        
        # Parse JSON data
        parsed_stream = kafka_stream.select(
            from_json(col("value").cast("string"), schema).alias("data")
        ).select("data.*")
        
    elif source_type == 'socket':
        # Socket source for testing
        socket_config = streaming_config.get('source', {}).get('socket', {})
        host = socket_config.get('host', 'localhost')
        port = socket_config.get('port', 9999)
        
        logger.info(f"Setting up socket source: {host}:{port}")
        
        # Read from socket (expects JSON lines)
        socket_stream = spark.readStream \
            .format("socket") \
            .option("host", host) \
            .option("port", port) \
            .load()
        
        # Parse JSON data
        parsed_stream = socket_stream.select(
            from_json(col("value"), schema).alias("data")
        ).select("data.*")
        
    elif source_type == 'file':
        # File source for testing
        file_config = streaming_config.get('source', {}).get('file', {})
        input_path = file_config.get('path', '/streaming/input')
        
        logger.info(f"Setting up file source: {input_path}")
        
        # Read from files
        parsed_stream = spark.readStream \
            .format("json") \
            .schema(schema) \
            .option("path", input_path) \
            .option("maxFilesPerTrigger", 1) \
            .load()
    
    else:
        raise ValueError(f"Unsupported streaming source type: {source_type}")
    
    # Add ingestion timestamp
    stream_with_timestamp = parsed_stream.withColumn("ingestion_timestamp", current_timestamp())
    
    return stream_with_timestamp


def setup_streaming_sinks(alerts_df: DataFrame,
                         config: Dict[str, Any],
                         logger) -> list:
    """
    Setup streaming sinks for alerts output
    
    Args:
        alerts_df: DataFrame with alerts
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        List of streaming queries
    """
    streaming_config = config.get('streaming', {})
    sinks_config = streaming_config.get('sinks', {})
    queries = []
    
    # Console sink for debugging
    if sinks_config.get('console', {}).get('enabled', True):
        console_query = alerts_df.filter(col("is_anomaly") == 1) \
            .writeStream \
            .outputMode("append") \
            .format("console") \
            .option("truncate", False) \
            .option("numRows", 20) \
            .trigger(processingTime='30 seconds') \
            .start()
        queries.append(console_query)
        logger.info("Console sink started for alerts")
    
    # File sink for alerts
    if sinks_config.get('file', {}).get('enabled', True):
        file_config = sinks_config.get('file', {})
        output_path = file_config.get('path', '/streaming/alerts')
        checkpoint_path = file_config.get('checkpoint', '/streaming/checkpoints/alerts')
        
        # Select relevant columns for alerts
        alert_columns = [
            "step", "type", "amount", "nameOrig", "nameDest",
            "prediction", "anomaly_score", "is_anomaly", 
            "alert_threshold", "processing_timestamp", "batch_id",
            "isFraud"  # Include for evaluation
        ]
        
        # Filter existing columns
        existing_cols = [col for col in alert_columns if col in alerts_df.columns]
        
        file_query = alerts_df.filter(col("is_anomaly") == 1) \
            .select(*existing_cols) \
            .writeStream \
            .outputMode("append") \
            .format("parquet") \
            .option("path", output_path) \
            .option("checkpointLocation", checkpoint_path) \
            .partitionBy("batch_id") \
            .trigger(processingTime='60 seconds') \
            .start()
        queries.append(file_query)
        logger.info(f"File sink started: {output_path}")
    
    # Kafka sink for real-time alerting
    if sinks_config.get('kafka', {}).get('enabled', False):
        kafka_config = sinks_config.get('kafka', {})
        bootstrap_servers = kafka_config.get('bootstrap_servers', 'localhost:9092')
        topic = kafka_config.get('topic', 'fraud-alerts')
        
        # Prepare alerts for Kafka (JSON format)
        kafka_alerts = alerts_df.filter(col("is_anomaly") == 1) \
            .select(
                to_json(struct(
                    col("step"),
                    col("type"),
                    col("amount"),
                    col("nameOrig"),
                    col("nameDest"),
                    col("anomaly_score"),
                    col("processing_timestamp"),
                    col("batch_id")
                )).alias("value")
            )
        
        kafka_query = kafka_alerts \
            .writeStream \
            .outputMode("append") \
            .format("kafka") \
            .option("kafka.bootstrap.servers", bootstrap_servers) \
            .option("topic", topic) \
            .option("checkpointLocation", "/streaming/checkpoints/kafka") \
            .trigger(processingTime='10 seconds') \
            .start()
        queries.append(kafka_query)
        logger.info(f"Kafka sink started: {topic}")
    
    return queries


def create_monitoring_query(alerts_df: DataFrame,
                          config: Dict[str, Any],
                          logger):
    """
    Create monitoring query for streaming metrics
    
    Args:
        alerts_df: DataFrame with alerts
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Streaming query for monitoring
    """
    # Aggregate metrics in sliding windows
    windowed_metrics = alerts_df \
        .withWatermark("processing_timestamp", "5 minutes") \
        .groupBy(
            window(col("processing_timestamp"), "5 minutes", "1 minute")
        ).agg(
            count("*").alias("total_transactions"),
            sum("is_anomaly").alias("total_alerts"),
            avg("anomaly_score").alias("avg_anomaly_score"),
            max("anomaly_score").alias("max_anomaly_score"),
            stddev("anomaly_score").alias("stddev_anomaly_score")
        ).select(
            col("window.start").alias("window_start"),
            col("window.end").alias("window_end"),
            col("total_transactions"),
            col("total_alerts"),
            (col("total_alerts") / col("total_transactions") * 100).alias("alert_rate_percent"),
            col("avg_anomaly_score"),
            col("max_anomaly_score"),
            col("stddev_anomaly_score")
        )
    
    # Console output for monitoring
    monitoring_query = windowed_metrics \
        .writeStream \
        .outputMode("update") \
        .format("console") \
        .option("truncate", False) \
        .trigger(processingTime='60 seconds') \
        .start()
    
    logger.info("Monitoring query started")
    return monitoring_query


def run_streaming_fraud_detection(spark: SparkSession,
                                 config: Dict[str, Any],
                                 logger,
                                 execution_id: str):
    """
    Run streaming fraud detection pipeline
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
        logger: Logger instance
        execution_id: Execution ID
    """
    logger.set_step("streaming_setup")
    
    # Load models and pipelines
    with log_execution_time(logger, "load_artifacts"):
        feature_pipeline, model, threshold, cluster_stats = create_feature_pipeline_for_streaming(
            spark, config, logger
        )
    
    # Setup streaming source
    with log_execution_time(logger, "setup_source"):
        streaming_df = setup_streaming_source(spark, config, logger)
    
    # Create transformation pipeline
    transform_batch = create_streaming_transformation_pipeline(
        feature_pipeline, model, threshold, cluster_stats, config, logger
    )
    
    logger.set_step("streaming_processing")
    
    # Apply transformations to streaming data
    alerts_stream = streaming_df.transform(lambda df: transform_batch(df, 0))  # Will be updated per batch
    
    # Setup output sinks
    with log_execution_time(logger, "setup_sinks"):
        sink_queries = setup_streaming_sinks(alerts_stream, config, logger)
    
    # Setup monitoring
    monitoring_query = create_monitoring_query(alerts_stream, config, logger)
    all_queries = sink_queries + [monitoring_query]
    
    logger.info("Streaming fraud detection started",
               execution_id=execution_id,
               threshold=threshold,
               num_sinks=len(sink_queries))
    
    return all_queries


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="Streaming Fraud Detection Pipeline")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--duration", type=int, help="Run duration in seconds (for testing)")
    args = parser.parse_args()
    
    # Generate execution ID
    execution_id = generate_execution_id()
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        # Initialize logger
        logger = get_logger("stream_alert", config, execution_id)
        logger.info("Starting streaming fraud detection pipeline",
                   execution_id=execution_id,
                   config_file=args.config)
        
        # Build Spark session with streaming optimizations
        with log_execution_time(logger, "spark_session_creation"):
            # Update config for streaming
            streaming_spark_config = config.get('spark', {}).copy()
            streaming_spark_config.update({
                'spark.sql.streaming.metricsEnabled': 'true',
                'spark.sql.streaming.ui.enabled': 'true',
                'spark.sql.adaptive.enabled': 'false',  # Disable AQE for streaming
                'spark.sql.adaptive.coalescePartitions.enabled': 'false'
            })
            config['spark'] = streaming_spark_config
            
            spark = build_spark_session(config, app_name="FraudDetection-Streaming")
        
        try:
            # Run streaming pipeline
            start_time = time.time()
            
            queries = run_streaming_fraud_detection(spark, config, logger, execution_id)
            
            logger.info("All streaming queries started successfully",
                       query_count=len(queries))
            
            # Wait for termination
            if args.duration:
                logger.info(f"Running for {args.duration} seconds")
                time.sleep(args.duration)
                
                # Stop all queries
                for query in queries:
                    query.stop()
                logger.info("All queries stopped")
            else:
                logger.info("Streaming indefinitely. Press Ctrl+C to stop.")
                # Wait for all queries to terminate
                for query in queries:
                    query.awaitTermination()
            
            processing_time = time.time() - start_time
            logger.info("Streaming fraud detection completed",
                       total_runtime_seconds=round(processing_time, 2))
            
            return 0
            
        finally:
            spark.stop()
            
    except KeyboardInterrupt:
        logger.info("Streaming pipeline interrupted by user")
        return 0
    except Exception as e:
        logger.error(f"Streaming pipeline failed: {str(e)}",
                    error_type=type(e).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())