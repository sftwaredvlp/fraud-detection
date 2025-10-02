#!/usr/bin/env python3
"""
KMeans Training Pipeline
Trains anomaly detection model using KMeans clustering
"""

import argparse
import sys
import time
import json
import numpy as np
from typing import Dict, Any, List, Tuple

# Add src to path for imports
sys.path.append('/app/src')

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, current_timestamp, lit, sqrt, pow as spark_pow
from pyspark.ml.clustering import KMeans
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.mllib.stat import Statistics

from utils.spark_session import build_spark_session, load_config
from utils.logging_utils import get_logger, log_execution_time, generate_execution_id
from utils.io_utils import read_parquet, write_json, get_dataframe_info
from utils.metrics_utils import MetricsCollector


def calculate_cluster_statistics(df: DataFrame, 
                                model,
                                config: Dict[str, Any],
                                logger) -> Dict[str, Any]:
    """
    Calculate cluster statistics for anomaly threshold determination
    
    Args:
        df: DataFrame with predictions
        model: Trained KMeans model
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Dictionary with cluster statistics
    """
    logger.info("Calculating cluster statistics")
    
    # Get cluster centers
    centers = model.clusterCenters()
    k = len(centers)
    
    cluster_stats = {}
    
    for cluster_id in range(k):
        # Filter data for this cluster
        cluster_df = df.filter(col("prediction") == cluster_id)
        cluster_count = cluster_df.count()
        
        if cluster_count == 0:
            continue
            
        # Calculate distances to cluster center for this cluster's points
        center = centers[cluster_id]
        
        # Calculate distance using Spark SQL functions
        # Assuming scaled_features is the vector column used for clustering
        feature_col = "scaled_features" if "scaled_features" in df.columns else "features"
        
        # For simplicity, we'll collect a sample to calculate statistics
        # In production, you might want to use Spark's built-in functions
        sample_size = min(10000, cluster_count)
        sample_df = cluster_df.sample(fraction=sample_size/cluster_count, seed=42) if cluster_count > sample_size else cluster_df
        
        # Collect sample data for distance calculation
        sample_vectors = sample_df.select(feature_col).rdd.map(lambda row: row[0].toArray()).collect()
        
        # Calculate distances
        distances = []
        for vector in sample_vectors:
            distance = np.sqrt(np.sum((vector - center) ** 2))
            distances.append(float(distance))
        
        if distances:
            cluster_stats[str(cluster_id)] = {
                "count": int(cluster_count),
                "center": [float(x) for x in center],
                "mean_distance": float(np.mean(distances)),
                "std_distance": float(np.std(distances)),
                "min_distance": float(np.min(distances)),
                "max_distance": float(np.max(distances)),
                "percentiles": {
                    "p50": float(np.percentile(distances, 50)),
                    "p75": float(np.percentile(distances, 75)),
                    "p90": float(np.percentile(distances, 90)),
                    "p95": float(np.percentile(distances, 95)),
                    "p99": float(np.percentile(distances, 99))
                }
            }
            
        logger.info(f"Cluster {cluster_id} statistics calculated", 
                   count=cluster_count,
                   mean_distance=cluster_stats[str(cluster_id)]["mean_distance"] if str(cluster_id) in cluster_stats else 0)
    
    logger.info(f"Calculated statistics for {len(cluster_stats)} clusters")
    return cluster_stats


def calculate_anomaly_threshold(df: DataFrame,
                               model,
                               config: Dict[str, Any],
                               logger) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate anomaly detection threshold based on distance distribution
    
    Args:
        df: DataFrame with predictions and distances
        model: Trained KMeans model
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Tuple of (threshold_value, analysis_results)
    """
    logger.info("Calculating anomaly threshold")
    
    # Get anomaly detection configuration
    anomaly_config = config.get('model', {}).get('anomaly_detection', {})
    threshold_percentile = anomaly_config.get('threshold_percentile', 0.995)
    normalize_by_cluster_std = anomaly_config.get('normalize_by_cluster_std', True)
    
    # Calculate cluster statistics
    cluster_stats = calculate_cluster_statistics(df, model, config, logger)
    
    # Collect all distances for threshold calculation
    all_distances = []
    
    # Sample data for threshold calculation (to manage memory)
    sample_fraction = min(1.0, 100000 / df.count()) if df.count() > 100000 else 1.0
    sample_df = df.sample(fraction=sample_fraction, seed=42)
    
    # Calculate distances for sampled data
    feature_col = "scaled_features" if "scaled_features" in df.columns else "features"
    centers = model.clusterCenters()
    
    # Collect sample for distance calculation
    sample_data = sample_df.select("prediction", feature_col).collect()
    
    for row in sample_data:
        cluster_id = row["prediction"]
        feature_vector = row[feature_col].toArray()
        center = centers[cluster_id]
        
        # Calculate Euclidean distance
        distance = np.sqrt(np.sum((feature_vector - center) ** 2))
        
        # Normalize by cluster standard deviation if enabled
        if normalize_by_cluster_std and str(cluster_id) in cluster_stats:
            cluster_std = cluster_stats[str(cluster_id)]["std_distance"]
            if cluster_std > 0:
                normalized_distance = distance / cluster_std
            else:
                normalized_distance = distance
        else:
            normalized_distance = distance
            
        all_distances.append(float(normalized_distance))
    
    # Calculate threshold at specified percentile
    if all_distances:
        threshold = float(np.percentile(all_distances, threshold_percentile * 100))
        
        # Analysis results
        analysis = {
            "threshold_percentile": threshold_percentile,
            "threshold_value": threshold,
            "sample_size": len(all_distances),
            "distance_statistics": {
                "mean": float(np.mean(all_distances)),
                "std": float(np.std(all_distances)),
                "min": float(np.min(all_distances)),
                "max": float(np.max(all_distances)),
                "percentiles": {
                    "p50": float(np.percentile(all_distances, 50)),
                    "p90": float(np.percentile(all_distances, 90)),
                    "p95": float(np.percentile(all_distances, 95)),
                    "p99": float(np.percentile(all_distances, 99)),
                    "p999": float(np.percentile(all_distances, 99.9))
                }
            },
            "normalize_by_cluster_std": normalize_by_cluster_std,
            "cluster_statistics": cluster_stats
        }
        
        logger.info(f"Anomaly threshold calculated",
                   threshold=threshold,
                   percentile=threshold_percentile,
                   sample_size=len(all_distances),
                   mean_distance=analysis["distance_statistics"]["mean"])
        
        return threshold, analysis
    else:
        raise ValueError("No distance data available for threshold calculation")


def train_kmeans_model(spark: SparkSession,
                      config: Dict[str, Any],
                      logger,
                      metrics_collector: MetricsCollector,
                      execution_id: str) -> Tuple[object, float, Dict[str, Any]]:
    """
    Train KMeans anomaly detection model
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
        logger: Logger instance
        metrics_collector: Metrics collector
        execution_id: Execution ID
        
    Returns:
        Tuple of (fitted_model, threshold, cluster_stats)
    """
    logger.set_step("kmeans_training")
    
    # Get paths from config
    gold_path = config.get('data', {}).get('lake', {}).get('gold', '/lake/gold')
    artifacts_base = config.get('data', {}).get('artifacts', {}).get('base', '/artifacts')
    
    logger.info(f"Starting KMeans training from {gold_path}")
    
    # Read Gold data
    with log_execution_time(logger, "read_gold_data"):
        gold_df = read_parquet(spark, gold_path)
    
    # Log input info
    input_info = get_dataframe_info(gold_df)
    logger.info("Gold data loaded", **input_info)
    
    # Sample data if configured for development/training
    sample_size = config.get('development', {}).get('sample_size')
    training_df = gold_df
    
    if sample_size and sample_size < input_info.get('row_count', 0):
        logger.info(f"Sampling {sample_size} rows for training")
        training_df = gold_df.sample(fraction=sample_size / input_info.get('row_count', 1), seed=42)
        sampled_info = get_dataframe_info(training_df)
        logger.info("Training data sampled", **sampled_info)
    
    # Get model configuration
    model_config = config.get('model', {})
    kmeans_config = model_config.get('kmeans', {})
    
    k = kmeans_config.get('k', 10)
    max_iter = kmeans_config.get('max_iter', 100)
    tol = kmeans_config.get('tol', 1e-4)
    seed = kmeans_config.get('seed', 42)
    
    # Determine feature column to use
    feature_col = "scaled_features" if "scaled_features" in training_df.columns else "features"
    logger.info(f"Using feature column: {feature_col}")
    
    # Configure KMeans
    kmeans = KMeans(
        k=k,
        maxIter=max_iter,
        tol=tol,
        seed=seed,
        featuresCol=feature_col,
        predictionCol="prediction"
    )
    
    logger.info(f"KMeans configured", k=k, max_iter=max_iter, tol=tol, seed=seed)
    
    # Train model
    with log_execution_time(logger, "kmeans_training"):
        model = kmeans.fit(training_df)
    
    # Make predictions on training data for threshold calculation
    with log_execution_time(logger, "training_predictions"):
        predictions_df = model.transform(training_df)
    
    # Calculate anomaly threshold and cluster statistics
    with log_execution_time(logger, "threshold_calculation"):
        threshold, analysis_results = calculate_anomaly_threshold(
            predictions_df, model, config, logger
        )
    
    # Save model
    model_path = f"{artifacts_base}/kmeans_model"
    with log_execution_time(logger, "save_model"):
        model.write().overwrite().save(model_path)
        logger.info(f"KMeans model saved to {model_path}")
    
    # Save threshold
    threshold_path = f"{artifacts_base}/threshold.json"
    threshold_data = {
        "anomaly_threshold": threshold,
        "threshold_percentile": analysis_results["threshold_percentile"],
        "model_version": "v1.0",
        "training_timestamp": time.time(),
        "execution_id": execution_id
    }
    write_json(threshold_data, threshold_path)
    logger.info(f"Threshold saved to {threshold_path}")
    
    # Save cluster statistics
    cluster_stats_path = f"{artifacts_base}/cluster_stats.json"
    cluster_data = {
        "cluster_statistics": analysis_results["cluster_statistics"],
        "distance_statistics": analysis_results["distance_statistics"],
        "model_parameters": {
            "k": k,
            "max_iter": max_iter,
            "tol": tol,
            "seed": seed,
            "feature_column": feature_col
        },
        "training_info": {
            "training_rows": training_df.count(),
            "original_rows": input_info.get('row_count', 0),
            "sample_fraction": sample_size / input_info.get('row_count', 1) if sample_size else 1.0
        },
        "training_timestamp": time.time(),
        "execution_id": execution_id
    }
    write_json(cluster_data, cluster_stats_path)
    logger.info(f"Cluster statistics saved to {cluster_stats_path}")
    
    # Collect training metrics
    training_rows = training_df.count()
    artifacts_created = [model_path, threshold_path, cluster_stats_path]
    
    model_metrics = metrics_collector.track_model_training(
        model_name="KMeans_AnomalyDetection",
        training_rows=training_rows,
        num_clusters=k,
        threshold_percentile=analysis_results["threshold_percentile"],
        anomaly_threshold=threshold,
        cluster_stats=analysis_results["cluster_statistics"],
        training_time=0,  # Will be set by caller
        model_path=model_path,
        artifacts=artifacts_created
    )
    
    logger.info("KMeans training completed successfully",
               model_path=model_path,
               threshold=threshold,
               clusters=k,
               training_rows=training_rows,
               artifacts_created=len(artifacts_created))
    
    return model, threshold, analysis_results["cluster_statistics"]


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="KMeans Training Pipeline")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--input", help="Override input Gold path")
    args = parser.parse_args()
    
    # Generate execution ID
    execution_id = generate_execution_id()
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        # Override paths if provided
        if args.input:
            config['data']['lake']['gold'] = args.input
        
        # Initialize logger
        logger = get_logger("train_kmeans", config, execution_id)
        logger.info("Starting KMeans training pipeline",
                   execution_id=execution_id,
                   config_file=args.config)
        
        # Build Spark session
        with log_execution_time(logger, "spark_session_creation"):
            spark = build_spark_session(config, app_name="FraudDetection-Training")
        
        # Initialize metrics collector
        metrics_collector = MetricsCollector(config, logger, execution_id)
        
        # Collect Spark metrics
        spark_metrics = metrics_collector.collect_spark_metrics(spark)
        logger.info("Spark session initialized", **spark_metrics)
        
        try:
            # Run KMeans training
            start_time = time.time()
            
            model, threshold, cluster_stats = train_kmeans_model(
                spark, config, logger, metrics_collector, execution_id
            )
            
            processing_time = time.time() - start_time
            
            logger.info("KMeans training pipeline completed successfully",
                       total_processing_time_seconds=round(processing_time, 2),
                       threshold=threshold,
                       clusters=len(cluster_stats))
            
            # Save metrics summary
            summary_path = metrics_collector.save_stage_metrics_summary()
            logger.info(f"Metrics summary saved", summary_path=summary_path)
            
            return 0
            
        finally:
            spark.stop()
            
    except Exception as e:
        logger.error(f"KMeans training pipeline failed: {str(e)}",
                    error_type=type(e).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())