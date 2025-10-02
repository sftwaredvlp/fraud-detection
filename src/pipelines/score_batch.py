#!/usr/bin/env python3
"""
Batch Scoring Pipeline
Scores data using trained KMeans model and generates fraud alerts
"""

import argparse
import sys
import time
import json
import numpy as np
from typing import Dict, Any, List

# Add src to path for imports
sys.path.append('/app/src')

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, current_timestamp, lit, udf, when, desc
from pyspark.sql.types import DoubleType, IntegerType
from pyspark.ml.clustering import KMeansModel
from pyspark.ml.feature import VectorAssembler

from utils.spark_session import build_spark_session, load_config
from utils.logging_utils import get_logger, log_execution_time, generate_execution_id
from utils.io_utils import read_parquet, read_json, atomic_overwrite, get_dataframe_info
from utils.metrics_utils import MetricsCollector


def load_trained_model_and_threshold(config: Dict[str, Any], logger) -> tuple:
    """
    Load trained KMeans model and anomaly threshold
    
    Args:
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Tuple of (model, threshold, cluster_stats)
    """
    artifacts_base = config.get('data', {}).get('artifacts', {}).get('base', '/artifacts')
    
    # Load model
    model_path = f"{artifacts_base}/kmeans_model"
    try:
        model = KMeansModel.load(model_path)
        logger.info(f"Model loaded from {model_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {model_path}: {str(e)}")
    
    # Load threshold
    threshold_path = f"{artifacts_base}/threshold.json"
    try:
        threshold_data = read_json(threshold_path)
        threshold = threshold_data.get('anomaly_threshold')
        if threshold is None:
            raise ValueError("Anomaly threshold not found in threshold file")
        logger.info(f"Threshold loaded: {threshold}")
    except Exception as e:
        raise RuntimeError(f"Failed to load threshold from {threshold_path}: {str(e)}")
    
    # Load cluster statistics
    cluster_stats_path = f"{artifacts_base}/cluster_stats.json"
    try:
        cluster_data = read_json(cluster_stats_path)
        cluster_stats = cluster_data.get('cluster_statistics', {})
        logger.info(f"Cluster statistics loaded for {len(cluster_stats)} clusters")
    except Exception as e:
        logger.warning(f"Failed to load cluster statistics from {cluster_stats_path}: {str(e)}")
        cluster_stats = {}
    
    return model, threshold, cluster_stats


def calculate_anomaly_scores(df: DataFrame,
                            model,
                            cluster_stats: Dict[str, Any],
                            config: Dict[str, Any],
                            logger) -> DataFrame:
    """
    Calculate anomaly scores based on distance to cluster centers
    
    Args:
        df: DataFrame with predictions
        model: Trained KMeans model
        cluster_stats: Cluster statistics
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        DataFrame with anomaly scores
    """
    logger.info("Calculating anomaly scores")
    
    # Get anomaly detection configuration
    anomaly_config = config.get('model', {}).get('anomaly_detection', {})
    normalize_by_cluster_std = anomaly_config.get('normalize_by_cluster_std', True)
    
    # Get cluster centers
    centers = model.clusterCenters()
    feature_col = "scaled_features" if "scaled_features" in df.columns else "features"
    
    # Create UDF for distance calculation
    def calculate_distance_and_score(features, prediction):
        if features is None or prediction is None:
            return 0.0, 0.0
            
        try:
            # Get cluster center
            center = centers[int(prediction)]
            feature_array = features.toArray()
            
            # Calculate Euclidean distance
            distance = float(np.sqrt(np.sum((feature_array - center) ** 2)))
            
            # Normalize by cluster standard deviation if enabled and available
            if normalize_by_cluster_std and str(prediction) in cluster_stats:
                cluster_std = cluster_stats[str(prediction)].get('std_distance', 1.0)
                if cluster_std > 0:
                    normalized_distance = distance / cluster_std
                else:
                    normalized_distance = distance
            else:
                normalized_distance = distance
            
            # Convert to anomaly score (higher distance = higher anomaly score)
            # Use sigmoid-like transformation to bound between 0 and 1
            anomaly_score = min(1.0, max(0.0, normalized_distance / 10.0))  # Scale factor can be tuned
            
            return float(distance), float(anomaly_score)
            
        except Exception as e:
            logger.warning(f"Error calculating distance for prediction {prediction}: {str(e)}")
            return 0.0, 0.0
    
    # Create UDF
    distance_udf = udf(lambda features, pred: calculate_distance_and_score(features, pred)[0], DoubleType())
    score_udf = udf(lambda features, pred: calculate_distance_and_score(features, pred)[1], DoubleType())
    
    # Apply UDFs to calculate distances and scores
    scored_df = df.withColumn("distance_to_center", distance_udf(col(feature_col), col("prediction"))) \
                  .withColumn("anomaly_score", score_udf(col(feature_col), col("prediction")))
    
    logger.info("Anomaly scores calculated")
    return scored_df


def generate_alerts(df: DataFrame,
                   threshold: float,
                   config: Dict[str, Any],
                   logger) -> DataFrame:
    """
    Generate fraud alerts based on anomaly scores
    
    Args:
        df: DataFrame with anomaly scores
        threshold: Anomaly threshold
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        DataFrame with alert flags
    """
    logger.info(f"Generating alerts with threshold: {threshold}")
    
    # Add alert flag based on threshold
    alerts_df = df.withColumn(
        "is_anomaly",
        when(col("anomaly_score") > threshold, 1).otherwise(0)
    )
    
    # Add alert metadata
    alerts_df = alerts_df.withColumn("alert_threshold", lit(threshold)) \
                        .withColumn("alert_timestamp", current_timestamp()) \
                        .withColumn("alert_reason", 
                                  when(col("is_anomaly") == 1, "Anomaly score exceeds threshold").otherwise("Normal"))
    
    # Count alerts
    total_records = alerts_df.count()
    alert_records = alerts_df.filter(col("is_anomaly") == 1).count()
    alert_rate = alert_records / total_records if total_records > 0 else 0
    
    logger.info(f"Alerts generated",
               total_records=total_records,
               alert_records=alert_records,
               alert_rate=round(alert_rate * 100, 2))
    
    return alerts_df


def save_top_alerts(df: DataFrame,
                   config: Dict[str, Any],
                   execution_id: str,
                   logger,
                   top_n: int = 1000) -> None:
    """
    Save top N alerts for investigation
    
    Args:
        df: DataFrame with alerts
        config: Configuration dictionary
        execution_id: Execution ID
        logger: Logger instance
        top_n: Number of top alerts to save
    """
    logger.info(f"Saving top {top_n} alerts")
    
    # Get output path
    alerts_batch_path = config.get('data', {}).get('outputs', {}).get('alerts', {}).get('batch', '/outputs/alerts/batch')
    
    # Filter and sort alerts
    alerts_only = df.filter(col("is_anomaly") == 1)
    
    if alerts_only.count() == 0:
        logger.info("No alerts to save")
        return
    
    # Select relevant columns for alerts
    alert_columns = [
        "step", "type", "amount", "nameOrig", "nameDest",
        "prediction", "distance_to_center", "anomaly_score", 
        "is_anomaly", "alert_threshold", "alert_timestamp", 
        "alert_reason", "isFraud"  # Include actual fraud flag for evaluation
    ]
    
    # Filter to existing columns
    existing_alert_cols = [col for col in alert_columns if col in alerts_only.columns]
    
    # Get top alerts by anomaly score
    top_alerts = alerts_only.select(*existing_alert_cols) \
                           .orderBy(desc("anomaly_score")) \
                           .limit(top_n)
    
    # Add execution metadata
    top_alerts_with_meta = top_alerts.withColumn("batch_execution_id", lit(execution_id)) \
                                    .withColumn("batch_timestamp", current_timestamp())
    
    # Save as both Parquet and CSV for different use cases
    timestamp = int(time.time())
    
    # Parquet for downstream processing
    parquet_path = f"{alerts_batch_path}/parquet/batch_{timestamp}"
    atomic_overwrite(top_alerts_with_meta, parquet_path, coalesce_partitions=1)
    logger.info(f"Top alerts saved to Parquet: {parquet_path}")
    
    # CSV for human review
    csv_path = f"{alerts_batch_path}/csv/batch_{timestamp}.csv"
    top_alerts_with_meta.coalesce(1).write.mode("overwrite").option("header", True).csv(csv_path)
    logger.info(f"Top alerts saved to CSV: {csv_path}")


def score_batch_data(spark: SparkSession,
                    config: Dict[str, Any],
                    logger,
                    metrics_collector: MetricsCollector,
                    execution_id: str) -> DataFrame:
    """
    Score batch data and generate alerts
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
        logger: Logger instance
        metrics_collector: Metrics collector
        execution_id: Execution ID
        
    Returns:
        Scored DataFrame with alerts
    """
    logger.set_step("batch_scoring")
    
    # Get paths from config
    gold_path = config.get('data', {}).get('lake', {}).get('gold', '/lake/gold')
    
    logger.info(f"Starting batch scoring from {gold_path}")
    
    # Load trained model and threshold
    with log_execution_time(logger, "load_model_artifacts"):
        model, threshold, cluster_stats = load_trained_model_and_threshold(config, logger)
    
    # Read Gold data
    with log_execution_time(logger, "read_gold_data"):
        gold_df = read_parquet(spark, gold_path)
    
    # Log input info
    input_info = get_dataframe_info(gold_df)
    logger.info("Gold data loaded for scoring", **input_info)
    
    # Sample data if configured for development
    sample_size = config.get('development', {}).get('sample_size')
    scoring_df = gold_df
    
    if sample_size and sample_size < input_info.get('row_count', 0):
        logger.info(f"Sampling {sample_size} rows for scoring")
        scoring_df = gold_df.sample(fraction=sample_size / input_info.get('row_count', 1), seed=42)
        sampled_info = get_dataframe_info(scoring_df)
        logger.info("Scoring data sampled", **sampled_info)
    
    # Make predictions using trained model
    feature_col = "scaled_features" if "scaled_features" in scoring_df.columns else "features"
    
    with log_execution_time(logger, "model_predictions"):
        predictions_df = model.transform(scoring_df)
    
    # Calculate anomaly scores
    with log_execution_time(logger, "anomaly_scoring"):
        scored_df = calculate_anomaly_scores(predictions_df, model, cluster_stats, config, logger)
    
    # Generate alerts
    with log_execution_time(logger, "alert_generation"):
        alerts_df = generate_alerts(scored_df, threshold, config, logger)
    
    # Save top alerts
    with log_execution_time(logger, "save_alerts"):
        save_top_alerts(alerts_df, config, execution_id, logger)
    
    # Collect metrics
    total_records = alerts_df.count()
    alert_records = alerts_df.filter(col("is_anomaly") == 1).count()
    
    # Calculate fraud detection metrics if isFraud column exists
    fraud_metrics = {}
    if "isFraud" in alerts_df.columns:
        # True positives: alerts that are actually fraud
        tp = alerts_df.filter((col("is_anomaly") == 1) & (col("isFraud") == 1)).count()
        # False positives: alerts that are not fraud
        fp = alerts_df.filter((col("is_anomaly") == 1) & (col("isFraud") == 0)).count()
        # False negatives: fraud that wasn't alerted
        fn = alerts_df.filter((col("is_anomaly") == 0) & (col("isFraud") == 1)).count()
        # True negatives: non-fraud that wasn't alerted
        tn = alerts_df.filter((col("is_anomaly") == 0) & (col("isFraud") == 0)).count()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        fraud_metrics = {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4)
        }
        
        logger.info("Fraud detection metrics calculated", **fraud_metrics)
    
    metrics_collector.track_pipeline_stage(
        stage_name="batch_scoring",
        input_df=scoring_df,
        output_df=alerts_df,
        additional_metrics={
            "threshold_used": threshold,
            "alert_rate": alert_records / total_records if total_records > 0 else 0,
            "alerts_generated": alert_records,
            **fraud_metrics
        }
    )
    
    logger.info("Batch scoring completed successfully",
               input_rows=input_info.get('row_count', 0),
               scored_rows=total_records,
               alerts_generated=alert_records,
               alert_rate=round(alert_records / total_records * 100, 2) if total_records > 0 else 0)
    
    return alerts_df


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="Batch Scoring Pipeline")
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
        logger = get_logger("score_batch", config, execution_id)
        logger.info("Starting batch scoring pipeline",
                   execution_id=execution_id,
                   config_file=args.config)
        
        # Build Spark session
        with log_execution_time(logger, "spark_session_creation"):
            spark = build_spark_session(config, app_name="FraudDetection-BatchScoring")
        
        # Initialize metrics collector
        metrics_collector = MetricsCollector(config, logger, execution_id)
        
        # Collect Spark metrics
        spark_metrics = metrics_collector.collect_spark_metrics(spark)
        logger.info("Spark session initialized", **spark_metrics)
        
        try:
            # Run batch scoring
            start_time = time.time()
            
            alerts_df = score_batch_data(spark, config, logger, metrics_collector, execution_id)
            
            processing_time = time.time() - start_time
            
            # Final metrics
            final_info = get_dataframe_info(alerts_df)
            total_alerts = alerts_df.filter(col("is_anomaly") == 1).count()
            
            logger.info("Batch scoring pipeline completed successfully",
                       total_processing_time_seconds=round(processing_time, 2),
                       final_row_count=final_info.get('row_count', 0),
                       total_alerts=total_alerts)
            
            # Save metrics summary
            metrics_collector.track_pipeline_stage(
                stage_name="batch_scoring_complete",
                output_df=alerts_df,
                processing_time=processing_time
            )
            
            summary_path = metrics_collector.save_stage_metrics_summary()
            logger.info(f"Metrics summary saved", summary_path=summary_path)
            
            return 0
            
        finally:
            spark.stop()
            
    except Exception as e:
        logger.error(f"Batch scoring pipeline failed: {str(e)}",
                    error_type=type(e).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())