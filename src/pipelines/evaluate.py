#!/usr/bin/env python3
"""
Model Evaluation Module
Evaluates fraud detection model performance with comprehensive metrics
"""

import argparse
import sys
import time
import json
import numpy as np
from typing import Dict, Any, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path for imports
sys.path.append('/app/src')

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, when, count, sum as spark_sum, avg, desc, asc, expr
from pyspark.sql.types import DoubleType
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from utils.spark_session import build_spark_session, load_config
from utils.logging_utils import get_logger, log_execution_time, generate_execution_id
from utils.io_utils import read_parquet, atomic_overwrite, get_dataframe_info
from utils.metrics_utils import MetricsCollector


def calculate_confusion_matrix_metrics(df: DataFrame, logger) -> Dict[str, float]:
    """
    Calculate confusion matrix and derived metrics
    
    Args:
        df: DataFrame with is_anomaly and isFraud columns
        logger: Logger instance
        
    Returns:
        Dictionary with confusion matrix metrics
    """
    logger.info("Calculating confusion matrix metrics")
    
    # Calculate confusion matrix components
    tp = df.filter((col("is_anomaly") == 1) & (col("isFraud") == 1)).count()
    fp = df.filter((col("is_anomaly") == 1) & (col("isFraud") == 0)).count()
    fn = df.filter((col("is_anomaly") == 0) & (col("isFraud") == 1)).count()
    tn = df.filter((col("is_anomaly") == 0) & (col("isFraud") == 0)).count()
    
    total = tp + fp + fn + tn
    
    # Calculate derived metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    
    # False positive rate and True positive rate for ROC
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = recall  # Same as recall
    
    # Matthews Correlation Coefficient
    numerator = (tp * tn) - (fp * fn)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = numerator / denominator if denominator > 0 else 0.0
    
    metrics = {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "total_samples": total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1_score, 4),
        "accuracy": round(accuracy, 4),
        "false_positive_rate": round(fpr, 4),
        "true_positive_rate": round(tpr, 4),
        "matthews_correlation_coefficient": round(mcc, 4)
    }
    
    logger.info("Confusion matrix calculated", **metrics)
    return metrics


def calculate_auc_metrics(df: DataFrame, logger) -> Dict[str, float]:
    """
    Calculate AUC-ROC and AUC-PR metrics
    
    Args:
        df: DataFrame with anomaly_score and isFraud columns
        logger: Logger instance
        
    Returns:
        Dictionary with AUC metrics
    """
    logger.info("Calculating AUC metrics")
    
    # Prepare data for evaluation
    evaluation_df = df.select(
        col("isFraud").cast(DoubleType()).alias("label"),
        col("anomaly_score").alias("prediction")
    ).filter(col("prediction").isNotNull())
    
    if evaluation_df.count() == 0:
        logger.warning("No valid data for AUC calculation")
        return {"auc_roc": 0.0, "auc_pr": 0.0}
    
    # Calculate AUC-ROC
    try:
        roc_evaluator = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="prediction",
            metricName="areaUnderROC"
        )
        auc_roc = roc_evaluator.evaluate(evaluation_df)
    except Exception as e:
        logger.warning(f"Failed to calculate AUC-ROC: {str(e)}")
        auc_roc = 0.0
    
    # Calculate AUC-PR
    try:
        pr_evaluator = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="prediction",
            metricName="areaUnderPR"
        )
        auc_pr = pr_evaluator.evaluate(evaluation_df)
    except Exception as e:
        logger.warning(f"Failed to calculate AUC-PR: {str(e)}")
        auc_pr = 0.0
    
    metrics = {
        "auc_roc": round(auc_roc, 4),
        "auc_pr": round(auc_pr, 4)
    }
    
    logger.info("AUC metrics calculated", **metrics)
    return metrics


def calculate_recall_at_k(df: DataFrame, k_values: List[int], logger) -> Dict[str, float]:
    """
    Calculate Recall@K metrics
    
    Args:
        df: DataFrame with anomaly_score and isFraud columns
        k_values: List of K values for Recall@K
        logger: Logger instance
        
    Returns:
        Dictionary with Recall@K metrics
    """
    logger.info(f"Calculating Recall@K for K values: {k_values}")
    
    total_fraud = df.filter(col("isFraud") == 1).count()
    
    if total_fraud == 0:
        logger.warning("No fraud cases found for Recall@K calculation")
        return {f"recall_at_{k}": 0.0 for k in k_values}
    
    # Sort by anomaly score (descending)
    sorted_df = df.orderBy(desc("anomaly_score"))
    
    recall_metrics = {}
    
    for k in k_values:
        if k <= 0:
            recall_metrics[f"recall_at_{k}"] = 0.0
            continue
            
        # Get top K predictions
        top_k = sorted_df.limit(k)
        
        # Count true positives in top K
        tp_at_k = top_k.filter(col("isFraud") == 1).count()
        
        # Calculate recall@K
        recall_at_k = tp_at_k / total_fraud
        recall_metrics[f"recall_at_{k}"] = round(recall_at_k, 4)
    
    logger.info("Recall@K metrics calculated", **recall_metrics)
    return recall_metrics


def calculate_precision_at_k(df: DataFrame, k_values: List[int], logger) -> Dict[str, float]:
    """
    Calculate Precision@K metrics
    
    Args:
        df: DataFrame with anomaly_score and isFraud columns
        k_values: List of K values for Precision@K
        logger: Logger instance
        
    Returns:
        Dictionary with Precision@K metrics
    """
    logger.info(f"Calculating Precision@K for K values: {k_values}")
    
    # Sort by anomaly score (descending)
    sorted_df = df.orderBy(desc("anomaly_score"))
    
    precision_metrics = {}
    
    for k in k_values:
        if k <= 0:
            precision_metrics[f"precision_at_{k}"] = 0.0
            continue
            
        # Get top K predictions
        top_k = sorted_df.limit(k)
        
        # Count true positives in top K
        tp_at_k = top_k.filter(col("isFraud") == 1).count()
        
        # Calculate precision@K
        precision_at_k = tp_at_k / k if k > 0 else 0.0
        precision_metrics[f"precision_at_{k}"] = round(precision_at_k, 4)
    
    logger.info("Precision@K metrics calculated", **precision_metrics)
    return precision_metrics


def analyze_score_distribution(df: DataFrame, logger) -> Dict[str, Any]:
    """
    Analyze anomaly score distribution by fraud/non-fraud
    
    Args:
        df: DataFrame with anomaly_score and isFraud columns
        logger: Logger instance
        
    Returns:
        Dictionary with distribution analysis
    """
    logger.info("Analyzing score distribution")
    
    # Calculate statistics for fraud and non-fraud cases
    fraud_stats = df.filter(col("isFraud") == 1).agg(
        count("anomaly_score").alias("count"),
        avg("anomaly_score").alias("mean"),
        expr("percentile_approx(anomaly_score, 0.25)").alias("q25"),
        expr("percentile_approx(anomaly_score, 0.5)").alias("median"),
        expr("percentile_approx(anomaly_score, 0.75)").alias("q75"),
        expr("min(anomaly_score)").alias("min"),
        expr("max(anomaly_score)").alias("max")
    ).collect()[0]
    
    non_fraud_stats = df.filter(col("isFraud") == 0).agg(
        count("anomaly_score").alias("count"),
        avg("anomaly_score").alias("mean"),
        expr("percentile_approx(anomaly_score, 0.25)").alias("q25"),
        expr("percentile_approx(anomaly_score, 0.5)").alias("median"),
        expr("percentile_approx(anomaly_score, 0.75)").alias("q75"),
        expr("min(anomaly_score)").alias("min"),
        expr("max(anomaly_score)").alias("max")
    ).collect()[0]
    
    distribution_analysis = {
        "fraud_cases": {
            "count": fraud_stats["count"],
            "mean": round(fraud_stats["mean"] or 0, 4),
            "median": round(fraud_stats["median"] or 0, 4),
            "q25": round(fraud_stats["q25"] or 0, 4),
            "q75": round(fraud_stats["q75"] or 0, 4),
            "min": round(fraud_stats["min"] or 0, 4),
            "max": round(fraud_stats["max"] or 0, 4)
        },
        "non_fraud_cases": {
            "count": non_fraud_stats["count"],
            "mean": round(non_fraud_stats["mean"] or 0, 4),
            "median": round(non_fraud_stats["median"] or 0, 4),
            "q25": round(non_fraud_stats["q25"] or 0, 4),
            "q75": round(non_fraud_stats["q75"] or 0, 4),
            "min": round(non_fraud_stats["min"] or 0, 4),
            "max": round(non_fraud_stats["max"] or 0, 4)
        }
    }
    
    # Calculate separation metrics
    fraud_mean = distribution_analysis["fraud_cases"]["mean"]
    non_fraud_mean = distribution_analysis["non_fraud_cases"]["mean"]
    separation_score = fraud_mean - non_fraud_mean
    
    distribution_analysis["separation_metrics"] = {
        "mean_difference": round(separation_score, 4),
        "fraud_mean_higher": fraud_mean > non_fraud_mean
    }
    
    logger.info("Score distribution analyzed",
               fraud_mean=fraud_mean,
               non_fraud_mean=non_fraud_mean,
               separation=separation_score)
    
    return distribution_analysis


def evaluate_threshold_sensitivity(df: DataFrame, logger) -> Dict[str, Any]:
    """
    Evaluate model performance across different thresholds
    
    Args:
        df: DataFrame with anomaly_score and isFraud columns
        logger: Logger instance
        
    Returns:
        Dictionary with threshold analysis
    """
    logger.info("Evaluating threshold sensitivity")
    
    # Define threshold range
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    
    threshold_analysis = []
    
    for threshold in thresholds:
        # Create binary predictions based on threshold
        threshold_df = df.withColumn(
            "prediction",
            when(col("anomaly_score") > threshold, 1).otherwise(0)
        )
        
        # Calculate metrics for this threshold
        tp = threshold_df.filter((col("prediction") == 1) & (col("isFraud") == 1)).count()
        fp = threshold_df.filter((col("prediction") == 1) & (col("isFraud") == 0)).count()
        fn = threshold_df.filter((col("prediction") == 0) & (col("isFraud") == 1)).count()
        tn = threshold_df.filter((col("prediction") == 0) & (col("isFraud") == 0)).count()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        threshold_analysis.append({
            "threshold": threshold,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
            "false_positive_rate": round(fpr, 4),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn
        })
    
    # Find optimal thresholds
    best_f1 = max(threshold_analysis, key=lambda x: x["f1_score"])
    best_precision = max(threshold_analysis, key=lambda x: x["precision"])
    best_recall = max(threshold_analysis, key=lambda x: x["recall"])
    
    optimal_thresholds = {
        "best_f1_score": {
            "threshold": best_f1["threshold"],
            "f1_score": best_f1["f1_score"],
            "precision": best_f1["precision"],
            "recall": best_f1["recall"]
        },
        "best_precision": {
            "threshold": best_precision["threshold"],
            "precision": best_precision["precision"],
            "recall": best_precision["recall"],
            "f1_score": best_precision["f1_score"]
        },
        "best_recall": {
            "threshold": best_recall["threshold"],
            "recall": best_recall["recall"],
            "precision": best_recall["precision"],
            "f1_score": best_recall["f1_score"]
        }
    }
    
    logger.info("Threshold sensitivity evaluated",
               optimal_f1_threshold=best_f1["threshold"],
               optimal_f1_score=best_f1["f1_score"])
    
    return {
        "threshold_analysis": threshold_analysis,
        "optimal_thresholds": optimal_thresholds
    }


def evaluate_model_performance(spark: SparkSession,
                             config: Dict[str, Any],
                             logger,
                             metrics_collector: MetricsCollector,
                             execution_id: str) -> Dict[str, Any]:
    """
    Comprehensive model evaluation
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
        logger: Logger instance
        metrics_collector: Metrics collector
        execution_id: Execution ID
        
    Returns:
        Complete evaluation results
    """
    logger.set_step("model_evaluation")
    
    # Get evaluation data path
    evaluation_config = config.get('evaluation', {})
    data_source = evaluation_config.get('data_source', 'batch_scored')
    
    if data_source == 'batch_scored':
        # Use batch scoring results
        alerts_path = config.get('data', {}).get('outputs', {}).get('alerts', {}).get('batch', '/outputs/alerts/batch')
        evaluation_df = read_parquet(spark, f"{alerts_path}/parquet")
    else:
        # Use Gold data and run scoring
        gold_path = config.get('data', {}).get('lake', {}).get('gold', '/lake/gold')
        evaluation_df = read_parquet(spark, gold_path)
        
        # Need to apply model if not already scored
        if "anomaly_score" not in evaluation_df.columns:
            logger.warning("Evaluation data not pre-scored. Running batch scoring...")
            # This would require implementing scoring here or calling score_batch
            raise ValueError("Evaluation data must be pre-scored with anomaly_score column")
    
    # Validate required columns
    required_cols = ["anomaly_score", "isFraud"]
    missing_cols = [col for col in required_cols if col not in evaluation_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for evaluation: {missing_cols}")
    
    # Log evaluation dataset info
    eval_info = get_dataframe_info(evaluation_df)
    logger.info("Evaluation dataset loaded", **eval_info)
    
    # Filter out null values
    clean_eval_df = evaluation_df.filter(
        col("anomaly_score").isNotNull() & 
        col("isFraud").isNotNull()
    )
    
    clean_info = get_dataframe_info(clean_eval_df)
    logger.info("Clean evaluation dataset", **clean_info)
    
    evaluation_results = {}
    
    # 1. Confusion Matrix Metrics
    with log_execution_time(logger, "confusion_matrix"):
        if "is_anomaly" in clean_eval_df.columns:
            confusion_metrics = calculate_confusion_matrix_metrics(clean_eval_df, logger)
            evaluation_results["confusion_matrix"] = confusion_metrics
        else:
            logger.warning("No is_anomaly column found, skipping confusion matrix")
    
    # 2. AUC Metrics
    with log_execution_time(logger, "auc_metrics"):
        auc_metrics = calculate_auc_metrics(clean_eval_df, logger)
        evaluation_results["auc_metrics"] = auc_metrics
    
    # 3. Recall@K and Precision@K
    k_values = evaluation_config.get('k_values', [100, 500, 1000, 5000, 10000])
    
    with log_execution_time(logger, "recall_at_k"):
        recall_at_k_metrics = calculate_recall_at_k(clean_eval_df, k_values, logger)
        evaluation_results["recall_at_k"] = recall_at_k_metrics
    
    with log_execution_time(logger, "precision_at_k"):
        precision_at_k_metrics = calculate_precision_at_k(clean_eval_df, k_values, logger)
        evaluation_results["precision_at_k"] = precision_at_k_metrics
    
    # 4. Score Distribution Analysis
    with log_execution_time(logger, "score_distribution"):
        distribution_analysis = analyze_score_distribution(clean_eval_df, logger)
        evaluation_results["score_distribution"] = distribution_analysis
    
    # 5. Threshold Sensitivity Analysis
    with log_execution_time(logger, "threshold_sensitivity"):
        threshold_analysis = evaluate_threshold_sensitivity(clean_eval_df, logger)
        evaluation_results["threshold_sensitivity"] = threshold_analysis
    
    # 6. Dataset Statistics
    fraud_count = clean_eval_df.filter(col("isFraud") == 1).count()
    total_count = clean_eval_df.count()
    fraud_rate = fraud_count / total_count if total_count > 0 else 0
    
    evaluation_results["dataset_statistics"] = {
        "total_samples": total_count,
        "fraud_samples": fraud_count,
        "non_fraud_samples": total_count - fraud_count,
        "fraud_rate": round(fraud_rate, 4),
        "class_imbalance_ratio": round((total_count - fraud_count) / fraud_count, 2) if fraud_count > 0 else float('inf')
    }
    
    # 7. Model Performance Summary
    performance_summary = {
        "overall_auc_roc": evaluation_results.get("auc_metrics", {}).get("auc_roc", 0),
        "overall_auc_pr": evaluation_results.get("auc_metrics", {}).get("auc_pr", 0),
        "best_f1_score": evaluation_results.get("threshold_sensitivity", {}).get("optimal_thresholds", {}).get("best_f1_score", {}).get("f1_score", 0),
        "best_f1_threshold": evaluation_results.get("threshold_sensitivity", {}).get("optimal_thresholds", {}).get("best_f1_score", {}).get("threshold", 0),
        "recall_at_1000": evaluation_results.get("recall_at_k", {}).get("recall_at_1000", 0),
        "precision_at_1000": evaluation_results.get("precision_at_k", {}).get("precision_at_1000", 0)
    }
    
    evaluation_results["performance_summary"] = performance_summary
    
    # Track metrics
    metrics_collector.track_pipeline_stage(
        stage_name="model_evaluation",
        input_df=clean_eval_df,
        additional_metrics=performance_summary
    )
    
    logger.info("Model evaluation completed",
               auc_roc=performance_summary["overall_auc_roc"],
               auc_pr=performance_summary["overall_auc_pr"],
               best_f1=performance_summary["best_f1_score"],
               recall_at_1000=performance_summary["recall_at_1000"])
    
    return evaluation_results


def save_evaluation_results(evaluation_results: Dict[str, Any],
                          config: Dict[str, Any],
                          execution_id: str,
                          logger) -> str:
    """
    Save evaluation results to file
    
    Args:
        evaluation_results: Evaluation results dictionary
        config: Configuration dictionary
        execution_id: Execution ID
        logger: Logger instance
        
    Returns:
        Path where results were saved
    """
    artifacts_base = config.get('data', {}).get('artifacts', {}).get('base', '/artifacts')
    timestamp = int(time.time())
    
    # Prepare results with metadata
    results_with_metadata = {
        "evaluation_metadata": {
            "execution_id": execution_id,
            "timestamp": timestamp,
            "evaluation_time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        },
        "evaluation_results": evaluation_results
    }
    
    # Save to JSON
    results_path = f"{artifacts_base}/evaluation_results_{timestamp}.json"
    
    try:
        with open(results_path, 'w') as f:
            json.dump(results_with_metadata, f, indent=2)
        logger.info(f"Evaluation results saved to {results_path}")
    except Exception as e:
        logger.error(f"Failed to save evaluation results: {str(e)}")
        raise
    
    return results_path


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="Model Evaluation Pipeline")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--data-source", choices=['batch_scored', 'gold'], 
                       help="Data source for evaluation")
    args = parser.parse_args()
    
    # Generate execution ID
    execution_id = generate_execution_id()
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        # Override data source if provided
        if args.data_source:
            if 'evaluation' not in config:
                config['evaluation'] = {}
            config['evaluation']['data_source'] = args.data_source
        
        # Initialize logger
        logger = get_logger("evaluate", config, execution_id)
        logger.info("Starting model evaluation pipeline",
                   execution_id=execution_id,
                   config_file=args.config)
        
        # Build Spark session
        with log_execution_time(logger, "spark_session_creation"):
            spark = build_spark_session(config, app_name="FraudDetection-Evaluation")
        
        # Initialize metrics collector
        metrics_collector = MetricsCollector(config, logger, execution_id)
        
        try:
            # Run evaluation
            start_time = time.time()
            
            evaluation_results = evaluate_model_performance(
                spark, config, logger, metrics_collector, execution_id
            )
            
            # Save results
            results_path = save_evaluation_results(
                evaluation_results, config, execution_id, logger
            )
            
            processing_time = time.time() - start_time
            
            # Log summary
            perf_summary = evaluation_results.get("performance_summary", {})
            logger.info("Model evaluation completed successfully",
                       total_processing_time_seconds=round(processing_time, 2),
                       auc_roc=perf_summary.get("overall_auc_roc", 0),
                       auc_pr=perf_summary.get("overall_auc_pr", 0),
                       best_f1_score=perf_summary.get("best_f1_score", 0),
                       results_saved_to=results_path)
            
            return 0
            
        finally:
            spark.stop()
            
    except Exception as e:
        logger.error(f"Model evaluation failed: {str(e)}",
                    error_type=type(e).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())