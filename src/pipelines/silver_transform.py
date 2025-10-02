#!/usr/bin/env python3
"""
Silver Layer Transformation Pipeline
Cleanses and transforms Bronze data with comprehensive data quality checks
"""

import argparse
import os
import sys
import time
from typing import Dict, Any

# Add src to path for imports
sys.path.append('/app/src')

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, when, current_timestamp, lit, round as spark_round, floor

from utils.spark_session import build_spark_session, load_config
from utils.logging_utils import get_logger, log_execution_time, generate_execution_id
from utils.io_utils import read_parquet, atomic_overwrite, get_dataframe_info
from utils.metrics_utils import MetricsCollector
from utils.quality_utils import run_quality_checks


def safe_count(df: DataFrame, logger) -> int:
    """
    Safe count implementation that handles large datasets
    
    Args:
        df: DataFrame to count
        logger: Logger instance
        
    Returns:
        Row count (fallback to 1 if SAFE_COUNT env var is set)
    """
    if os.getenv('SAFE_COUNT', '0') == '1':
        logger.info("SAFE_COUNT mode enabled, using fallback count=1")
        return 1
    return dfsafe_count(df)


def create_derived_features(df: DataFrame, config: Dict[str, Any], logger) -> DataFrame:
    """
    Create derived features as specified in configuration
    """
    logger.info("Creating derived features")
    derived_features = config.get('features', {}).get('derived_features', [])
    result_df = df

    for feature in derived_features:
        if feature == "balance_change_orig":
            result_df = result_df.withColumn(
                "balance_change_orig",
                col("newbalanceOrig") - col("oldbalanceOrg")
            )
            logger.debug("Added balance_change_orig feature")

        elif feature == "balance_change_dest":
            result_df = result_df.withColumn(
                "balance_change_dest",
                col("newbalanceDest") - col("oldbalanceDest")
            )
            logger.debug("Added balance_change_dest feature")

        elif feature == "amount_to_balance_ratio":
            # division-by-zero guard
            result_df = result_df.withColumn(
                "amount_to_balance_ratio",
                when(col("oldbalanceOrg") > 0.01, col("amount") / col("oldbalanceOrg")).otherwise(999.0)
            )
            logger.debug("Added amount_to_balance_ratio feature")

        elif feature == "is_weekend":
            # step ~ hour; floor(step/24) % 7: 0..6 haftanın günü kabulü
            day_of_simulation = (floor(col("step") / 24) % 7)
            result_df = result_df.withColumn(
                "is_weekend",
                when((day_of_simulation == 5) | (day_of_simulation == 6), 1).otherwise(0)
            )
            logger.debug("Added is_weekend feature")

        elif feature == "hour_of_day":
            # step 1 => hour 0 varsayımı
            result_df = result_df.withColumn(
                "hour_of_day",
                (col("step") - 1) % 24
            )
            logger.debug("Added hour_of_day feature")

        else:
            logger.warning(f"Unknown derived feature: {feature}")

    return result_df


def apply_data_cleaning(df: DataFrame, config: Dict[str, Any], logger) -> DataFrame:
    """
    Apply data cleaning and type corrections
    """
    logger.info("Applying data cleaning transformations")

    cleaned_df = (
        df
        # type casts
        .withColumn("step", col("step").cast("integer"))
        .withColumn("amount", col("amount").cast("double"))
        .withColumn("oldbalanceOrg", col("oldbalanceOrg").cast("double"))
        .withColumn("newbalanceOrig", col("newbalanceOrig").cast("double"))
        .withColumn("oldbalanceDest", col("oldbalanceDest").cast("double"))
        .withColumn("newbalanceDest", col("newbalanceDest").cast("double"))
        .withColumn("isFraud", col("isFraud").cast("integer"))
        .withColumn("isFlaggedFraud", col("isFlaggedFraud").cast("integer"))
    )

    # negative guard
    cleaned_df = (
        cleaned_df
        .withColumn("amount", when(col("amount") < 0, 0.0).otherwise(col("amount")))
        .withColumn("oldbalanceOrg", when(col("oldbalanceOrg") < 0, 0.0).otherwise(col("oldbalanceOrg")))
        .withColumn("newbalanceOrig", when(col("newbalanceOrig") < 0, 0.0).otherwise(col("newbalanceOrig")))
        .withColumn("oldbalanceDest", when(col("oldbalanceDest") < 0, 0.0).otherwise(col("oldbalanceDest")))
        .withColumn("newbalanceDest", when(col("newbalanceDest") < 0, 0.0).otherwise(col("newbalanceDest")))
    )

    # round financials
    cleaned_df = (
        cleaned_df
        .withColumn("amount", spark_round("amount", 2))
        .withColumn("oldbalanceOrg", spark_round("oldbalanceOrg", 2))
        .withColumn("newbalanceOrig", spark_round("newbalanceOrig", 2))
        .withColumn("oldbalanceDest", spark_round("oldbalanceDest", 2))
        .withColumn("newbalanceDest", spark_round("newbalanceDest", 2))
    )

    logger.info("Data cleaning completed")
    return cleaned_df


def remove_duplicates(df: DataFrame, logger) -> DataFrame:
    """
    Remove duplicate records based on business columns
    """
    logger.info("Removing duplicate records")

    business_cols = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg",
        "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest",
        "isFraud", "isFlaggedFraud"
    ]

    initial_count = safe_count(df, logger)
    deduped_df = df.dropDuplicates(business_cols)
    final_count = safe_count(deduped_df, logger)
    duplicates_removed = initial_count - final_count

    logger.info(
        "Duplicate removal completed",
        initial_rows=initial_count,
        final_rows=final_count,
        duplicates_removed=duplicates_removed,
        duplicate_rate=round(duplicates_removed / initial_count * 100, 2) if initial_count > 0 else 0
    )
    return deduped_df


def transform_to_silver(
    spark: SparkSession,
    config: Dict[str, Any],
    logger,
    metrics_collector: MetricsCollector,
    execution_id: str
) -> DataFrame:
    """
    Transform Bronze data to Silver layer
    """
    logger.set_step("silver_transformation")

    bronze_path = config.get('data', {}).get('lake', {}).get('bronze', '/lake/bronze')
    silver_path = config.get('data', {}).get('lake', {}).get('silver', '/lake/silver')

    logger.info(f"Starting Silver transformation from {bronze_path} to {silver_path}")

    # Read Bronze data
    with log_execution_time(logger, "read_bronze_data"):
        bronze_df = read_parquet(spark, bronze_path)

    # Log input info
    input_info = get_dataframe_info(bronze_df)
    logger.info("Bronze data loaded", **input_info)

    # Apply data cleaning
    with log_execution_time(logger, "data_cleaning"):
        cleaned_df = apply_data_cleaning(bronze_df, config, logger)

    # Run comprehensive data quality checks (util fonksiyonu)
    with log_execution_time(logger, "data_quality_validation"):
        validated_df, quality_report = run_quality_checks(
            cleaned_df, config, logger, execution_id, "silver_transformation"
        )

    # Remove duplicates
    with log_execution_time(logger, "deduplication"):
        deduped_df = remove_duplicates(validated_df, logger)

    # Create derived features
    with log_execution_time(logger, "feature_engineering"):
        featured_df = create_derived_features(deduped_df, config, logger)

    # Add Silver layer metadata
    with log_execution_time(logger, "add_silver_metadata"):
        silver_df = (
            featured_df
            .withColumn("silver_processing_timestamp", current_timestamp())
            .withColumn("silver_execution_id", lit(execution_id))
            .withColumn("data_quality_passed", lit(True))
        )

    # Collect metrics
    metrics_collector.track_pipeline_stage(
        stage_name="silver_transformation",
        input_df=bronze_df,
        output_df=silver_df,
        additional_metrics={
            "data_quality_rate": (quality_report.valid_rows / quality_report.total_rows)
                                 if getattr(quality_report, "total_rows", 0) > 0 else 0,
            "features_created": len(config.get('features', {}).get('derived_features', [])),
            "duplicates_removed": input_info.get('row_count', 0) - safe_count(silver_df, logger)
        }
    )

    # Write to Silver layer
    partition_config = config.get('partitioning', {})
    partition_col = partition_config.get('primary_column', 'step')
    coalesce_partitions = partition_config.get('coalesce_partitions', 4)

    with log_execution_time(logger, "write_silver_parquet"):
        atomic_overwrite(
            silver_df,
            silver_path,
            partition_cols=[partition_col],
            coalesce_partitions=coalesce_partitions
        )

    logger.info(
        "Silver transformation completed successfully",
        output_path=silver_path,
        input_rows=input_info.get('row_count', 0),
        output_rows=safe_count(silver_df, logger),
        data_quality_passed=getattr(quality_report, "valid_rows", None),
        data_quality_rate=round(
            (quality_report.valid_rows / quality_report.total_rows) * 100, 2
        ) if getattr(quality_report, "total_rows", 0) > 0 else 0
    )

    return silver_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Silver Layer Transformation Pipeline")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--input", help="Override input Bronze path")
    parser.add_argument("--output", help="Override output Silver path")
    args = parser.parse_args()

    execution_id = generate_execution_id()

    # Load configuration
    config = load_config(args.config)

    # Override paths if provided
    if args.input:
        config['data']['lake']['bronze'] = args.input
    if args.output:
        config['data']['lake']['silver'] = args.output

    # Initialize logger
    logger = get_logger("silver_transform", config, execution_id)
    logger.info(
        "Starting Silver layer transformation pipeline",
        execution_id=execution_id,
        config_file=args.config
    )

    # Build Spark session
    with log_execution_time(logger, "spark_session_creation"):
        spark = build_spark_session(config, app_name="FraudDetection-Silver")

    try:
        # Init metrics
        metrics_collector = MetricsCollector(config, logger, execution_id)

        # Spark metrics
        spark_metrics = metrics_collector.collect_spark_metrics(spark)
        logger.info("Spark session initialized", **spark_metrics)

        # Run
        start_time = time.time()
        silver_df = transform_to_silver(spark, config, logger, metrics_collector, execution_id)
        processing_time = time.time() - start_time

        # Final metrics
        final_info = get_dataframe_info(silver_df)
        logger.info(
            "Silver transformation pipeline completed successfully",
            total_processing_time_seconds=round(processing_time, 2),
            final_row_count=final_info.get('row_count', 0),
            final_partitions=final_info.get('num_partitions', 0)
        )

        metrics_collector.track_pipeline_stage(
            stage_name="silver_complete",
            output_df=silver_df,
            processing_time=processing_time
        )
        summary_path = metrics_collector.save_stage_metrics_summary()
        logger.info("Metrics summary saved", summary_path=summary_path)
        return 0

    except Exception as e:
        logger.error(
            f"Silver transformation pipeline failed: {str(e)}",
            error_type=type(e).__name__
        )
        return 1

    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())
