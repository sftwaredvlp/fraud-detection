#!/usr/bin/env python3
"""
Gold Layer Feature Engineering Pipeline
Creates ML-ready feature tables with encoding and vectorization
"""

import argparse
import sys
import time
from typing import Dict, Any, List

# Add src to path for imports
sys.path.append('/app/src')

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, current_timestamp, lit
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml import Pipeline

from utils.spark_session import build_spark_session, load_config
from utils.logging_utils import get_logger, log_execution_time, generate_execution_id
from utils.io_utils import read_parquet, atomic_overwrite, get_dataframe_info
from utils.metrics_utils import MetricsCollector


def build_feature_pipeline(config: Dict[str, Any], logger) -> Pipeline:
    """
    Build ML feature engineering pipeline
    
    Args:
        config: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Configured ML Pipeline
    """
    logger.info("Building feature engineering pipeline")
    
    # Get feature configuration
    features_config = config.get('features', {})
    numeric_features = features_config.get('numeric_features', [])
    categorical_features = features_config.get('categorical_features', [])
    derived_features = features_config.get('derived_features', [])
    
    # Model configuration
    model_config = config.get('model', {})
    scaling_config = model_config.get('feature_scaling', {})
    
    stages = []
    
    # Stage 1: String Indexing for categorical features
    indexed_categorical = []
    for cat_feature in categorical_features:
        indexer = StringIndexer(
            inputCol=cat_feature,
            outputCol=f"{cat_feature}_indexed",
            handleInvalid="keep"  # Keep unknown categories
        )
        stages.append(indexer)
        indexed_categorical.append(f"{cat_feature}_indexed")
        
    logger.info(f"Added StringIndexers for {len(categorical_features)} categorical features")
    
    # Stage 2: One-Hot Encoding for indexed categorical features
    encoded_categorical = []
    for indexed_col in indexed_categorical:
        encoder = OneHotEncoder(
            inputCol=indexed_col,
            outputCol=f"{indexed_col.replace('_indexed', '_encoded')}",
            handleInvalid="keep"
        )
        stages.append(encoder)
        encoded_categorical.append(f"{indexed_col.replace('_indexed', '_encoded')}")
        
    logger.info(f"Added OneHotEncoders for {len(indexed_categorical)} indexed features")
    
    # Stage 3: Vector Assembly for all features
    # Combine numeric, derived, and encoded categorical features
    feature_cols = []
    feature_cols.extend(numeric_features)
    
    # Add derived features that were created in Silver layer
    for derived in derived_features:
        if derived in ["balance_change_orig", "balance_change_dest", "amount_to_balance_ratio", 
                       "is_weekend", "hour_of_day"]:
            feature_cols.append(derived)
    
    feature_cols.extend(encoded_categorical)
    
    logger.info(f"Assembling {len(feature_cols)} features: {feature_cols}")
    
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features",
        handleInvalid="keep"
    )
    stages.append(assembler)
    
    # Stage 4: Feature Scaling (if enabled)
    if scaling_config.get('enabled', True):
        scaler = StandardScaler(
            inputCol="features",
            outputCol="scaled_features",
            withMean=scaling_config.get('with_mean', True),
            withStd=scaling_config.get('with_std', True)
        )
        stages.append(scaler)
        logger.info("Added StandardScaler for feature scaling")
    
    # Create pipeline
    pipeline = Pipeline(stages=stages)
    logger.info(f"Feature pipeline created with {len(stages)} stages")
    
    return pipeline


def validate_required_columns(df: DataFrame, config: Dict[str, Any], logger) -> None:
    """
    Validate that all required columns are present
    
    Args:
        df: Input DataFrame
        config: Configuration dictionary
        logger: Logger instance
    """
    features_config = config.get('features', {})
    required_cols = []
    required_cols.extend(features_config.get('numeric_features', []))
    required_cols.extend(features_config.get('categorical_features', []))
    required_cols.extend(features_config.get('derived_features', []))
    
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        error_msg = f"Missing required columns for feature engineering: {missing_cols}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    logger.info(f"All required columns present: {len(required_cols)} features")


def create_gold_features(spark: SparkSession,
                        config: Dict[str, Any],
                        logger,
                        metrics_collector: MetricsCollector,
                        execution_id: str) -> DataFrame:
    """
    Create Gold layer feature tables
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
        logger: Logger instance
        metrics_collector: Metrics collector
        execution_id: Execution ID
        
    Returns:
        Feature-engineered DataFrame
    """
    logger.set_step("gold_feature_engineering")
    
    # Get paths from config
    silver_path = config.get('data', {}).get('lake', {}).get('silver', '/lake/silver')
    gold_path = config.get('data', {}).get('lake', {}).get('gold', '/lake/gold')
    
    logger.info(f"Starting Gold feature engineering from {silver_path} to {gold_path}")
    
    # Read Silver data
    with log_execution_time(logger, "read_silver_data"):
        silver_df = read_parquet(spark, silver_path)
    
    # Log input info
    input_info = get_dataframe_info(silver_df)
    logger.info("Silver data loaded", **input_info)
    
    # Validate required columns
    validate_required_columns(silver_df, config, logger)
    
    # Sample data if configured for development
    sample_size = config.get('development', {}).get('sample_size')
    if sample_size and sample_size < input_info.get('row_count', 0):
        logger.info(f"Sampling {sample_size} rows for development")
        silver_df = silver_df.sample(fraction=sample_size / input_info.get('row_count', 1), seed=42)
        sampled_info = get_dataframe_info(silver_df)
        logger.info("Data sampled", **sampled_info)
    
    # Build and fit feature pipeline
    with log_execution_time(logger, "build_feature_pipeline"):
        feature_pipeline = build_feature_pipeline(config, logger)
    
    with log_execution_time(logger, "fit_feature_pipeline"):
        fitted_pipeline = feature_pipeline.fit(silver_df)
    
    # Transform data through pipeline
    with log_execution_time(logger, "transform_features"):
        features_df = fitted_pipeline.transform(silver_df)
    
    # Add Gold layer metadata
    with log_execution_time(logger, "add_gold_metadata"):
        gold_df = features_df.withColumn("gold_processing_timestamp", current_timestamp()) \
                            .withColumn("gold_execution_id", lit(execution_id)) \
                            .withColumn("feature_pipeline_version", lit("v1.0"))
    
    # Select final columns for Gold layer
    # Keep original columns, derived features, encoded features, and final vector
    final_columns = [
        # Business columns
        "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
        # Derived features
        "balance_change_orig", "balance_change_dest", "amount_to_balance_ratio",
        "is_weekend", "hour_of_day",
        # Encoded categorical features
        "type_indexed",
        # Feature vectors
        "features"
    ]
    
    # Add scaled features if scaling was enabled
    scaling_enabled = config.get('model', {}).get('feature_scaling', {}).get('enabled', True)
    if scaling_enabled:
        final_columns.append("scaled_features")
    
    # Add encoded categorical columns that exist
    for col_name in gold_df.columns:
        if col_name.endswith("_encoded") and col_name not in final_columns:
            final_columns.append(col_name)
    
    # Add metadata columns
    final_columns.extend(["gold_processing_timestamp", "gold_execution_id", "feature_pipeline_version"])
    
    # Select only existing columns
    existing_columns = [col_name for col_name in final_columns if col_name in gold_df.columns]
    gold_final_df = gold_df.select(*existing_columns)
    
    logger.info(f"Selected {len(existing_columns)} columns for Gold layer")
    
    # Collect metrics
    metrics_collector.track_pipeline_stage(
        stage_name="gold_feature_engineering",
        input_df=silver_df,
        output_df=gold_final_df,
        additional_metrics={
            "features_engineered": len(config.get('features', {}).get('derived_features', [])),
            "categorical_encoded": len(config.get('features', {}).get('categorical_features', [])),
            "numeric_features": len(config.get('features', {}).get('numeric_features', [])),
            "scaling_enabled": scaling_enabled,
            "sample_size": sample_size
        }
    )
    
    # Write to Gold layer
    partition_config = config.get('partitioning', {})
    partition_col = partition_config.get('primary_column', 'step')
    coalesce_partitions = partition_config.get('coalesce_partitions', 4)
    
    with log_execution_time(logger, "write_gold_parquet"):
        atomic_overwrite(
            gold_final_df,
            gold_path,
            partition_cols=[partition_col],
            coalesce_partitions=coalesce_partitions
        )
    
    # Save feature pipeline for inference
    artifacts_path = config.get('data', {}).get('artifacts', {}).get('base', '/artifacts')
    pipeline_path = f"{artifacts_path}/feature_pipeline"
    
    with log_execution_time(logger, "save_feature_pipeline"):
        fitted_pipeline.write().overwrite().save(pipeline_path)
        logger.info(f"Feature pipeline saved to {pipeline_path}")
    
    logger.info("Gold feature engineering completed successfully",
               output_path=gold_path,
               pipeline_path=pipeline_path,
               input_rows=input_info.get('row_count', 0),
               output_rows=gold_final_df.count(),
               final_columns=len(existing_columns))
    
    return gold_final_df


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="Gold Layer Feature Engineering Pipeline")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--input", help="Override input Silver path")
    parser.add_argument("--output", help="Override output Gold path")
    args = parser.parse_args()
    
    # Generate execution ID
    execution_id = generate_execution_id()
    
    try:
        # Load configuration
        config = load_config(args.config)
        
        # Override paths if provided
        if args.input:
            config['data']['lake']['silver'] = args.input
        if args.output:
            config['data']['lake']['gold'] = args.output
        
        # Initialize logger
        logger = get_logger("gold_features", config, execution_id)
        logger.info("Starting Gold layer feature engineering pipeline",
                   execution_id=execution_id,
                   config_file=args.config)
        
        # Build Spark session
        with log_execution_time(logger, "spark_session_creation"):
            spark = build_spark_session(config, app_name="FraudDetection-Gold")
        
        # Initialize metrics collector
        metrics_collector = MetricsCollector(config, logger, execution_id)
        
        # Collect Spark metrics
        spark_metrics = metrics_collector.collect_spark_metrics(spark)
        logger.info("Spark session initialized", **spark_metrics)
        
        try:
            # Run Gold feature engineering
            start_time = time.time()
            
            gold_df = create_gold_features(spark, config, logger, metrics_collector, execution_id)
            
            processing_time = time.time() - start_time
            
            # Final metrics
            final_info = get_dataframe_info(gold_df)
            logger.info("Gold feature engineering pipeline completed successfully",
                       total_processing_time_seconds=round(processing_time, 2),
                       final_row_count=final_info.get('row_count', 0),
                       final_partitions=final_info.get('num_partitions', 0))
            
            # Save metrics summary
            metrics_collector.track_pipeline_stage(
                stage_name="gold_complete",
                output_df=gold_df,
                processing_time=processing_time
            )
            
            summary_path = metrics_collector.save_stage_metrics_summary()
            logger.info(f"Metrics summary saved", summary_path=summary_path)
            
            return 0
            
        finally:
            spark.stop()
            
    except Exception as e:
        logger.error(f"Gold feature engineering pipeline failed: {str(e)}",
                    error_type=type(e).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())