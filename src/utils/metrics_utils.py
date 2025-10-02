"""
Metrics Collection and Monitoring Utilities
Provides performance tracking, metrics collection, and monitoring
"""

import time
from typing import Dict, Any, Optional, List
from datetime import datetime
from pyspark.sql import DataFrame, SparkSession
from utils.logging_utils import StructuredLogger
from utils.io_utils import write_json
from contracts.paysim_contract import PipelineMetrics, ModelMetrics


class MetricsCollector:
    """Collects and tracks pipeline metrics"""
    
    def __init__(self, 
                 config: Dict[str, Any],
                 logger: StructuredLogger,
                 execution_id: str):
        """
        Initialize metrics collector
        
        Args:
            config: Configuration dictionary
            logger: Structured logger
            execution_id: Execution ID for tracking
        """
        self.config = config
        self.logger = logger
        self.execution_id = execution_id
        self.metrics_dir = config.get('data', {}).get('outputs', {}).get('metrics', '/outputs/metrics')
        self.stage_metrics = []
        
    def collect_dataframe_metrics(self, df: DataFrame, stage: str) -> Dict[str, Any]:
        """
        Collect basic DataFrame metrics
        
        Args:
            df: DataFrame to analyze
            stage: Processing stage name
            
        Returns:
            Dictionary with DataFrame metrics
        """
        try:
            start_time = time.time()
            
            # Basic metrics
            row_count = df.count()
            column_count = len(df.columns)
            num_partitions = df.rdd.getNumPartitions()
            
            collection_time = time.time() - start_time
            
            metrics = {
                'stage': stage,
                'row_count': row_count,
                'column_count': column_count,
                'num_partitions': num_partitions,
                'collection_time_seconds': round(collection_time, 2),
                'timestamp': datetime.now().isoformat(),
                'execution_id': self.execution_id
            }
            
            # Try to get partition sizes (may be expensive)
            try:
                partition_sizes = df.rdd.mapPartitions(lambda it: [sum(1 for _ in it)]).collect()
                metrics['partition_sizes'] = partition_sizes
                metrics['min_partition_size'] = min(partition_sizes) if partition_sizes else 0
                metrics['max_partition_size'] = max(partition_sizes) if partition_sizes else 0
                metrics['avg_partition_size'] = sum(partition_sizes) / len(partition_sizes) if partition_sizes else 0
            except Exception as e:
                self.logger.warning(f"Could not collect partition sizes for {stage}: {str(e)}")
            
            self.logger.info(f"Collected metrics for {stage}", **metrics)
            return metrics
            
        except Exception as e:
            self.logger.error(f"Failed to collect DataFrame metrics for {stage}: {str(e)}")
            return {
                'stage': stage,
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
                'execution_id': self.execution_id
            }
    
    def track_pipeline_stage(self,
                           stage_name: str,
                           input_df: Optional[DataFrame] = None,
                           output_df: Optional[DataFrame] = None,
                           processing_time: Optional[float] = None,
                           additional_metrics: Optional[Dict[str, Any]] = None) -> PipelineMetrics:
        """
        Track metrics for a pipeline stage
        
        Args:
            stage_name: Name of the pipeline stage
            input_df: Input DataFrame (optional)
            output_df: Output DataFrame (optional)  
            processing_time: Processing time in seconds
            additional_metrics: Additional metrics to include
            
        Returns:
            PipelineMetrics object
        """
        try:
            # Collect input metrics
            input_rows = input_df.count() if input_df else 0
            input_partitions = input_df.rdd.getNumPartitions() if input_df else 0
            
            # Collect output metrics
            output_rows = output_df.count() if output_df else 0
            output_partitions = output_df.rdd.getNumPartitions() if output_df else 0
            
            # Create metrics object
            metrics = PipelineMetrics(
                pipeline_stage=stage_name,
                input_rows=input_rows,
                output_rows=output_rows,
                processing_time_seconds=processing_time or 0.0,
                input_partitions=input_partitions,
                output_partitions=output_partitions,
                data_quality_passed=True,  # Will be updated by quality checks
                error_count=0,
                warnings=[]
            )
            
            # Add additional metrics if provided
            if additional_metrics:
                # Store as warnings for now (could extend model)
                for key, value in additional_metrics.items():
                    metrics.warnings.append(f"{key}: {value}")
            
            # Store metrics
            self.stage_metrics.append(metrics)
            
            # Log metrics
            self.logger.info(f"Pipeline stage metrics: {stage_name}",
                           input_rows=input_rows,
                           output_rows=output_rows,
                           processing_time_seconds=processing_time,
                           row_change=output_rows - input_rows,
                           retention_rate=round(output_rows / input_rows if input_rows > 0 else 0, 4))
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Failed to track pipeline stage {stage_name}: {str(e)}")
            # Return empty metrics
            return PipelineMetrics(
                pipeline_stage=stage_name,
                input_rows=0,
                output_rows=0,
                processing_time_seconds=0.0,
                error_count=1,
                warnings=[f"Metrics collection failed: {str(e)}"]
            )
    
    def track_model_training(self,
                           model_name: str,
                           training_rows: int,
                           num_clusters: int,
                           threshold_percentile: float,
                           anomaly_threshold: float,
                           cluster_stats: Dict[str, Any],
                           training_time: float,
                           model_path: str,
                           artifacts: List[str]) -> ModelMetrics:
        """
        Track model training metrics
        
        Args:
            model_name: Name of the model
            training_rows: Number of training rows
            num_clusters: Number of clusters
            threshold_percentile: Threshold percentile used
            anomaly_threshold: Calculated anomaly threshold
            cluster_stats: Cluster statistics
            training_time: Training time in seconds
            model_path: Path where model is saved
            artifacts: List of created artifacts
            
        Returns:
            ModelMetrics object
        """
        metrics = ModelMetrics(
            model_name=model_name,
            training_rows=training_rows,
            num_clusters=num_clusters,
            threshold_percentile=threshold_percentile,
            anomaly_threshold=anomaly_threshold,
            cluster_statistics=cluster_stats,
            training_time_seconds=training_time,
            model_path=model_path,
            artifacts_created=artifacts
        )
        
        # Save model metrics
        metrics_path = f"{self.metrics_dir}/model_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.save_metrics(metrics.dict(), metrics_path)
        
        self.logger.info(f"Model training metrics: {model_name}",
                        training_rows=training_rows,
                        num_clusters=num_clusters,
                        training_time_seconds=training_time,
                        anomaly_threshold=anomaly_threshold)
        
        return metrics
    
    def collect_spark_metrics(self, spark: SparkSession) -> Dict[str, Any]:
        """
        Collect Spark session metrics
        
        Args:
            spark: SparkSession
            
        Returns:
            Dictionary with Spark metrics
        """
        try:
            sc = spark.sparkContext
            
            metrics = {
                'application_id': sc.applicationId,
                'application_name': sc.appName,
                'master': sc.master,
                'spark_version': sc.version,
                'default_parallelism': sc.defaultParallelism,
                'start_time': sc.startTime,
                'timestamp': datetime.now().isoformat(),
                'execution_id': self.execution_id
            }
            
            # Try to get additional metrics from status tracker
            try:
                status = sc.statusTracker()
                metrics['executor_infos'] = len(status.getExecutorInfos())
            except Exception:
                pass
                
            return metrics
            
        except Exception as e:
            self.logger.warning(f"Could not collect Spark metrics: {str(e)}")
            return {
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
                'execution_id': self.execution_id
            }
    
    def save_metrics(self, metrics: Dict[str, Any], file_path: str) -> None:
        """
        Save metrics to file
        
        Args:
            metrics: Metrics dictionary
            file_path: Path to save metrics
        """
        try:
            write_json(metrics, file_path)
            self.logger.debug(f"Metrics saved to {file_path}")
        except Exception as e:
            self.logger.error(f"Failed to save metrics to {file_path}: {str(e)}")
    
    def save_stage_metrics_summary(self) -> str:
        """
        Save summary of all stage metrics
        
        Returns:
            Path to saved summary file
        """
        try:
            summary_path = f"{self.metrics_dir}/pipeline_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            summary = {
                'execution_id': self.execution_id,
                'total_stages': len(self.stage_metrics),
                'stage_metrics': [m.dict() for m in self.stage_metrics],
                'total_processing_time': sum(m.processing_time_seconds for m in self.stage_metrics),
                'summary_timestamp': datetime.now().isoformat()
            }
            
            # Calculate overall statistics
            if self.stage_metrics:
                total_input = self.stage_metrics[0].input_rows if self.stage_metrics else 0
                total_output = self.stage_metrics[-1].output_rows if self.stage_metrics else 0
                summary['overall_retention_rate'] = total_output / total_input if total_input > 0 else 0
                summary['total_rows_processed'] = total_input
                summary['final_output_rows'] = total_output
            
            self.save_metrics(summary, summary_path)
            
            self.logger.info(f"Pipeline metrics summary saved to {summary_path}",
                           total_stages=len(self.stage_metrics),
                           total_processing_time=summary.get('total_processing_time', 0))
            
            return summary_path
            
        except Exception as e:
            self.logger.error(f"Failed to save metrics summary: {str(e)}")
            return ""


def time_operation(operation_name: str, logger: StructuredLogger):
    """
    Decorator to time operations and log metrics
    
    Args:
        operation_name: Name of the operation
        logger: Structured logger
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            logger.info(f"Starting {operation_name}")
            
            try:
                result = func(*args, **kwargs)
                execution_time = time.time() - start_time
                logger.info(f"Completed {operation_name}",
                           execution_time_seconds=round(execution_time, 2),
                           status="success")
                return result
            except Exception as e:
                execution_time = time.time() - start_time
                logger.error(f"Failed {operation_name}: {str(e)}",
                           execution_time_seconds=round(execution_time, 2),
                           status="failed")
                raise
                
        return wrapper
    return decorator
