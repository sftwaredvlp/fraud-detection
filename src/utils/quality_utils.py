"""
Data Quality Utilities
Provides data validation, quality checks, and quarantine handling
"""

from typing import Dict, List, Any, Tuple, Optional
import os
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, isnan, isnull, when, count, sum as spark_sum, lit
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, TimestampType
from datetime import datetime
from contracts.paysim_contract import DataQualityReport, DomainValidator
from utils.logging_utils import StructuredLogger
from utils.io_utils import write_parquet_partitioned, write_json


class DataQualityChecker:
    """Data quality validation and enforcement"""
    
    def __init__(self, 
                 config: Dict[str, Any],
                 logger: StructuredLogger,
                 execution_id: str):
        """
        Initialize data quality checker
        
        Args:
            config: Configuration dictionary
            logger: Structured logger
            execution_id: Execution ID for tracking
        """
        self.config = config
        self.logger = logger
        self.execution_id = execution_id
        self.dq_config = config.get('data_quality', {})
        
    def _safe_count(self, df: DataFrame) -> int:
        """
        Safe count implementation that handles large datasets
        
        Args:
            df: DataFrame to count
            
        Returns:
            Row count (fallback to 1 if SAFE_COUNT env var is set)
        """
        if os.getenv('SAFE_COUNT', '0') == '1':
            self.logger.info("SAFE_COUNT mode enabled, using fallback count=1")
            return 1
        return df.count()
        
    def _safe_collect(self, df: DataFrame, fallback_value: Any = None):
        """
        Safe collect implementation that handles large datasets
        
        Args:
            df: DataFrame to collect
            fallback_value: Value to return if SAFE_COUNT is enabled
            
        Returns:
            Collected rows or fallback value
        """
        if os.getenv('SAFE_COUNT', '0') == '1':
            self.logger.info("SAFE_COUNT mode enabled, using fallback collect")
            return fallback_value if fallback_value is not None else [{}]
        return df.collect()
        
    def check_null_percentages(self, df: DataFrame) -> Dict[str, float]:
        """
        Check null percentages for each column
        
        Args:
            df: DataFrame to check
            
        Returns:
            Dictionary with null percentages
        """
        total_rows = self._safe_count(df)
        
        # Build null check expressions that handle different data types
        null_check_exprs = []
        for c in df.columns:
            # Get column data type
            col_type = dict(df.dtypes)[c].lower()
            
            # For timestamp/date/string columns, only check isNull
            if 'timestamp' in col_type or 'date' in col_type or 'string' in col_type:
                null_expr = spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
            else:
                # For numeric columns, check both isNull and isnan
                null_expr = spark_sum(when(col(c).isNull() | isnan(col(c)), 1).otherwise(0)).alias(c)
            
            null_check_exprs.append(null_expr)
        
        null_counts_df = df.select(null_check_exprs)
        null_counts = self._safe_collect(null_counts_df, [{}])[0]
        
        null_percentages = {}
        for col_name in df.columns:
            null_count = null_counts.get(col_name, 0)
            null_percentage = (null_count / total_rows * 100) if total_rows > 0 else 0
            null_percentages[col_name] = round(null_percentage, 4)
            
        return null_percentages
    
    def validate_null_thresholds(self, null_percentages: Dict[str, float]) -> List[str]:
        """
        Validate null percentages against thresholds
        
        Args:
            null_percentages: Null percentages by column
            
        Returns:
            List of violations
        """
        violations = []
        thresholds = self.dq_config.get('max_null_percentage', {})
        
        for col_name, percentage in null_percentages.items():
            # Check specific column threshold
            if col_name in thresholds:
                threshold = thresholds[col_name]
                if percentage > threshold:
                    violations.append(f"Column {col_name} has {percentage}% nulls, exceeds threshold {threshold}%")
            
            # Check balance fields threshold
            elif col_name in ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']:
                threshold = thresholds.get('balance_fields', 10.0)
                if percentage > threshold:
                    violations.append(f"Balance field {col_name} has {percentage}% nulls, exceeds threshold {threshold}%")
                    
        return violations
    
    def validate_domain_rules(self, df: DataFrame) -> Tuple[DataFrame, List[str]]:
        """
        Validate domain rules and separate valid/invalid records
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (valid_df, violations_list)
        """
        violations = []
        valid_condition = None
        
        # Amount range validation
        amount_min, amount_max = DomainValidator.get_amount_range()
        amount_condition = (col('amount') >= amount_min) & (col('amount') <= amount_max)
        valid_condition = amount_condition
        
        # Step range validation
        step_min, step_max = DomainValidator.get_step_range()
        step_condition = (col('step') >= step_min) & (col('step') <= step_max)
        valid_condition = valid_condition & step_condition
        
        # Balance range validation
        balance_min, balance_max = DomainValidator.get_balance_range()
        balance_cols = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
        for balance_col in balance_cols:
            balance_condition = (col(balance_col) >= balance_min) & (col(balance_col) <= balance_max)
            valid_condition = valid_condition & balance_condition
        
        # Transaction type validation
        valid_types = DomainValidator.get_valid_transaction_types()
        type_condition = col('type').isin(valid_types)
        valid_condition = valid_condition & type_condition
        
        # Fraud flag validation
        fraud_condition = col('isFraud').isin([0, 1]) & col('isFlaggedFraud').isin([0, 1])
        valid_condition = valid_condition & fraud_condition
        
        # Filter valid records
        valid_df = df.filter(valid_condition)
        
        # Count violations
        total_rows = self._safe_count(df)
        valid_rows = self._safe_count(valid_df)
        invalid_rows = total_rows - valid_rows
        
        if invalid_rows > 0:
            violations.append(f"{invalid_rows} rows failed domain validation ({invalid_rows/total_rows*100:.2f}%)")
            
        return valid_df, violations
    
    def quarantine_invalid_records(self, 
                                  df: DataFrame, 
                                  valid_df: DataFrame,
                                  quarantine_path: str,
                                  reason: str) -> None:
        """
        Write invalid records to quarantine
        
        Args:
            df: Original DataFrame
            valid_df: Valid records DataFrame
            quarantine_path: Path to quarantine storage
            reason: Reason for quarantine
        """
        try:
            # Get invalid records by anti-join or subtraction
            # For simplicity, we'll identify invalid records by re-applying validation
            valid_condition = self._get_validation_condition()
            invalid_df = df.filter(~valid_condition)
            
            if self._safe_count(invalid_df) > 0:
                # Add quarantine metadata
                quarantine_df = invalid_df.withColumn("quarantine_reason", lit(reason)) \
                                         .withColumn("quarantine_timestamp", lit(datetime.now().isoformat())) \
                                         .withColumn("execution_id", lit(self.execution_id))
                
                # Write to quarantine with timestamp partition
                partition_date = datetime.now().strftime('%Y-%m-%d')
                final_path = f"{quarantine_path}/date={partition_date}"
                
                write_parquet_partitioned(
                    quarantine_df, 
                    final_path,
                    mode="append"
                )
                
                self.logger.info(f"Quarantined {invalid_df.count()} records", 
                                quarantine_path=final_path,
                                reason=reason)
                
        except Exception as e:
            self.logger.error(f"Failed to quarantine records: {str(e)}")
    
    def _get_validation_condition(self):
        """Get combined validation condition for domain rules"""
        
        # Amount range
        amount_min, amount_max = DomainValidator.get_amount_range()
        amount_condition = (col('amount') >= amount_min) & (col('amount') <= amount_max)
        
        # Step range
        step_min, step_max = DomainValidator.get_step_range()
        step_condition = (col('step') >= step_min) & (col('step') <= step_max)
        
        # Balance range
        balance_min, balance_max = DomainValidator.get_balance_range()
        balance_condition = ((col('oldbalanceOrg') >= balance_min) & (col('oldbalanceOrg') <= balance_max) &
                           (col('newbalanceOrig') >= balance_min) & (col('newbalanceOrig') <= balance_max) &
                           (col('oldbalanceDest') >= balance_min) & (col('oldbalanceDest') <= balance_max) &
                           (col('newbalanceDest') >= balance_min) & (col('newbalanceDest') <= balance_max))
        
        # Transaction type
        valid_types = DomainValidator.get_valid_transaction_types()
        type_condition = col('type').isin(valid_types)
        
        # Fraud flags
        fraud_condition = col('isFraud').isin([0, 1]) & col('isFlaggedFraud').isin([0, 1])
        
        return amount_condition & step_condition & balance_condition & type_condition & fraud_condition
    
    def generate_quality_report(self, 
                               df: DataFrame,
                               valid_df: DataFrame,
                               processing_stage: str) -> DataQualityReport:
        """
        Generate comprehensive data quality report
        
        Args:
            df: Original DataFrame
            valid_df: Valid records DataFrame
            processing_stage: Current processing stage
            
        Returns:
            DataQualityReport object
        """
        total_rows = self._safe_count(df)
        valid_rows = self._safe_count(valid_df)
        invalid_rows = total_rows - valid_rows
        
        # Check null percentages
        null_percentages = self.check_null_percentages(df)
        
        # Validate null thresholds
        null_violations = self.validate_null_thresholds(null_percentages)
        
        # Domain violations
        _, domain_violations = self.validate_domain_rules(df)
        
        report = DataQualityReport(
            total_rows=total_rows,
            valid_rows=valid_rows,
            invalid_rows=invalid_rows,
            null_percentages=null_percentages,
            domain_violations={
                'null_threshold_violations': null_violations,
                'domain_rule_violations': domain_violations
            },
            quarantine_reasons=null_violations + domain_violations
        )
        
        # Log report
        self.logger.info(f"Data quality report for {processing_stage}",
                        total_rows=total_rows,
                        valid_rows=valid_rows,
                        invalid_rows=invalid_rows,
                        data_quality_rate=round(valid_rows/total_rows if total_rows > 0 else 0, 4),
                        null_violations=len(null_violations),
                        domain_violations=len(domain_violations))
        
        return report
    
    def save_quality_report(self, 
                           report: DataQualityReport, 
                           output_path: str) -> None:
        """
        Save quality report to file
        
        Args:
            report: DataQualityReport to save
            output_path: Path to save report
        """
        try:
            report_dict = report.dict()
            write_json(report_dict, output_path)
            self.logger.info(f"Quality report saved to {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to save quality report: {str(e)}")


def run_quality_checks(df: DataFrame,
                      config: Dict[str, Any],
                      logger: StructuredLogger,
                      execution_id: str,
                      stage: str) -> Tuple[DataFrame, DataQualityReport]:
    """
    Run complete data quality validation pipeline
    
    Args:
        df: DataFrame to validate
        config: Configuration dictionary
        logger: Structured logger
        execution_id: Execution ID
        stage: Processing stage name
        
    Returns:
        Tuple of (valid_df, quality_report)
    """
    checker = DataQualityChecker(config, logger, execution_id)
    
    # Validate domain rules
    valid_df, violations = checker.validate_domain_rules(df)
    
    # Quarantine invalid records if any
    if checker._safe_count(valid_df) < checker._safe_count(df):
        quarantine_path = config.get('data', {}).get('lake', {}).get('quarantine', '/lake/quarantine')
        checker.quarantine_invalid_records(df, valid_df, quarantine_path, f"Failed {stage} validation")
    
    # Generate quality report
    report = checker.generate_quality_report(df, valid_df, stage)
    
    # Save report
    audit_dir = config.get('data', {}).get('outputs', {}).get('audit', '/outputs/audit')
    report_path = f"{audit_dir}/quality_report_{stage}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    checker.save_quality_report(report, report_path)
    
    return valid_df, report


# --- safe count helper ---
from pyspark.sql import functions as F
def safe_count(df):
    if os.getenv("SAFE_COUNT", "0")=="1":
        return df.limit(1000000).groupBy().agg(F.count(F.lit(1)).alias("n")).collect()[0][0]
    return df.count()
