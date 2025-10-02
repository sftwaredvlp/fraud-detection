"""
PaySim Data Contracts using Pydantic
Defines data models and validation rules for fraud detection pipeline
"""

from typing import Optional, List
from pydantic import BaseModel, Field, validator
import pandas as pd
from datetime import datetime


class RawTxn(BaseModel):
    """Raw transaction from PaySim dataset"""
    step: int = Field(..., ge=1, le=744, description="Time step (1-744 hours)")
    type: str = Field(..., description="Transaction type")
    amount: float = Field(..., ge=0.0, description="Transaction amount")
    nameOrig: str = Field(..., description="Origin customer name")
    oldbalanceOrg: float = Field(..., ge=0.0, description="Origin account balance before")
    newbalanceOrig: float = Field(..., ge=0.0, description="Origin account balance after")
    nameDest: str = Field(..., description="Destination customer name")
    oldbalanceDest: float = Field(..., ge=0.0, description="Destination account balance before")
    newbalanceDest: float = Field(..., ge=0.0, description="Destination account balance after")
    isFraud: int = Field(..., ge=0, le=1, description="Fraud flag (0/1)")
    isFlaggedFraud: int = Field(..., ge=0, le=1, description="Flagged fraud (0/1)")
    
    @validator('type')
    def validate_transaction_type(cls, v):
        valid_types = {'CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER'}
        if v not in valid_types:
            raise ValueError(f'Invalid transaction type: {v}. Must be one of {valid_types}')
        return v
    
    @validator('amount')
    def validate_amount(cls, v):
        if v < 0:
            raise ValueError('Amount cannot be negative')
        if v > 10000000.0:  # 10M max transaction
            raise ValueError('Amount exceeds maximum allowed limit')
        return v


class CleanTxn(BaseModel):
    """Cleansed transaction after Silver layer processing"""
    step: int
    type: str
    amount: float
    nameOrig: str
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str
    oldbalanceDest: float
    newbalanceDest: float
    isFraud: int
    isFlaggedFraud: int
    
    # Derived features
    balance_change_orig: float = Field(description="Change in origin balance")
    balance_change_dest: float = Field(description="Change in destination balance")
    amount_to_balance_ratio: float = Field(description="Amount to origin balance ratio")
    is_weekend: int = Field(description="Weekend flag (0/1)")
    hour_of_day: int = Field(ge=0, le=23, description="Hour of day (0-23)")
    
    @validator('balance_change_orig')
    def validate_balance_change_orig(cls, v, values):
        if 'newbalanceOrig' in values and 'oldbalanceOrg' in values:
            expected = values['newbalanceOrig'] - values['oldbalanceOrg']
            # Allow small floating point differences
            if abs(v - expected) > 0.01:
                raise ValueError(f'Balance change inconsistent: {v} != {expected}')
        return v
    
    @validator('balance_change_dest')
    def validate_balance_change_dest(cls, v, values):
        if 'newbalanceDest' in values and 'oldbalanceDest' in values:
            expected = values['newbalanceDest'] - values['oldbalanceDest']
            if abs(v - expected) > 0.01:
                raise ValueError(f'Destination balance change inconsistent: {v} != {expected}')
        return v


class FeatureRow(BaseModel):
    """Feature-engineered row ready for ML training"""
    step: int
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    balance_change_orig: float
    balance_change_dest: float
    amount_to_balance_ratio: float
    is_weekend: int
    hour_of_day: int
    type_indexed: float = Field(description="StringIndexer output for type")
    type_encoded: List[float] = Field(description="OneHot encoded type features")
    features: List[float] = Field(description="Assembled feature vector")
    scaled_features: List[float] = Field(description="Scaled feature vector")
    isFraud: int


class AnomalyScore(BaseModel):
    """Anomaly scoring results"""
    step: int
    amount: float
    type: str
    nameOrig: str
    nameDest: str
    prediction: int = Field(description="Assigned cluster")
    distance: float = Field(description="Distance to cluster center")
    anomaly_score: float = Field(ge=0.0, le=1.0, description="Normalized anomaly score")
    is_anomaly: int = Field(ge=0, le=1, description="Anomaly flag based on threshold")
    isFraud: int
    timestamp: datetime = Field(default_factory=datetime.now)
    
    @validator('anomaly_score')
    def validate_anomaly_score(cls, v):
        if not (0.0 <= v <= 1.0):
            raise ValueError('Anomaly score must be between 0 and 1')
        return v


class DataQualityReport(BaseModel):
    """Data quality validation report"""
    total_rows: int
    valid_rows: int
    invalid_rows: int
    null_percentages: dict
    domain_violations: dict
    quarantine_reasons: List[str]
    processing_timestamp: datetime = Field(default_factory=datetime.now)


class ModelMetrics(BaseModel):
    """Model training and evaluation metrics"""
    model_name: str
    training_rows: int
    num_clusters: int
    threshold_percentile: float
    anomaly_threshold: float
    cluster_statistics: dict
    training_time_seconds: float
    model_path: str
    artifacts_created: List[str]
    timestamp: datetime = Field(default_factory=datetime.now)


class PipelineMetrics(BaseModel):
    """Pipeline execution metrics"""
    pipeline_stage: str
    input_rows: int
    output_rows: int
    processing_time_seconds: float
    input_partitions: Optional[int] = None
    output_partitions: Optional[int] = None
    data_quality_passed: Optional[bool] = None
    error_count: int = 0
    warnings: List[str] = []
    timestamp: datetime = Field(default_factory=datetime.now)


def validate_dataframe_schema(df: pd.DataFrame, model_class: BaseModel) -> DataQualityReport:
    """
    Validate a pandas DataFrame against a Pydantic model
    Returns quality report with validation results
    """
    total_rows = len(df)
    valid_rows = 0
    invalid_rows = 0
    quarantine_reasons = []
    
    # Check for required columns
    model_fields = model_class.__fields__
    required_cols = [name for name, field in model_fields.items() if field.required]
    missing_cols = set(required_cols) - set(df.columns)
    
    if missing_cols:
        quarantine_reasons.extend([f"Missing required column: {col}" for col in missing_cols])
        invalid_rows = total_rows
        valid_rows = 0
    else:
        # Validate each row
        for idx, row in df.iterrows():
            try:
                model_class(**row.to_dict())
                valid_rows += 1
            except Exception as e:
                invalid_rows += 1
                quarantine_reasons.append(f"Row {idx}: {str(e)}")
    
    # Calculate null percentages
    null_percentages = (df.isnull().sum() / total_rows * 100).to_dict()
    
    return DataQualityReport(
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        null_percentages=null_percentages,
        domain_violations={},  # To be filled by specific validators
        quarantine_reasons=quarantine_reasons[:100]  # Limit to first 100 issues
    )


# Domain validation functions for Spark DataFrames
class DomainValidator:
    """Domain validation rules for PaySim data"""
    
    @staticmethod
    def get_valid_transaction_types():
        return ['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER']
    
    @staticmethod
    def get_amount_range():
        return (0.0, 10000000.0)  # 0 to 10M
    
    @staticmethod
    def get_step_range():
        return (1, 744)  # 1 to 744 hours
    
    @staticmethod
    def get_balance_range():
        return (0.0, 100000000.0)  # 0 to 100M
    
    @staticmethod
    def validate_transaction_consistency(amount, old_balance_orig, new_balance_orig, 
                                       old_balance_dest, new_balance_dest, txn_type):
        """Validate transaction logic consistency"""
        warnings = []
        
        # For most transactions, origin balance should decrease by amount
        if txn_type in ['CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER']:
            expected_new_orig = old_balance_orig - amount
            if abs(new_balance_orig - expected_new_orig) > 0.01:
                warnings.append(f"Origin balance inconsistency for {txn_type}")
        
        # For CASH_IN, origin balance should increase
        elif txn_type == 'CASH_IN':
            expected_new_orig = old_balance_orig + amount
            if abs(new_balance_orig - expected_new_orig) > 0.01:
                warnings.append(f"Origin balance inconsistency for {txn_type}")
        
        return warnings