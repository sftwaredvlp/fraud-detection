"""
Structured Logging Utilities
Provides JSON-based logging with execution tracking
"""

import logging
import json
import sys
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path
import uuid
from contextlib import contextmanager
import time


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging"""
    
    def format(self, record):
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'level': record.levelname,
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'message': record.getMessage()
        }
        
        # Add execution_id if present
        if hasattr(record, 'execution_id'):
            log_entry['execution_id'] = record.execution_id
            
        # Add step_name if present
        if hasattr(record, 'step_name'):
            log_entry['step_name'] = record.step_name
            
        # Add any extra fields
        if hasattr(record, 'extra_fields'):
            log_entry.update(record.extra_fields)
            
        return json.dumps(log_entry)


class StructuredLogger:
    """Structured logger with execution tracking"""
    
    def __init__(self, 
                 name: str,
                 log_file: Optional[str] = None,
                 level: str = "INFO",
                 execution_id: Optional[str] = None):
        """
        Initialize structured logger
        
        Args:
            name: Logger name
            log_file: Optional log file path
            level: Log level
            execution_id: Execution ID for tracking
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(JSONFormatter())
        self.logger.addHandler(console_handler)
        
        # File handler if specified
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(JSONFormatter())
            self.logger.addHandler(file_handler)
        
        self.execution_id = execution_id or str(uuid.uuid4())
        self.step_name = None
        
    def set_step(self, step_name: str) -> None:
        """Set current processing step"""
        self.step_name = step_name
        
    def _log(self, level: str, message: str, **kwargs) -> None:
        """Internal logging method with execution context"""
        extra = {
            'execution_id': self.execution_id,
            'step_name': self.step_name,
            'extra_fields': kwargs
        }
        
        getattr(self.logger, level.lower())(message, extra=extra)
        
    def info(self, message: str, **kwargs) -> None:
        """Log info message"""
        self._log('INFO', message, **kwargs)
        
    def debug(self, message: str, **kwargs) -> None:
        """Log debug message"""
        self._log('DEBUG', message, **kwargs)
        
    def warning(self, message: str, **kwargs) -> None:
        """Log warning message"""
        self._log('WARNING', message, **kwargs)
        
    def error(self, message: str, **kwargs) -> None:
        """Log error message"""
        self._log('ERROR', message, **kwargs)
        
    def critical(self, message: str, **kwargs) -> None:
        """Log critical message"""
        self._log('CRITICAL', message, **kwargs)


def get_logger(name: str, 
               config: Optional[Dict[str, Any]] = None,
               execution_id: Optional[str] = None) -> StructuredLogger:
    """
    Get configured structured logger
    
    Args:
        name: Logger name
        config: Configuration dictionary
        execution_id: Execution ID
        
    Returns:
        Configured StructuredLogger
    """
    if config is None:
        config = {}
        
    logging_config = config.get('logging', {})
    level = logging_config.get('level', 'INFO')
    
    # Create log file path based on audit outputs
    audit_dir = config.get('data', {}).get('outputs', {}).get('audit', '/outputs/audit')
    log_file = f"{audit_dir}/{name}_{datetime.now().strftime('%Y%m%d')}.jsonl"
    
    return StructuredLogger(
        name=name,
        log_file=log_file,
        level=level,
        execution_id=execution_id
    )


@contextmanager
def log_execution_time(logger: StructuredLogger, operation: str):
    """
    Context manager to log execution time
    
    Args:
        logger: StructuredLogger instance
        operation: Operation name
    """
    start_time = time.time()
    logger.info(f"Starting {operation}")
    
    try:
        yield
        execution_time = time.time() - start_time
        logger.info(f"Completed {operation}", 
                   execution_time_seconds=round(execution_time, 2),
                   status="success")
    except Exception as e:
        execution_time = time.time() - start_time
        logger.error(f"Failed {operation}: {str(e)}", 
                    execution_time_seconds=round(execution_time, 2),
                    status="failed",
                    error_type=type(e).__name__)
        raise


def generate_execution_id() -> str:
    """Generate unique execution ID"""
    return str(uuid.uuid4())


def log_dataframe_info(logger: StructuredLogger, 
                      df_name: str, 
                      df_info: Dict[str, Any]) -> None:
    """
    Log DataFrame information
    
    Args:
        logger: StructuredLogger instance
        df_name: DataFrame name
        df_info: DataFrame info dictionary
    """
    logger.info(f"DataFrame info: {df_name}", **df_info)


def log_pipeline_stage(logger: StructuredLogger,
                      stage: str,
                      input_rows: int,
                      output_rows: int,
                      processing_time: float) -> None:
    """
    Log pipeline stage completion
    
    Args:
        logger: StructuredLogger instance
        stage: Pipeline stage name
        input_rows: Number of input rows
        output_rows: Number of output rows
        processing_time: Processing time in seconds
    """
    logger.info(f"Pipeline stage completed: {stage}",
               input_rows=input_rows,
               output_rows=output_rows,
               processing_time_seconds=round(processing_time, 2),
               row_change=output_rows - input_rows,
               row_retention_rate=round(output_rows / input_rows if input_rows > 0 else 0, 4))
