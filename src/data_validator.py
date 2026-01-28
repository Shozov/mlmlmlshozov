"""
Data validation utilities for Crypto ML Futures Bot.
Validates downloaded klines data for quality and consistency.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import pandas as pd

from src.logger import get_logger


@dataclass
class ValidationReport:
    """Data validation report."""
    file_path: str
    is_valid: bool
    total_rows: int
    date_range: str
    unique_timestamps: int
    duplicates: int
    gaps_count: int
    gaps_total_minutes: int
    price_anomalies: int
    volume_zeros: int
    errors: List[str]
    warnings: List[str]


class DataValidator:
    """
    Validates klines data quality.
    
    Checks:
    - Uniqueness of (symbol, open_time)
    - Proper sorting by time
    - Gaps detection (missing candles)
    - Price anomalies (zero/negative prices, OHLC consistency)
    - Volume checks
    """
    
    def __init__(self):
        self.logger = get_logger("crypto_ml.validator")
    
    def validate_file(self, file_path: str) -> ValidationReport:
        """
        Validate a data file (parquet or CSV).
        
        Args:
            file_path: Path to data file
            
        Returns:
            ValidationReport with all checks
        """
        path = Path(file_path)
        errors = []
        warnings = []
        
        # Load data
        try:
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            elif path.suffix == ".csv":
                df = pd.read_csv(path)
            else:
                raise ValueError(f"Unsupported format: {path.suffix}")
        except Exception as e:
            return ValidationReport(
                file_path=str(path),
                is_valid=False,
                total_rows=0,
                date_range="N/A",
                unique_timestamps=0,
                duplicates=0,
                gaps_count=0,
                gaps_total_minutes=0,
                price_anomalies=0,
                volume_zeros=0,
                errors=[f"Failed to load file: {e}"],
                warnings=[]
            )
        
        total_rows = len(df)
        
        # Check required columns
        required_cols = ["open_time", "open", "high", "low", "close", "volume"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            errors.append(f"Missing columns: {missing_cols}")
        
        # Date range
        if "open_time" in df.columns:
            start = datetime.fromtimestamp(df["open_time"].min() / 1000, tz=timezone.utc)
            end = datetime.fromtimestamp(df["open_time"].max() / 1000, tz=timezone.utc)
            date_range = f"{start.date()} to {end.date()}"
        else:
            date_range = "N/A"
        
        # Uniqueness check
        unique_timestamps = df["open_time"].nunique() if "open_time" in df.columns else 0
        duplicates = total_rows - unique_timestamps
        
        if duplicates > 0:
            warnings.append(f"{duplicates} duplicate timestamps found")
        
        # Sorting check
        if "open_time" in df.columns:
            if not df["open_time"].is_monotonic_increasing:
                warnings.append("Data is not sorted by time")
        
        # Gaps detection
        gaps_count = 0
        gaps_total_minutes = 0
        
        if "open_time" in df.columns and len(df) > 1:
            df_sorted = df.sort_values("open_time")
            time_diff = df_sorted["open_time"].diff().dropna()
            expected_step = 60000  # 1 minute in ms
            
            gaps = time_diff[time_diff > expected_step]
            gaps_count = len(gaps)
            
            if gaps_count > 0:
                gaps_total_minutes = int((gaps.sum() - gaps_count * expected_step) / 60000)
                warnings.append(f"{gaps_count} gaps found ({gaps_total_minutes} minutes missing)")
        
        # Price anomalies
        price_anomalies = 0
        
        if all(c in df.columns for c in ["open", "high", "low", "close"]):
            # Zero or negative prices
            for col in ["open", "high", "low", "close"]:
                invalid = (df[col] <= 0).sum()
                if invalid > 0:
                    price_anomalies += invalid
                    errors.append(f"{invalid} rows with invalid {col} price (<=0)")
            
            # OHLC consistency: high should be >= all, low should be <= all
            high_invalid = (df["high"] < df[["open", "close"]].max(axis=1)).sum()
            low_invalid = (df["low"] > df[["open", "close"]].min(axis=1)).sum()
            
            if high_invalid > 0:
                warnings.append(f"{high_invalid} rows where high < max(open, close)")
                price_anomalies += high_invalid
            
            if low_invalid > 0:
                warnings.append(f"{low_invalid} rows where low > min(open, close)")
                price_anomalies += low_invalid
        
        # Volume check
        volume_zeros = 0
        if "volume" in df.columns:
            volume_zeros = (df["volume"] == 0).sum()
            if volume_zeros > 0:
                warnings.append(f"{volume_zeros} candles with zero volume")
        
        # Determine validity
        is_valid = len(errors) == 0
        
        return ValidationReport(
            file_path=str(path),
            is_valid=is_valid,
            total_rows=total_rows,
            date_range=date_range,
            unique_timestamps=unique_timestamps,
            duplicates=duplicates,
            gaps_count=gaps_count,
            gaps_total_minutes=gaps_total_minutes,
            price_anomalies=price_anomalies,
            volume_zeros=volume_zeros,
            errors=errors,
            warnings=warnings
        )
    
    def print_report(self, report: ValidationReport) -> None:
        """Print validation report to console."""
        print("\n" + "=" * 60)
        print("DATA VALIDATION REPORT")
        print("=" * 60)
        print(f"File: {report.file_path}")
        print(f"Status: {'VALID' if report.is_valid else 'INVALID'}")
        print("-" * 60)
        print(f"Total rows: {report.total_rows:,}")
        print(f"Date range: {report.date_range}")
        print(f"Unique timestamps: {report.unique_timestamps:,}")
        print(f"Duplicates: {report.duplicates}")
        print(f"Gaps: {report.gaps_count} ({report.gaps_total_minutes} minutes missing)")
        print(f"Price anomalies: {report.price_anomalies}")
        print(f"Zero volume candles: {report.volume_zeros}")
        
        if report.errors:
            print("\nERRORS:")
            for err in report.errors:
                print(f"  - {err}")
        
        if report.warnings:
            print("\nWARNINGS:")
            for warn in report.warnings:
                print(f"  - {warn}")
        
        print("=" * 60)


def validate_dataset(file_path: str) -> ValidationReport:
    """
    Convenience function to validate a dataset file.
    
    Args:
        file_path: Path to parquet or CSV file
        
    Returns:
        ValidationReport
    """
    validator = DataValidator()
    report = validator.validate_file(file_path)
    validator.print_report(report)
    return report


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m src.data_validator <path_to_file>")
        print("Example: python -m src.data_validator dataset/ETHUSDT_1m_20240101_20250101.parquet")
        sys.exit(1)
    
    file_path = sys.argv[1]
    report = validate_dataset(file_path)
    
    sys.exit(0 if report.is_valid else 1)
