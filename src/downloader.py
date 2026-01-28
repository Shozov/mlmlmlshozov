"""
ETHUSDT Futures 1m Klines Downloader.
Downloads historical candlestick data from Binance Futures REST API.
"""

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

import requests
import pandas as pd

from src.logger import setup_logger, get_logger
from src.config import load_config, Config


# Binance Futures API endpoints
BINANCE_FUTURES_BASE_URL = "https://fapi.binance.com"
KLINES_ENDPOINT = "/fapi/v1/klines"

# API limits
MAX_KLINES_PER_REQUEST = 1500  # Binance limit
REQUEST_DELAY_SECONDS = 0.1   # Rate limiting


@dataclass
class KlinesDownloadResult:
    """Result of klines download operation."""
    symbol: str
    interval: str
    total_candles: int
    start_time: datetime
    end_time: datetime
    gaps_count: int
    duplicates_removed: int
    output_file: str


class BinanceFuturesDownloader:
    """
    Downloader for Binance Futures historical klines data.
    
    Downloads 1m candles with extended fields:
    - open_time, open, high, low, close, volume
    - close_time, quote_volume, trades_count
    - taker_buy_base_volume, taker_buy_quote_volume
    """
    
    COLUMNS = [
        "open_time",      # Kline open time (ms)
        "open",           # Open price
        "high",           # High price
        "low",            # Low price
        "close",          # Close price
        "volume",         # Base asset volume
        "close_time",     # Kline close time (ms)
        "quote_volume",   # Quote asset volume
        "trades_count",   # Number of trades
        "taker_buy_base_volume",   # Taker buy base asset volume
        "taker_buy_quote_volume",  # Taker buy quote asset volume
        "ignore"          # Unused field
    ]
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize downloader.
        
        Args:
            config: Configuration object (loads default if None)
        """
        self.config = config or load_config()
        self.logger = get_logger("crypto_ml.downloader")
        self.session = requests.Session()
        
    def _fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_time: int,
        end_time: Optional[int] = None,
        limit: int = MAX_KLINES_PER_REQUEST
    ) -> List[List]:
        """
        Fetch klines from Binance Futures API.
        
        Args:
            symbol: Trading pair (e.g., "ETHUSDT")
            interval: Kline interval (e.g., "1m")
            start_time: Start time in milliseconds
            end_time: End time in milliseconds (optional)
            limit: Number of klines to fetch (max 1500)
            
        Returns:
            List of kline data
        """
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_time,
            "limit": limit
        }
        if end_time:
            params["endTime"] = end_time
            
        url = f"{BINANCE_FUTURES_BASE_URL}{KLINES_ENDPOINT}"
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            self.logger.error(f"API request failed: {e}")
            raise
    
    def download_klines(
        self,
        symbol: str = "ETHUSDT",
        interval: str = "1m",
        months: int = 12,
        end_date: Optional[datetime] = None,
        output_dir: Optional[str] = None
    ) -> KlinesDownloadResult:
        """
        Download historical klines data.
        
        Args:
            symbol: Trading pair
            interval: Kline interval
            months: Number of months to download
            end_date: End date (defaults to now)
            output_dir: Output directory (uses config default if None)
            
        Returns:
            KlinesDownloadResult with download statistics
        """
        output_dir = output_dir or self.config.data.dataset_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Calculate time range
        if end_date is None:
            end_date = datetime.now(timezone.utc)
        
        # Round to current minute
        end_time_ms = int(end_date.timestamp() * 1000)
        
        # Calculate start time (months ago)
        # Approximate: 1 month = 30.44 days
        start_date = datetime(
            end_date.year - (months // 12),
            ((end_date.month - months - 1) % 12) + 1,
            1,
            tzinfo=timezone.utc
        )
        # Adjust year if needed
        if end_date.month <= months % 12:
            start_date = start_date.replace(year=start_date.year - 1)
            
        start_time_ms = int(start_date.timestamp() * 1000)
        
        self.logger.info(
            f"Downloading {symbol} {interval} klines",
            extra={
                "symbol": symbol,
                "interval": interval,
                "start": start_date.isoformat(),
                "end": end_date.isoformat(),
                "months": months
            }
        )
        
        # Download data in batches
        all_klines = []
        current_start = start_time_ms
        batch_count = 0
        
        while current_start < end_time_ms:
            batch = self._fetch_klines(
                symbol=symbol,
                interval=interval,
                start_time=current_start,
                end_time=end_time_ms,
                limit=MAX_KLINES_PER_REQUEST
            )
            
            if not batch:
                break
                
            all_klines.extend(batch)
            batch_count += 1
            
            # Progress logging every 10 batches
            if batch_count % 10 == 0:
                downloaded = len(all_klines)
                last_time = datetime.fromtimestamp(batch[-1][0] / 1000, tz=timezone.utc)
                self.logger.info(
                    f"Progress: {downloaded:,} candles downloaded, "
                    f"last: {last_time.strftime('%Y-%m-%d %H:%M')}"
                )
            
            # Move to next batch
            current_start = batch[-1][0] + 60000  # +1 minute in ms
            
            # Rate limiting
            time.sleep(REQUEST_DELAY_SECONDS)
        
        self.logger.info(f"Download complete: {len(all_klines):,} raw candles")
        
        # Convert to DataFrame
        df = self._to_dataframe(all_klines, symbol)
        
        # Validate and clean
        df, stats = self._validate_and_clean(df)
        
        # Save to file
        output_file = self._save_data(df, symbol, interval, output_dir)
        
        # Prepare result
        result = KlinesDownloadResult(
            symbol=symbol,
            interval=interval,
            total_candles=len(df),
            start_time=datetime.fromtimestamp(df["open_time"].min() / 1000, tz=timezone.utc),
            end_time=datetime.fromtimestamp(df["open_time"].max() / 1000, tz=timezone.utc),
            gaps_count=stats["gaps_count"],
            duplicates_removed=stats["duplicates_removed"],
            output_file=output_file
        )
        
        self.logger.info(
            f"Saved {result.total_candles:,} candles to {output_file}",
            extra={
                "gaps": result.gaps_count,
                "duplicates_removed": result.duplicates_removed,
                "date_range": f"{result.start_time.date()} to {result.end_time.date()}"
            }
        )
        
        return result
    
    def _to_dataframe(self, klines: List[List], symbol: str) -> pd.DataFrame:
        """Convert raw klines to DataFrame with proper types."""
        df = pd.DataFrame(klines, columns=self.COLUMNS)
        
        # Add symbol
        df["symbol"] = symbol
        
        # Convert types
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        df["trades_count"] = df["trades_count"].astype("int64")
        
        for col in ["open", "high", "low", "close", "volume", 
                    "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"]:
            df[col] = df[col].astype("float64")
        
        # Drop ignore column
        df = df.drop(columns=["ignore"])
        
        return df
    
    def _validate_and_clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Validate data and remove duplicates.
        
        Returns:
            Tuple of (cleaned DataFrame, statistics dict)
        """
        stats = {
            "original_count": len(df),
            "duplicates_removed": 0,
            "gaps_count": 0,
            "gaps_details": []
        }
        
        # Remove duplicates by open_time
        df_dedup = df.drop_duplicates(subset=["open_time"], keep="last")
        stats["duplicates_removed"] = len(df) - len(df_dedup)
        
        if stats["duplicates_removed"] > 0:
            self.logger.warning(f"Removed {stats['duplicates_removed']} duplicate candles")
        
        # Sort by time
        df_sorted = df_dedup.sort_values("open_time").reset_index(drop=True)
        
        # Check for gaps (expected step: 60000 ms = 1 minute)
        time_diff = df_sorted["open_time"].diff().dropna()
        expected_step = 60000
        gaps = time_diff[time_diff != expected_step]
        
        if len(gaps) > 0:
            stats["gaps_count"] = len(gaps)
            
            # Log details of first 10 gaps
            for idx in gaps.index[:10]:
                gap_start = df_sorted.loc[idx - 1, "open_time"]
                gap_end = df_sorted.loc[idx, "open_time"]
                gap_minutes = int((gap_end - gap_start) / 60000)
                
                gap_info = {
                    "start": datetime.fromtimestamp(gap_start / 1000, tz=timezone.utc).isoformat(),
                    "end": datetime.fromtimestamp(gap_end / 1000, tz=timezone.utc).isoformat(),
                    "missing_minutes": gap_minutes - 1
                }
                stats["gaps_details"].append(gap_info)
                
                self.logger.warning(
                    f"Gap detected: {gap_info['start']} to {gap_info['end']} "
                    f"({gap_minutes - 1} missing candles)"
                )
            
            if stats["gaps_count"] > 10:
                self.logger.warning(f"... and {stats['gaps_count'] - 10} more gaps")
        
        return df_sorted, stats
    
    def _save_data(
        self,
        df: pd.DataFrame,
        symbol: str,
        interval: str,
        output_dir: str
    ) -> str:
        """Save DataFrame to parquet and optionally CSV."""
        output_dir = Path(output_dir)
        
        # Generate filename with date range
        start_date = datetime.fromtimestamp(df["open_time"].min() / 1000, tz=timezone.utc)
        end_date = datetime.fromtimestamp(df["open_time"].max() / 1000, tz=timezone.utc)
        
        base_name = (
            f"{symbol}_{interval}_"
            f"{start_date.strftime('%Y%m%d')}_"
            f"{end_date.strftime('%Y%m%d')}"
        )
        
        # Save parquet (primary format)
        parquet_path = output_dir / f"{base_name}.parquet"
        df.to_parquet(parquet_path, index=False, compression="snappy")
        
        # Optionally save CSV
        if self.config.data.output_format == "csv":
            csv_path = output_dir / f"{base_name}.csv"
            df.to_csv(csv_path, index=False)
            self.logger.info(f"Also saved CSV: {csv_path}")
        
        return str(parquet_path)


def download_ethusdt_data(
    months: int = 12,
    output_dir: Optional[str] = None,
    config_path: str = "configs/config.yaml"
) -> KlinesDownloadResult:
    """
    Convenience function to download ETHUSDT futures data.
    
    Args:
        months: Number of months to download
        output_dir: Output directory (optional)
        config_path: Path to config file
        
    Returns:
        KlinesDownloadResult with statistics
    """
    config = load_config(config_path)
    
    # Setup logger
    setup_logger(
        name="crypto_ml",
        level=config.logging.level,
        log_format=config.logging.format,
        log_file=config.logging.file
    )
    setup_logger(
        name="crypto_ml.downloader",
        level=config.logging.level,
        log_format=config.logging.format
    )
    
    downloader = BinanceFuturesDownloader(config)
    
    return downloader.download_klines(
        symbol=config.data.symbol,
        interval=config.data.interval,
        months=months,
        output_dir=output_dir
    )


if __name__ == "__main__":
    # Run downloader as script
    result = download_ethusdt_data(months=12)
    
    print("\n" + "=" * 50)
    print("DOWNLOAD COMPLETE")
    print("=" * 50)
    print(f"Symbol: {result.symbol}")
    print(f"Interval: {result.interval}")
    print(f"Total candles: {result.total_candles:,}")
    print(f"Date range: {result.start_time.date()} to {result.end_time.date()}")
    print(f"Gaps found: {result.gaps_count}")
    print(f"Duplicates removed: {result.duplicates_removed}")
    print(f"Output file: {result.output_file}")
