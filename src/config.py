"""
Configuration loader for Crypto ML Futures Bot.
Supports YAML config files and .env environment variables.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field

import yaml
from dotenv import load_dotenv


@dataclass
class DataConfig:
    """Data collection configuration."""
    symbol: str = "ETHUSDT"
    interval: str = "1m"
    exchange: str = "binance_futures"
    months_to_download: int = 12
    output_format: str = "parquet"
    dataset_dir: str = "./dataset"


@dataclass
class TradingConfig:
    """Trading parameters configuration."""
    risk_reward_ratio: float = 3.0
    leverage: int = 10
    margin_mode: str = "isolated"
    max_open_positions: int = 1


@dataclass
class CostsConfig:
    """Fees and slippage configuration."""
    taker_fee_pct: float = 0.04
    maker_fee_pct: float = 0.02
    slippage_bps: int = 5
    use_taker_fee: bool = True


@dataclass
class BacktestConfig:
    """Backtest configuration."""
    intrabar_priority: str = "conservative"
    initial_capital: float = 10000.0


@dataclass
class FrequencyConfig:
    """Trade frequency limits."""
    target_trades_per_hour: int = 25
    max_trades_per_hour: int = 30
    cooldown_seconds: int = 0


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "json"
    file: Optional[str] = "./logs/bot.log"


@dataclass
class Config:
    """Main configuration container."""
    data: DataConfig = field(default_factory=DataConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    costs: CostsConfig = field(default_factory=CostsConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    frequency: FrequencyConfig = field(default_factory=FrequencyConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seed: int = 42
    
    # API keys (from environment)
    binance_api_key: Optional[str] = None
    binance_api_secret: Optional[str] = None


def load_yaml_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.exists():
        return {}
    
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(
    config_path: str = "configs/config.yaml",
    env_path: Optional[str] = ".env"
) -> Config:
    """
    Load configuration from YAML file and environment variables.
    
    Environment variables override YAML settings.
    
    Args:
        config_path: Path to YAML config file
        env_path: Path to .env file (optional)
        
    Returns:
        Config object with all settings
    """
    # Load .env file if exists
    if env_path and Path(env_path).exists():
        load_dotenv(env_path)
    
    # Load YAML config
    yaml_config = load_yaml_config(config_path)
    
    # Build config objects
    config = Config(
        data=DataConfig(**yaml_config.get("data", {})),
        trading=TradingConfig(**yaml_config.get("trading", {})),
        costs=CostsConfig(**yaml_config.get("costs", {})),
        backtest=BacktestConfig(**yaml_config.get("backtest", {})),
        frequency=FrequencyConfig(**yaml_config.get("frequency", {})),
        logging=LoggingConfig(**yaml_config.get("logging", {})),
        seed=yaml_config.get("seed", 42),
    )
    
    # Override with environment variables
    config.binance_api_key = os.getenv("BINANCE_API_KEY")
    config.binance_api_secret = os.getenv("BINANCE_API_SECRET")
    
    if os.getenv("LOG_LEVEL"):
        config.logging.level = os.getenv("LOG_LEVEL")
    if os.getenv("LOG_FORMAT"):
        config.logging.format = os.getenv("LOG_FORMAT")
    if os.getenv("DATA_DIR"):
        config.data.dataset_dir = os.getenv("DATA_DIR")
    if os.getenv("RANDOM_SEED"):
        config.seed = int(os.getenv("RANDOM_SEED"))
    
    return config


if __name__ == "__main__":
    # Test config loading
    config = load_config()
    print(f"Symbol: {config.data.symbol}")
    print(f"Interval: {config.data.interval}")
    print(f"Months: {config.data.months_to_download}")
    print(f"RR Ratio: {config.trading.risk_reward_ratio}")
    print(f"Log level: {config.logging.level}")
