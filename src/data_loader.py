import logging
from pathlib import Path

import pandas as pd

from src.config import MRV_HEADER_ROW, MRV_SHEET_NAME, RAW_MRV_FILE

logger = logging.getLogger(__name__)


def load_raw_mrv_data(filepath: Path = RAW_MRV_FILE) -> pd.DataFrame:
    if not filepath.exists():
        raise FileNotFoundError(f"Raw MRV data file not found at: {filepath}")
    df = pd.read_excel(filepath, sheet_name=MRV_SHEET_NAME, header=MRV_HEADER_ROW)
    logger.info("Loaded raw MRV data: %d rows, %d columns", df.shape[0], df.shape[1])
    return df
