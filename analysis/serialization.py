"""Standard JSON: missing/non-finite observations are null, never NaN/Infinity."""
import math
import json
from datetime import date, datetime
import numpy as np
import pandas as pd


def clean(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def dumps(value):
    return json.dumps(clean(value), allow_nan=False)
