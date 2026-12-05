from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from uuid import uuid4
import hashlib
import json
from copy import deepcopy


def fingerprint(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class AnalysisContext:
    symbols: tuple[str, ...]
    allocations: dict[str, float]
    country: str
    sectors: tuple[str, ...]
    periods: tuple[str, ...]
    horizon: int
    benchmark: str
    settings: dict
    data_timestamps: dict
    run_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    results: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("Selection must contain distinct stocks")
        if set(self.allocations) != set(self.symbols) or self.benchmark in self.symbols:
            raise ValueError("Allocation scope does not match selected stocks")
        import math
        values = list(self.allocations.values())
        if not all(math.isfinite(v) and 0 < v <= 1 for v in values) or not math.isclose(sum(values), 1, abs_tol=1e-8):
            raise ValueError("Allocations must be positive, finite and total 100%")

    def put(self, section, payload, run_id, symbols):
        if run_id != self.run_id or not set(symbols).issubset(self.symbols):
            raise ValueError("Rejected stale or out-of-scope result")
        if section in {"fundamentals", "technicals", "forecasting", "critics", "news"} and not set(payload).issubset(self.symbols):
            raise ValueError("Rejected out-of-scope payload")
        self.results[section] = {"run_id": run_id, "updated_at": datetime.now(timezone.utc).isoformat(),
                                 "symbols": list(symbols), "data": deepcopy(payload)}

    def get(self, section):
        result = self.results.get(section)
        if result and result["run_id"] != self.run_id:
            raise ValueError("Stale analysis result")
        return deepcopy(result["data"]) if result else None

    def snapshot(self):
        return asdict(self)
