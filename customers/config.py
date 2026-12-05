"""Per-customer settings, read from customers/<name>/customer.toml. Onboarding a firm needs no code change."""

from __future__ import annotations

import csv
import tomllib
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from agents.runtime import AgentRequest


class Market(BaseModel):
    country: Literal["US", "India"]
    benchmark: str
    universe: list[str] = Field(min_length=2, max_length=30)


class ReportSettings(BaseModel):
    horizon_sessions: int = Field(10, ge=1, le=63)
    history_years: int = Field(3, ge=2, le=8)
    output_dir: str
    llm_call_budget: int = Field(8, ge=0, le=50)


class RiskSettings(BaseModel):
    max_weight: float = Field(0.30, gt=0, le=1)
    risk_preference: Literal["Conservative", "Balanced", "Growth"] = "Balanced"
    flag_volatility_above: float = Field(0.40, gt=0)


class HoldingsSettings(BaseModel):
    file: str
    symbol_column: str = "symbol"
    quantity_column: str = "quantity"
    price_column: str = "price"


class CustomerConfig(BaseModel):
    name: str
    contact_role: str = "Research analyst"
    reviewer_role: str = "Investment committee"
    report: ReportSettings
    risk: RiskSettings = RiskSettings()
    holdings: HoldingsSettings | None = None
    markets: list[Market] = Field(min_length=1)
    folder: Path = Path(".")

    @model_validator(mode="after")
    def cap_is_reachable(self):
        for market in self.markets:
            if len(market.universe) * self.risk.max_weight < 1:
                raise ValueError(f"{market.country}: {len(market.universe)} stocks with a "
                                 f"{self.risk.max_weight:.0%} cap can never add up to 100%.")
        return self

    def agent_requests(self, end: date) -> dict[str, AgentRequest]:
        start = date(end.year - self.report.history_years, end.month, 1)
        return {m.country: AgentRequest(universe=m.universe, benchmark=m.benchmark, start_date=start, end_date=end,
                                        horizon=self.report.horizon_sessions, max_weight=self.risk.max_weight,
                                        risk_preference=self.risk.risk_preference,
                                        llm_call_budget=self.report.llm_call_budget)
                for m in self.markets}


def load_customer(path: str | Path) -> CustomerConfig:
    path = Path(path)
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return CustomerConfig(**data, folder=path.parent)


def load_holdings(config: CustomerConfig) -> dict[str, float]:
    """Current portfolio weights by market value, from the firm's own CSV export."""
    if config.holdings is None:
        return {}
    spec = config.holdings
    path = config.folder / spec.file
    values: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = {spec.symbol_column, spec.quantity_column, spec.price_column} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} has no column(s) {sorted(missing)}; found {reader.fieldnames}. "
                             "Fix the column names under [holdings] in customer.toml.")
        for line, row in enumerate(reader, start=2):
            try:
                value = float(row[spec.quantity_column].replace(",", "")) * float(row[spec.price_column].replace(",", ""))
            except ValueError:
                raise ValueError(f"{path.name} line {line}: quantity or price isn't a number ({row}).")
            symbol = row[spec.symbol_column].strip().upper()
            values[symbol] = values.get(symbol, 0.0) + value
    total = sum(values.values())
    return {s: v / total for s, v in values.items()} if total else {}
