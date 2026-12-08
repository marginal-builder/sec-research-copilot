"""Deterministic Python financial calculator registering outputs for grounding."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DeterministicCalculator:
    """Computes derived ratios/deltas in Python and tracks grounded outputs."""

    grounded_values: list[float] = field(default_factory=list)

    def pct_change(self, current: float, prior: float) -> float:
        """Compute percentage change ``((current - prior) / abs(prior)) * 100``."""
        if prior == 0.0:
            raise ValueError("Cannot compute percentage change with zero prior denominator.")
        val = round(((current - prior) / abs(prior)) * 100.0, 4)
        self.grounded_values.append(val)
        return val

    def margin_pct(self, numerator: float, revenue: float) -> float:
        """Compute margin percentage ``(numerator / revenue) * 100``."""
        if revenue == 0.0:
            raise ValueError("Cannot compute margin with zero revenue.")
        val = round((numerator / revenue) * 100.0, 4)
        self.grounded_values.append(val)
        return val

    def subtract(self, a: float, b: float) -> float:
        """Compute ``a - b`` (e.g. Free Cash Flow = OCF - CapEx)."""
        val = round(a - b, 4)
        self.grounded_values.append(val)
        return val
