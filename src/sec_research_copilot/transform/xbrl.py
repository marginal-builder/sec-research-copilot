"""Cross-GAAP (us-gaap / ifrs-full) XBRL extraction to Silver facts."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from sec_research_copilot.contracts.models import UniverseIssuer
from sec_research_copilot.ingest.fx import FxRateRow, lookup_period_end_fx


class SilverXbrlFact(BaseModel):
    """Conformed Silver XBRL fact row matching ``silver_xbrl_facts``."""

    cik: str
    accession_number: str
    form_type: str
    filed_at_utc: datetime
    canonical_kpi: str
    source_concept: str
    taxonomy: str
    period_start_date: date | None = None
    period_end_date: date
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    frame: str | None = None
    native_value: float
    native_currency: str
    fx_rate_date: date | None = None
    fx_source: str | None = None
    fx_conversion_method: str = "period_end_spot"
    usd_value: float | None = None


def load_xbrl_crosswalk(
    path: Path = Path("config/xbrl_crosswalk.yaml"),
) -> dict[str, dict[str, list[str]]]:
    """Load declarative ``us-gaap`` / ``ifrs-full`` concept mappings."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    kpis: dict[str, dict[str, list[str]]] = {}
    for kpi_name, spec in raw.get("canonical_kpis", {}).items():
        if isinstance(spec, dict) and ("us-gaap" in spec or "ifrs-full" in spec):
            kpis[kpi_name] = {
                "us-gaap": list(spec.get("us-gaap", [])),
                "ifrs-full": list(spec.get("ifrs-full", [])),
            }
    return kpis


def extract_silver_xbrl_facts(
    *,
    issuer: UniverseIssuer,
    companyfacts: dict[str, Any],
    acceptance_map: dict[str, tuple[str, datetime]],
    crosswalk: dict[str, dict[str, list[str]]],
    fx_rates: list[FxRateRow],
) -> list[SilverXbrlFact]:
    """Extract conformed ``SilverXbrlFact`` rows from EDGAR ``companyfacts.json``."""
    taxonomy = issuer.xbrl_taxonomy
    facts_by_tax = companyfacts.get("facts", {}).get(taxonomy, {})
    if not isinstance(facts_by_tax, dict):
        return []

    deduped: dict[tuple[str, str, date | None, date], SilverXbrlFact] = {}

    for canonical_kpi, tax_map in crosswalk.items():
        concepts = tax_map.get(taxonomy, [])
        for concept in concepts:
            concept_obj = facts_by_tax.get(concept)
            if not isinstance(concept_obj, dict):
                continue
            units_dict = concept_obj.get("units", {})
            if not isinstance(units_dict, dict):
                continue
            for unit_key, unit_items in units_dict.items():
                if unit_key not in (issuer.native_currency, "shares"):
                    continue
                if not isinstance(unit_items, list):
                    continue
                is_share_unit = unit_key == "shares"

                for item in unit_items:
                    accn = item.get("accn")
                    start_str = item.get("start")
                    end_str = item.get("end")
                    val = item.get("val")
                    if not accn or not end_str or val is None:
                        continue
                    if accn not in acceptance_map:
                        continue

                    form_type, filed_at_utc = acceptance_map[accn]
                    period_start = date.fromisoformat(start_str) if start_str else None
                    period_end = date.fromisoformat(end_str)
                    native_val = float(val)

                    if is_share_unit:
                        fx_date, fx_src, usd_val = None, None, None
                        fx_method = "not_applicable_shares"
                    else:
                        fx_method = "period_end_spot"
                        fx_lookup = lookup_period_end_fx(
                            fx_rates, issuer.native_currency, period_end
                        )
                        if fx_lookup is not None:
                            usd_per_native, fx_date, fx_src = fx_lookup
                            usd_val = round(native_val * usd_per_native, 4)
                        else:
                            fx_date, fx_src, usd_val = None, None, None

                    pk = (accn, canonical_kpi, period_start, period_end)
                    if pk in deduped:
                        # Keep highest-priority concept in crosswalk order.
                        continue

                    deduped[pk] = SilverXbrlFact(
                        cik=issuer.cik,
                        accession_number=accn,
                        form_type=form_type,
                        filed_at_utc=filed_at_utc,
                        canonical_kpi=canonical_kpi,
                        source_concept=concept,
                        taxonomy=taxonomy,
                        period_start_date=period_start,
                        period_end_date=period_end,
                        fiscal_year=item.get("fy"),
                        fiscal_period=item.get("fp"),
                        frame=item.get("frame"),
                        native_value=native_val,
                        native_currency="shares" if is_share_unit else issuer.native_currency,
                        fx_rate_date=fx_date,
                        fx_source=fx_src,
                        fx_conversion_method=fx_method,
                        usd_value=usd_val,
                    )

    return list(deduped.values())
