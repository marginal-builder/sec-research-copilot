# SEC & Earnings Research Copilot

Point-in-time financial intelligence platform for semiconductor and hyperscaler supply-chain equities, grounded in SEC EDGAR filings, XBRL fundamentals, and supply-chain disclosures.

## Language

**Issuer**:
A legal registrant identified permanently by its 10-digit zero-padded SEC Central Index Key (CIK).
_Avoid_: Company, entity, ticker

**Security**:
A tradable equity or American Depositary Receipt (ADR) issued by an **Issuer** and mapped to it over time, including dual-class shares.
_Avoid_: Stock, share

**Ticker**:
A time-bounded exchange symbol assigned to a **Security** over a half-open validity interval, used as an alias that resolves to an **Issuer** at a given **As-Of Cutoff**.
_Avoid_: Symbol, stock code

**Filing**:
An official SEC disclosure (such as Form 10-K, 10-Q, 8-K, 20-F, or 6-K) uniquely identified by its accession number and published at an **Acceptance Timestamp**.
_Avoid_: Document, report, submission

**Acceptance Timestamp**:
The exact UTC date and time when the SEC EDGAR system accepted and published a **Filing**, governing point-in-time visibility.
_Avoid_: Filing date, publish date

**Period End Date**:
The final calendar date of the economic reporting interval covered by a financial fact, distinct from when the **Filing** was accepted.
_Avoid_: Report date, fiscal date

**As-Of Cutoff**:
The upper-bound UTC timestamp for a point-in-time query; date-only inputs normalize to the end of that UTC day (`23:59:59Z`).
_Avoid_: Query date, snapshot date

**Fundamental Fact**:
A canonical financial metric reported for an **Issuer** over a specific reporting interval and **Filing** vintage, preserving both native currency and USD-converted amounts.
_Avoid_: KPI, number, metric

**Risk Diff**:
A structured comparison of risk-factor disclosures between consecutive **Filings** for an **Issuer**, distinguishing full annual comparisons from incremental quarterly updates and boilerplate no-change stubs.
_Avoid_: Text diff, redline

**Shock Event**:
A material corporate disclosure or an abnormal single-day adjusted close return (`|r_t| >= 3.0%`) on a **Security** that triggers supply-chain propagation analysis.
_Avoid_: Price move, alert, spike
