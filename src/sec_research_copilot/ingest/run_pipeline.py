"""Idempotent CLI entrypoint for Milestone 1 Bronze -> Silver -> Gold ingestion."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import date, timedelta
from pathlib import Path

import httpx
import psycopg

from sec_research_copilot.contracts.config import Settings
from sec_research_copilot.contracts.models import load_universe
from sec_research_copilot.ingest.bronze import (
    BronzeStore,
    companyfacts_key,
    create_s3_client,
    filing_key,
    fx_key,
    sha256_bytes,
    submissions_key,
    tiingo_key,
)
from sec_research_copilot.ingest.edgar import (
    EdgarTokenBucketThrottler,
    build_edgar_headers,
    fetch_companyfacts,
    fetch_submissions_with_overflow,
    merge_submissions_filings,
    parse_acceptance_datetime_utc,
)
from sec_research_copilot.ingest.fx import fred_csv_url, parse_fred_h10_csv
from sec_research_copilot.ingest.tiingo import fetch_tiingo_eod, parse_tiingo_eod_payload
from sec_research_copilot.rag.embedder import (
    EMBEDDING_DIMS,
    EMBEDDING_MODEL_ID,
    EmbeddingQuotaExhaustedError,
    GeminiEmbedder,
)
from sec_research_copilot.transform.chunker import (
    CHUNKING_VERSION,
    FilingChunk,
    chunk_section_markdown,
)
from sec_research_copilot.transform.migrations import apply_migrations
from sec_research_copilot.transform.pit import compute_adjusted_shocks, resolve_pit_fundamentals
from sec_research_copilot.transform.risk_diffs import compute_risk_diff
from sec_research_copilot.transform.sections import (
    ExtractedSection,
    parse_filing_sections,
)
from sec_research_copilot.transform.xbrl import extract_silver_xbrl_facts, load_xbrl_crosswalk


def check_section_completeness(
    sections: list[ExtractedSection],
    form_type: str,
    *,
    min_chars: int = 3000,
) -> list[str]:
    """Flag missing or suspiciously short ``RISK_FACTORS``/``MDA`` on ``10-K``/``20-F``."""
    base_form = form_type.replace("/A", "").strip().upper()
    if base_form not in ("10-K", "20-F"):
        return []
    by_code = {sec.section_code: sec for sec in sections}
    issues: list[str] = []
    for code in ("RISK_FACTORS", "MDA"):
        sec = by_code.get(code)
        length = len(sec.content_md) if sec is not None else 0
        if length < min_chars:
            issues.append(f"{code}:{length}")
    return issues


async def run_unstructured_backfill(
    *,
    conn: psycopg.Connection[tuple[str, ...]],
    cik: str,
    ticker: str,
    form_type: str,
    accession_number: str,
    filed_at_utc: date | object,
    filing_html: bytes,
    primary_doc: str,
    bronze: BronzeStore,
    embedder: GeminiEmbedder | None,
    is_fpi: bool = False,
    embedding_paused: bool = False,
) -> dict[str, int]:
    """Store sanitized Bronze HTML, extract sections/chunks/diffs, and resume embeddings."""
    from datetime import datetime as _dt

    filed_dt = filed_at_utc if isinstance(filed_at_utc, _dt) else _dt.now()
    b_key = filing_key(cik, form_type, filed_dt.year, accession_number, primary_doc)
    bronze.put_if_changed(
        feed_type="edgar_filing_html",
        cik=cik,
        object_key=b_key,
        raw_bytes=filing_html,
    )
    sections = parse_filing_sections(
        filing_html.decode("utf-8", errors="replace"),
        form_type,
    )
    incomplete = check_section_completeness(sections, form_type)
    if incomplete:
        import logging

        logging.getLogger(__name__).warning(
            "Incomplete annual sections for %s (%s %s): %s",
            ticker,
            form_type,
            accession_number,
            ", ".join(incomplete),
        )

    chunks = []
    risk_md = ""
    for sec in sections:
        if sec.section_code == "RISK_FACTORS":
            risk_md = sec.content_md
        chunks.extend(
            chunk_section_markdown(
                cik=cik,
                accession_number=accession_number,
                form_type=form_type,
                filed_at_utc=filed_dt,
                filing_date=filed_dt.date(),
                section_code=sec.section_code,
                section_heading=sec.heading,
                content_md=sec.content_md,
                ticker=ticker,
                parser_version=sec.parser_version,
            )
        )

    embedded_count = 0
    quota_paused = embedding_paused
    remaining_sections = 0
    if chunks and embedder is not None:
        chunks_by_sec: dict[str, list[FilingChunk]] = {}
        for ch in chunks:
            chunks_by_sec.setdefault(ch.section_code, []).append(ch)

        with conn.cursor() as cur:
            for sec_code, sec_chunks in chunks_by_sec.items():
                cur.execute(
                    """
                    SELECT chunk_id, chunking_version, parser_version
                    FROM gold_filing_chunks
                    WHERE accession_number = %s AND section_code = %s
                    """,
                    (accession_number, sec_code),
                )
                existing_rows = cur.fetchall()
                existing_ids = {str(r[0]) for r in existing_rows}
                target_ids = {c.chunk_id for c in sec_chunks}
                target_parser = sec_chunks[0].parser_version
                needs_replace = bool(existing_rows) and (
                    any(
                        str(r[1]) != CHUNKING_VERSION or str(r[2]) != target_parser
                        for r in existing_rows
                    )
                    or bool(existing_ids - target_ids)
                )

                to_embed = sec_chunks if needs_replace else [
                    c for c in sec_chunks if c.chunk_id not in existing_ids
                ]
                if not to_embed:
                    continue
                if quota_paused:
                    remaining_sections += 1
                    continue

                try:
                    vectors = await embedder.embed_documents([c.content_md for c in to_embed])
                except EmbeddingQuotaExhaustedError:
                    import logging

                    logging.getLogger(__name__).warning(
                        "Embedding quota exhausted at %s (%s %s); checkpointing.",
                        ticker,
                        accession_number,
                        sec_code,
                    )
                    quota_paused = True
                    remaining_sections += 1
                    continue

                embedded_pairs = list(zip(to_embed, vectors, strict=True))

                if needs_replace:
                    cur.execute(
                        "DELETE FROM gold_filing_chunks "
                        "WHERE accession_number = %s AND section_code = %s",
                        (accession_number, sec_code),
                    )

                cur.executemany(
                    """
                    INSERT INTO gold_filing_chunks (
                        chunk_id, cik, accession_number, form_type, filed_at_utc,
                        filing_date, section_code, chunk_index, content_md, token_count,
                        embedding, embedding_model_id, embedding_dims, chunking_version,
                        parser_version
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::halfvec, %s, %s, %s, %s
                    )
                    ON CONFLICT (chunk_id) DO NOTHING
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.cik,
                            chunk.accession_number,
                            chunk.form_type,
                            chunk.filed_at_utc,
                            chunk.filing_date,
                            chunk.section_code,
                            chunk.chunk_index,
                            chunk.content_md,
                            chunk.token_count,
                            "[" + ",".join(f"{x:.8f}" for x in vec) + "]",
                            EMBEDDING_MODEL_ID,
                            EMBEDDING_DIMS,
                            CHUNKING_VERSION,
                            chunk.parser_version,
                        )
                        for chunk, vec in embedded_pairs
                    ],
                )
                embedded_count += len(embedded_pairs)

    if risk_md:
        diff = compute_risk_diff(
            cik=cik,
            ticker=ticker,
            form_type=form_type,
            current_accession=accession_number,
            current_markdown=risk_md,
            is_fpi=is_fpi,
        )
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO gold_risk_diffs (
                    diff_id, cik, ticker, current_accession, prior_accession,
                    form_type, filed_at_utc, diff_mode, items_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (cik, current_accession) DO UPDATE SET
                    diff_mode = EXCLUDED.diff_mode,
                    items_json = EXCLUDED.items_json
                """,
                (
                    f"{cik}:{accession_number}",
                    cik.zfill(10),
                    ticker,
                    accession_number,
                    diff.prior_accession,
                    form_type,
                    filed_dt,
                    diff.diff_mode.value,
                    json.dumps([i.model_dump(mode="json") for i in diff.items]),
                ),
            )

    return {
        "chunks": len(chunks),
        "embedded": embedded_count,
        "incomplete_sections": len(incomplete),
        "quota_paused": int(quota_paused),
        "remaining_sections": remaining_sections,
    }


async def run_milestone1_pipeline(
    *,
    tickers: list[str],
    user_agent: str,
    settings: Settings,
    bronze_dir: Path = Path(".scratch/bronze"),
    include_tiingo: bool = False,
    include_unstructured: bool = False,
    max_filings_per_issuer: int = 2,
) -> dict[str, int]:
    """Run idempotent migrations + EDGAR/FX Bronze -> Silver -> Gold ingest."""
    if not settings.direct_database_url:
        raise RuntimeError("DIRECT_DATABASE_URL must be set to run Milestone 1 pipeline.")

    apply_migrations(settings.direct_database_url)
    universe = {i.ticker.upper(): i for i in load_universe(Path("config/universe.yaml"))}
    selected = [universe[t.upper()] for t in tickers]
    crosswalk = load_xbrl_crosswalk(Path("config/xbrl_crosswalk.yaml"))
    bronze = BronzeStore(
        root_dir=bronze_dir,
        s3_client=create_s3_client(settings),
        bucket_name=settings.bronze_bucket,
    )
    throttler = EdgarTokenBucketThrottler()
    today = date.today()

    with psycopg.connect(settings.direct_database_url, autocommit=True) as pre_conn:
        bronze.preload_from_db(pre_conn)

    fx_rows = []
    async with httpx.AsyncClient(timeout=30.0) as fx_client:
        for series_id in ("DEXUSEU", "DEXTAUS"):
            resp = await fx_client.get(fred_csv_url(series_id))
            resp.raise_for_status()
            raw_csv = resp.content
            bronze.put_if_changed(
                feed_type=f"fred_{series_id.lower()}",
                cik=None,
                object_key=fx_key(today, series_id, sha256_bytes(raw_csv)),
                raw_bytes=raw_csv,
            )
            fx_rows.extend(parse_fred_h10_csv(resp.text, series_id))

    silver_count = 0
    gold_count = 0
    price_count = 0
    shock_count = 0
    chunk_count = 0
    embedded_count = 0
    incomplete_count = 0
    quota_paused = False
    remaining_sections = 0
    embedder = (
        GeminiEmbedder(settings.gemini_api_key, min_batch_interval_seconds=1.0)
        if include_unstructured and settings.gemini_api_key
        else None
    )

    async with httpx.AsyncClient(headers=build_edgar_headers(user_agent), timeout=30.0) as client:
        with psycopg.connect(settings.direct_database_url, autocommit=True) as conn:
            with conn.cursor() as cur:
                fx_recent = [fx for fx in fx_rows if fx.rate_date >= date(2015, 1, 1)]
                cur.executemany(
                    """
                    INSERT INTO silver_fx_rates (
                        currency_pair, rate_date, raw_quote, quote_convention,
                        usd_per_native_unit, fx_source, is_carry_forward
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (currency_pair, rate_date) DO UPDATE SET
                        raw_quote = EXCLUDED.raw_quote,
                        usd_per_native_unit = EXCLUDED.usd_per_native_unit,
                        fx_source = EXCLUDED.fx_source,
                        is_carry_forward = EXCLUDED.is_carry_forward
                    """,
                    [
                        (
                            fx.currency_pair,
                            fx.rate_date,
                            fx.raw_quote,
                            fx.quote_convention,
                            fx.usd_per_native_unit,
                            fx.fx_source,
                            fx.is_carry_forward,
                        )
                        for fx in fx_recent
                    ],
                )

                for issuer in selected:
                    cur.execute(
                        """
                        INSERT INTO gold_company_dim (
                            cik, ticker, security_type, legal_name, supply_chain_layer,
                            xbrl_taxonomy, native_currency, effective_from, effective_to
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, DATE '1900-01-01', NULL)
                        ON CONFLICT (cik, ticker, effective_from) DO UPDATE SET
                            legal_name = EXCLUDED.legal_name,
                            supply_chain_layer = EXCLUDED.supply_chain_layer
                        """,
                        (
                            issuer.cik,
                            issuer.ticker,
                            issuer.security_type,
                            issuer.legal_name,
                            issuer.supply_chain_layer,
                            issuer.xbrl_taxonomy,
                            issuer.native_currency,
                        ),
                    )

                    submissions = await fetch_submissions_with_overflow(
                        client, issuer.cik, throttler
                    )
                    sub_bytes = json.dumps(submissions).encode("utf-8")
                    bronze.put_if_changed(
                        feed_type="edgar_submissions",
                        cik=issuer.cik,
                        object_key=submissions_key(issuer.cik, sha256_bytes(sub_bytes)),
                        raw_bytes=sub_bytes,
                    )

                    companyfacts = await fetch_companyfacts(client, issuer.cik, throttler)
                    cf_bytes = json.dumps(companyfacts).encode("utf-8")
                    bronze.put_if_changed(
                        feed_type="edgar_companyfacts",
                        cik=issuer.cik,
                        object_key=companyfacts_key(issuer.cik, sha256_bytes(cf_bytes)),
                        raw_bytes=cf_bytes,
                    )

                    acc_map = merge_submissions_filings(submissions)
                    silver_facts = extract_silver_xbrl_facts(
                        issuer=issuer,
                        companyfacts=companyfacts,
                        acceptance_map=acc_map,
                        crosswalk=crosswalk,
                        fx_rates=fx_rows,
                    )
                    cur.executemany(
                        """
                        INSERT INTO silver_xbrl_facts (
                            cik, accession_number, form_type, filed_at_utc, canonical_kpi,
                            source_concept, taxonomy, period_start_date, period_end_date,
                            fiscal_year, fiscal_period, frame, native_value, native_currency,
                            fx_rate_date, fx_source, fx_conversion_method, usd_value
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (
                            cik, accession_number, canonical_kpi,
                            period_start_date, period_end_date
                        ) DO UPDATE SET
                            native_value = EXCLUDED.native_value,
                            usd_value = EXCLUDED.usd_value,
                            fx_rate_date = EXCLUDED.fx_rate_date,
                            fx_source = EXCLUDED.fx_source
                        """,
                        [
                            (
                                sf.cik,
                                sf.accession_number,
                                sf.form_type,
                                sf.filed_at_utc,
                                sf.canonical_kpi,
                                sf.source_concept,
                                sf.taxonomy,
                                sf.period_start_date,
                                sf.period_end_date,
                                sf.fiscal_year,
                                sf.fiscal_period,
                                sf.frame,
                                sf.native_value,
                                sf.native_currency,
                                sf.fx_rate_date,
                                sf.fx_source,
                                sf.fx_conversion_method,
                                sf.usd_value,
                            )
                            for sf in silver_facts
                        ],
                    )
                    silver_count += len(silver_facts)

                    gold_facts = resolve_pit_fundamentals(silver_facts)
                    cur.executemany(
                        """
                        INSERT INTO gold_fundamentals_pit (
                            cik, canonical_kpi, period_start_date, period_end_date,
                            accession_number, form_type, filed_at_utc, fiscal_year,
                            fiscal_period, native_value, native_currency, fx_rate_date,
                            fx_source, fx_conversion_method, usd_value
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (
                            cik, canonical_kpi, period_start_date,
                            period_end_date, accession_number
                        ) DO UPDATE SET
                            native_value = EXCLUDED.native_value,
                            usd_value = EXCLUDED.usd_value
                        """,
                        [
                            (
                                gf.cik,
                                gf.canonical_kpi,
                                gf.period_start_date,
                                gf.period_end_date,
                                gf.accession_number,
                                gf.form_type,
                                gf.filed_at_utc,
                                gf.fiscal_year,
                                gf.fiscal_period,
                                gf.native_value,
                                gf.native_currency,
                                gf.fx_rate_date,
                                gf.fx_source,
                                gf.fx_conversion_method,
                                gf.usd_value,
                            )
                            for gf in gold_facts
                        ],
                    )
                    gold_count += len(gold_facts)

                    if include_tiingo and settings.tiingo_api_key:
                        raw_prices = await fetch_tiingo_eod(
                            client,
                            issuer.ticker,
                            settings.tiingo_api_key,
                            start_date=today - timedelta(days=365 * 3),
                        )
                        p_bytes = json.dumps(raw_prices).encode("utf-8")
                        bronze.put_if_changed(
                            feed_type="tiingo_eod",
                            cik=issuer.cik,
                            object_key=tiingo_key(today, issuer.cik, sha256_bytes(p_bytes)),
                            raw_bytes=p_bytes,
                        )
                        price_rows = parse_tiingo_eod_payload(issuer.cik, issuer.ticker, raw_prices)
                        shocks = compute_adjusted_shocks(price_rows, threshold_pct=0.03)
                        ordered_prices = sorted(price_rows, key=lambda r: r.trade_date)
                        ret_by_date: dict[date, float | None] = {}
                        for idx, pr in enumerate(ordered_prices):
                            if idx == 0 or ordered_prices[idx - 1].adj_close <= 0:
                                ret_by_date[pr.trade_date] = None
                            else:
                                ret_by_date[pr.trade_date] = round(
                                    (pr.adj_close / ordered_prices[idx - 1].adj_close) - 1.0, 8
                                )
                        cur.executemany(
                            """
                            INSERT INTO silver_daily_prices (
                                cik, ticker, trade_date, close, adj_close, volume, daily_return_adj
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (cik, ticker, trade_date) DO UPDATE SET
                                close = EXCLUDED.close,
                                adj_close = EXCLUDED.adj_close,
                                volume = EXCLUDED.volume,
                                daily_return_adj = EXCLUDED.daily_return_adj
                            """,
                            [
                                (
                                    pr.cik,
                                    pr.ticker,
                                    pr.trade_date,
                                    pr.close,
                                    pr.adj_close,
                                    pr.volume,
                                    ret_by_date[pr.trade_date],
                                )
                                for pr in ordered_prices
                            ],
                        )
                        price_count += len(ordered_prices)
                        cur.executemany(
                            """
                            INSERT INTO gold_shock_events (
                                shock_id, cik, ticker, trade_date, adj_close,
                                daily_return_adj, threshold_pct, event_ts_utc
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (cik, ticker, trade_date) DO UPDATE SET
                                adj_close = EXCLUDED.adj_close,
                                daily_return_adj = EXCLUDED.daily_return_adj
                            """,
                            [
                                (
                                    sh.shock_id,
                                    sh.cik,
                                    sh.ticker,
                                    sh.trade_date,
                                    sh.adj_close,
                                    sh.daily_return_adj,
                                    sh.threshold_pct,
                                    sh.event_ts_utc,
                                )
                                for sh in shocks
                            ],
                        )
                        shock_count += len(shocks)

                    if include_unstructured:
                        recent = submissions.get("filings", {}).get("recent", {})
                        accs = recent.get("accessionNumber", [])
                        forms = recent.get("form", [])
                        acc_dts = recent.get("acceptanceDateTime", [])
                        prim_docs = recent.get("primaryDocument", [])
                        annual_forms = {"10-K", "20-F"}
                        quarterly_forms = {"10-Q"}

                        # Always select latest annual filing(s) plus subsequent 10-Qs.
                        annual_indices = [
                            idx
                            for idx, (frm, pdoc, acc_dt) in enumerate(
                                zip(forms, prim_docs, acc_dts, strict=False)
                            )
                            if frm in annual_forms and frm in issuer.forms and pdoc and acc_dt
                        ][:1]
                        quarterly_indices = [
                            idx
                            for idx, (frm, pdoc, acc_dt) in enumerate(
                                zip(forms, prim_docs, acc_dts, strict=False)
                            )
                            if frm in quarterly_forms and frm in issuer.forms and pdoc and acc_dt
                        ][: max(1, max_filings_per_issuer - len(annual_indices))]

                        selected_indices = sorted(set(annual_indices + quarterly_indices))
                        for idx in selected_indices:
                            acc = accs[idx]
                            frm = forms[idx]
                            acc_dt = acc_dts[idx]
                            pdoc = prim_docs[idx]
                            acc_nodash = str(acc).replace("-", "")
                            doc_url = (
                                f"https://www.sec.gov/Archives/edgar/data/"
                                f"{int(issuer.cik)}/{acc_nodash}/{pdoc}"
                            )
                            await throttler.acquire()
                            doc_resp = await client.get(doc_url)
                            if doc_resp.status_code != 200:
                                continue
                            throttler.record_success()
                            res = await run_unstructured_backfill(
                                conn=conn,
                                cik=issuer.cik,
                                ticker=issuer.ticker,
                                form_type=str(frm),
                                accession_number=str(acc),
                                filed_at_utc=parse_acceptance_datetime_utc(str(acc_dt)),
                                filing_html=doc_resp.content,
                                primary_doc=str(pdoc),
                                bronze=bronze,
                                embedder=embedder,
                                is_fpi=("20-F" in issuer.forms),
                                embedding_paused=quota_paused,
                            )
                            chunk_count += res["chunks"]
                            embedded_count += res["embedded"]
                            incomplete_count += res.get("incomplete_sections", 0)
                            if res.get("quota_paused", 0):
                                quota_paused = True
                            remaining_sections += res.get("remaining_sections", 0)

                for rec in bronze.manifest:
                    cur.execute(
                        """
                        INSERT INTO ops_bronze_manifest (
                            object_key, feed_type, cik, sha256, byte_size, fetched_at_utc
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (object_key) DO NOTHING
                        """,
                        (
                            rec.object_key,
                            rec.feed_type,
                            rec.cik,
                            rec.sha256,
                            rec.byte_size,
                            rec.fetched_at_utc,
                        ),
                    )

    return {
        "silver_facts": silver_count,
        "gold_facts": gold_count,
        "prices": price_count,
        "shocks": shock_count,
        "chunks": chunk_count,
        "embedded": embedded_count,
        "incomplete_sections": incomplete_count,
        "embedding_quota_paused": int(quota_paused),
        "remaining_sections": remaining_sections,
        "bronze_uploaded": bronze.uploaded_count,
        "bronze_skipped": bronze.skipped_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 1/2 Bronze->Silver->Gold pipeline")
    parser.add_argument("--tickers", nargs="+", default=["NVDA", "TSM"])
    parser.add_argument(
        "--user-agent",
        default="ResearchCopilot contact@sec-research-copilot.org",
        help="SEC EDGAR Fair Access User-Agent",
    )
    parser.add_argument("--include-tiingo", action="store_true")
    parser.add_argument("--include-unstructured", action="store_true")
    parser.add_argument("--max-filings-per-issuer", type=int, default=2)
    args = parser.parse_args()
    counts = asyncio.run(
        run_milestone1_pipeline(
            tickers=args.tickers,
            user_agent=args.user_agent,
            settings=Settings(),
            include_tiingo=args.include_tiingo,
            include_unstructured=args.include_unstructured,
            max_filings_per_issuer=args.max_filings_per_issuer,
        )
    )
    print(f"Pipeline ingest complete: {counts}")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(f"### Daily Ingest Summary\n\n`{json.dumps(counts)}`\n")
            if counts.get("embedding_quota_paused"):
                fh.write(
                    f"\n> **Checkpoint:** Gemini embedding quota paused cleanly with "
                    f"`{counts.get('remaining_sections', 0)}` section(s) queued for next run.\n"
                )
            if counts.get("incomplete_sections", 0) > 0:
                fh.write(
                    f"\n> **Warning:** {counts['incomplete_sections']} incomplete annual "
                    "section(s) detected (< 3,000 chars).\n"
                )


if __name__ == "__main__":
    main()
