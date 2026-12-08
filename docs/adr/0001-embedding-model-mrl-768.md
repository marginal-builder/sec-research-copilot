# Lock gemini-embedding-001 at 768 Dimensions (halfvec)

The Neon Free Tier caps each Postgres project at 1 GB, and full 3072-dimensional float32 embeddings for 15–30 tickers would breach that limit. We lock `gemini-embedding-001` truncated via Matryoshka Representation Learning (MRL) to 768 dimensions and stored as `halfvec(768)` (~376.5 MB for 15 tickers, ~738.0 MB for 30 tickers), with mandatory manual L2 normalization before storage, explicit `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY` task types, and `embedding_model_id` + `embedding_dims` + `chunking_version` stamped on every chunk.

## Considered Options

- **3072-d float32 (`gemini-embedding-001`)**: Higher theoretical precision, but requires ~4x storage and exceeds Neon's 1 GB single-project limit even at 15 tickers.
- **`gemini-embedding-2` (768-d MRL)**: Newer model, but incompatible vector space with `001` and less established free-tier backfill throughput telemetry.

## Consequences

- Any future switch to `gemini-embedding-2` or a different dimension requires a full corpus re-index migration rather than mixed-model querying.
