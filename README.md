# Cancer Errors
Run locally with Python 3.14 and uv.

    uv venv .venv
    uv pip install -r requirements.txt
    source .venv/bin/activate
    python -m unittest
    python benchmark.py demo
    python audit.py demo/manifest.json demo-report
    python audit.py replication/manifest.json replication-review --indexed
    python pmc.py pilot
    python audit.py pilot/manifest.json pilot-review --indexed

Open each output directory's index.html. Keep originals in place. Review locally with the ID shown in the report.

    python audit.py pilot/manifest.json pilot-review --review MATCH_ID explained "Shared control disclosed in legend"

Statuses are pending, explained, artifact, unresolved and confirmed. Confirmed describes image overlap only. The SQLite ledger preserves previous decisions and timestamps. Scores are method-specific. No model calls are made. Review prompts accompany the exports.

## What the pilot covers
pmc.py freezes the first 100 PMC search results in search.json. Use a fresh directory and --term for another NCBI expression. The default searches titles for neuroblastoma within the decade, requiring an abstract and open access. This includes adult and preclinical papers. It is a convenience sample. PMC AWS version 1 is used when available, with a fallback to the highest listed version on 404. Only metadata marked CC BY, CC BY-SA or CC0 is eligible. Later corrections must be checked manually. The downloader verifies object MD5 values and extracts captions from JATS. Raster media may include supplementary images and logos. Embedded PDF and Office images are excluded. See papers.json for exclusions and coverage.json for decoding failures.

acquire.py remains an alternative Europe PMC collector. Its live endpoint returned 503 during the pilot. To use local files provide a JSON array of objects with file relative to the manifest directory, paper identifier, caption, url and modality. Only file and paper are required.

## Validation and limitations
The synthetic demo tests ten noise images with exact copies, reflections, inversions and contiguous crops. See replication/README.md for a published positive control. Neither validates sensitivity in oncology.

The baseline compares grayscale pixels, aligned 32 pixel tiles, exact crops and resized thumbnails. Only the first match per image pair is retained. Labels, axes and shared controls can dominate. --sift adds exhaustive cross-image RootSIFT with affine verification. --indexed restricts crop and geometric verification to pairs shortlisted by nearest descriptor votes using FLANN. It can miss small regions, reflected and inverted crops. The thumbnail comparisons still scale quadratically. These are pilot modes.

Handmer's MIT implementation https://github.com/CHandmer/figure-screen uses GPU RootSIFT and a crowd filter. This CPU implementation uses a two-neighbour ratio test. Compare https://rtrd.dev/duped/alz/ before scaling. Melissa's public report gives examples but insufficient details for exact replication. Compare dense copy-move https://github.com/researchintegrity/copy-move-detection with the sparse tile baseline.

Outstanding work includes age classification, correction lookups, model execution logs, modality benchmarks, representative sampling and independent human review before scaling.

## Evidence archive
Each audit and review command records the starting and ending state under the report's trail directory. events.jsonl links each event to the SHA-256 of the preceding event, without the newline. File contents are stored by SHA-256 in objects/. The event includes paths, file sizes and modification times, command arguments, UTC capture time, environment, code, inputs, evidence and the SQLite ledger. Keep each output directory private. Review notes and local paths are included. Use separate directories for distinct datasets. Keep an independent copy of the printed digest immediately after each run.

    python trail.py pilot-review/trail
    python trail.py validation/trail 195bd12b39ef13fd9d6f4e6496ffbb71acd5b8f120730dcde33902a77c1c78d8
    python attest.py pilot new-validation

Verification reads archived objects. Live files may change independently. A subsequent review changes the tip. An independently kept tip can expose rewriting of the archive. Local clocks, file timestamps and unsigned logs cannot prove authorship or establish a trusted external time. The original pilot predates automatic logging. Its archive was reconstructed locally. The AWS metadata recheck was recorded live. Future pmc.py network requests log URL, timestamps, status, available response identifiers, size and SHA-256 in requests.jsonl. Cached hits do not issue requests.
