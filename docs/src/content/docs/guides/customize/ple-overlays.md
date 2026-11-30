---
title: PLE row overlays on V100
description: Load read-only row replacements for Flash-Next PLE tables.
---

The V100 Qwen4-Exp / Flash-Next implementation can load a read-only PLE row
overlay at model startup:

```bash
MISTRALRS_PLE_OVERLAY=/path/to/knowledge.pleo mistralrs serve -m /path/to/model
```

The `.pleo` file uses the ENGRAFT format: ASCII `PLEO`, little-endian u32 row
count and head width, i32 global row IDs, then row-major f32 replacement
vectors. The width must match the loaded PLE table (160 for Flash-Next).
Global IDs include the model's per-head hash offsets. The loader accepts
unsorted IDs and rejects duplicates, invalid rows, nonfinite values and
malformed files.

Use an overlay produced for the exact model checkpoint and hash constants.
The format does not carry a model fingerprint. A successful load does not
establish that an overlay was trained for this model.

Replacements happen after gathering and tensor-parallel reduction, before
the PLE gate and projections. Host, pinned/mapped FP8, GGUF and resident
table paths use the same row replacement semantics. Each TP rank keeps a
copy of the overlay's f32 vectors. Vectors convert directly to the model's
hidden-state dtype; the original checkpoint is never modified.

Omitting the variable adds no overlay kernel. An empty overlay preserves the
original embeddings exactly. Changing or removing an overlay requires a
service restart. Enabled overlays add a device kernel and an output tensor
at each PLE invocation; profile the intended workload to measure overhead.
