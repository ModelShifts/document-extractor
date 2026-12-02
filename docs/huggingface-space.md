# Optional CPU Space setup

For a separate Gradio Space, set its README metadata to the following values.

```yaml
---
title: Document extractor
sdk: gradio
app_file: app.py
---
```

Install the checkout with `.[demo]`. Include the sample PDFs, schema YAML and precomputed cache entries for the intended documents, locales and questions. To create these entries, use the live demo with your selected backend before packaging the cache.

Set `MS_DEMO_PRECOMPUTED=1`, point `MS_CACHE_DIR` at the included directory, and match the backend, model, retrieval, OCR and budget settings used to write the cache. Set `GRADIO_SERVER_NAME=0.0.0.0` and `GRADIO_SERVER_PORT=7860`. The read-only callbacks need no model weights or API key. An uncached selection displays a cache-miss message.
