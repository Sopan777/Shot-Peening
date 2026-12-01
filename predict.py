"""Compatibility entry point for SPIRE inference."""
from spire.inference.predict import (
    DEFAULT_MODEL,
    analyze_image,
    load_image,
    load_model,
    main,
    overlay,
    parse_threshold,
)

if __name__ == '__main__':
    raise SystemExit(main())
