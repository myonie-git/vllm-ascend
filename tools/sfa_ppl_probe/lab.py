#!/usr/bin/env python3
"""See README.md. No third-party Python dependencies on the control side."""

import os

from layerlab.cli import main

if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"STOP: {exc}") from exc
