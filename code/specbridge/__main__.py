"""``python -m specbridge <command>``: the quick-start entry point (same as ``python -m specbridge.cli``)."""
import sys

from .cli import main

sys.exit(main())
