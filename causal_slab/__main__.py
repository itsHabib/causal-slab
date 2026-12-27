"""``python3 -m causal_slab`` CLI entrypoint (forwards to ``ecs.__main__``)."""

import sys
from ecs.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
