"""Shared setup and diagnostics for the reproducible experiment scripts."""
import sys
from pathlib import Path
import numpy as np
from otime.index import LocalSTIP
from otime.memory import LocalMemory

ROOT = Path(__file__).resolve().parent
NAMES = ('ML100K', 'ML1M', 'AmazonBeauty')
# Fixed pilot-selected (floor, decay days, penalty coefficient).
PARAMS = {'ML100K': (.2, 12., .01), 'ML1M': (.2, 12., .01),
          'AmazonBeauty': (.5, 12., .02)}


def precompile_index(cfg):
    """Keep index JIT startup outside measured warmup/online loops."""
    memory = LocalMemory(90)
    query = np.zeros(cfg.space_dim)
    memory.upsert(0, 0, 3, 0, query)
    index = LocalSTIP(cfg.space_dim)
    index.build(memory)
    index.search(query, 0, memory)
    index.boundary_pool(query, 0, memory, .3, cfg)


def peak_rss_mib():
    """Process peak RSS on Unix; NaN where resource is unavailable (e.g. Windows)."""
    try:
        import resource
    except ImportError:
        return float('nan')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 2 if sys.platform == 'darwin' else 1024)
