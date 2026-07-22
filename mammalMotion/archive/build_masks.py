#!/usr/bin/env python3
"""
One-time mask builder for MUTE mammalMotion visualisers.

Builds and caches the land masks used by layer1_visualizer.py and
watson_prior.py. Run this once after setup or any time the study
area bounds change. Subsequent visualiser runs will load instantly.

Usage:
    python3 build_masks.py
"""

import sys
from pathlib import Path
from datetime import datetime

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # mammalMotion/ — where layer1_visualizer.py lives


def build_layer1_mask():
    import layer1_visualizer as L
    cache = HERE.parent / '.land_mask_cache.npy'
    if cache.exists():
        print(f"[layer1] Cache already exists ({cache.name}) — use --rebuild to overwrite.")
        return
    print("[layer1] Building land mask …")
    t0 = datetime.now()
    L.build_land_mask(force_rebuild=True)
    print(f"[layer1] Done in {(datetime.now()-t0).total_seconds():.1f} s → {cache.name}")


def build_watson_mask():
    import watson_prior as W
    cache = HERE / '.watson_mask_cache.npy'
    if cache.exists():
        print(f"[watson] Cache already exists ({cache.name}) — use --rebuild to overwrite.")
        return
    print("[watson] Building water mask …")
    t0 = datetime.now()
    W._build_water_mask()
    print(f"[watson] Done in {(datetime.now()-t0).total_seconds():.1f} s → {cache.name}")


if __name__ == '__main__':
    import sys
    rebuild = '--rebuild' in sys.argv

    if rebuild:
        for f in [HERE.parent / '.land_mask_cache.npy', HERE / '.watson_mask_cache.npy']:
            if f.exists():
                f.unlink()
                print(f"Cleared {f.name}")

    build_layer1_mask()
    build_watson_mask()
    print("\nAll masks ready. Visualisers will now load instantly.")
