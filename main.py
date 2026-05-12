"""
Orchestrator — chains all 4 modules.
Usage:  python main.py          (full pipeline)
        python main.py --no-anim (skip animation)
"""

import time
import sys
import os

def _banner(label):
    print(f"\n{'═' * 60}")
    print(f"  {label}")
    print(f"{'═' * 60}")

def main():
    t0 = time.time()
    no_anim = "--no-anim" in sys.argv

    # ────────────────────────────────────────────
    _banner("MODULE 1 — DATA GENERATION")
    # ────────────────────────────────────────────
    from data import generate_market_data
    from config import CONFIG

    os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)

    returns_df, dates, vol_proxy, tickers, stress = generate_market_data(CONFIG)
    returns_arr = returns_df.values
    print(f"[DATA] Shape: {returns_arr.shape}")
    print(f"[DATA] Stress regimes: {stress}")
    print(f"[DATA] Max annualised vol: {vol_proxy.max():.1%}")

    # ────────────────────────────────────────────
    _banner("MODULE 2 — SIGNATURE ENGINE")
    # ────────────────────────────────────────────
    from engine import compute_signature_surface

    bundle = compute_signature_surface(returns_arr, CONFIG)

    # ────────────────────────────────────────────
    _banner("MODULE 3 — STATIC VISUALISATION")
    # ────────────────────────────────────────────
    from visual import render_static

    render_static(bundle, CONFIG)

    # ────────────────────────────────────────────
    if not no_anim:
        _banner("MODULE 4 — ANIMATION")
        from animate import render_animation
        render_animation(bundle, CONFIG)
    else:
        print("\n[SKIP] Animation skipped (--no-anim)")

    # ────────────────────────────────────────────
    elapsed = time.time() - t0
    _banner("SUMMARY")
    print(f"  Outputs in: {CONFIG['OUT_DIR']}/")
    print(f"  Static PNG: {CONFIG['STATIC_PNG']}")
    if not no_anim:
        print(f"  Animation: {CONFIG['ANIM_GIF']}")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()