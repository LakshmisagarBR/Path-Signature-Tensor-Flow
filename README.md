# Path Signature Tensor Flow

> Visualising the mathematical object that encodes everything about a financial path — and nobody has ever rendered it.

![Path Signature Tensor Flow](outputs/signature_tensor_flow.png)

## What is this

A path signature is the complete "fingerprint" of a time series. Given S&P 500 returns projected onto 5 principal components, this project computes all **155 iterated integrals** up to depth D=3 across rolling 40-day windows — then renders them as a live 3D tensor field.

```
S(X)^{i,j} = ∫₀ᵀ ∫₀ᵗ dXⁱ(s) dXʲ(t)
```

No signature library used. Every iterated integral is implemented from scratch in numpy.

## The three bands

| Band | Components | Color | What it encodes |
|------|-----------|-------|-----------------|
| L1 | 5 terms | Cyan | Net factor momentum over the window |
| L2 / Lévy area | 25 terms | Magenta | Cross-factor coupling — collapses to 0 during crashes |
| L3 | 125 terms | Amber → White | Triple-factor interactions — fires only in systemic crises |

**The Lévy area matrix collapsing to zero is the topological fingerprint of a market crash.**

## Why it matters

The L2 off-diagonal terms (`A^{i,j} = S^{i,j} − S^{j,i}`) measure the signed area enclosed by the path's projection onto each factor-pair plane. When sectors co-crash, this area vanishes. When they rotate into recovery, it explodes. This is visible directly in the 3D surface — no model needed.

## Stack

```
Python · numpy · scipy · matplotlib · Pillow · pandas
```

Zero external signature libraries. Pure math.

## Run

```bash
pip install numpy scipy matplotlib pillow pandas

python main.py            # PNG + 120-frame animated GIF
python main.py --no-anim  # static PNG only
```

## Output

- `signature_tensor_flow.png` — 1920×1080 Bloomberg Dark static dashboard
- `signature_animation.gif` — 120 frames at 10fps (12s loop): REVEAL → HOLD → 360° ORBIT

## Panels

| Panel | What it shows |
|-------|--------------|
| Signature Norm ‖S(X)‖ | Overall path complexity over time with L1/L2/L3 power decomposition |
| Lévy Area ‖L‖_F | Market rotation intensity — zero = crash, spike = recovery |
| Level Power | Fraction of total norm from each level across time |
| Chen Identity Residual | Numerical verification that the implementation is mathematically exact |

## Data

Synthetic S&P 500 universe — 30 stocks across 6 sectors, 504 trading days, GARCH(1,1) with Cholesky cross-asset correlation. Three embedded stress regimes: ×2.5 / ×4.2 / ×5.8 volatility.
