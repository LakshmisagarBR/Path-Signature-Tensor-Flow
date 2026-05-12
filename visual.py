"""
MODULE 3 — Static visualisation.
Bloomberg Dark multi-panel dashboard: 3D signature tensor field + 4 right panels.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['figure.facecolor'] = '#000000'
matplotlib.rcParams['savefig.facecolor'] = '#000000'
matplotlib.rcParams['savefig.pad_inches'] = 0
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from config import THEME, CMAP_SIGNATURE, CMAP_LEVY, CONFIG


def _style_ax(ax):
    ax.set_facecolor(THEME["PANEL_BG"])
    for sp in ax.spines.values():
        sp.set_color(THEME["SPINE"])
        sp.set_linewidth(0.5)
    ax.tick_params(colors=THEME["TEXT_DIM"], labelsize=8, direction="in", length=3)
    ax.yaxis.grid(True, color=THEME["GRID"], linewidth=0.3, alpha=0.45)
    ax.xaxis.grid(True, color=THEME["GRID"], linewidth=0.3, alpha=0.25)


def _draw_title_block(fig, bundle):
    fig.text(0.50, 0.96,
             "PATH SIGNATURE TENSOR FLOW  |  ITERATED RETURN INTEGRALS ON S&P 500",
             ha="center", va="center", fontsize=22, fontweight="bold",
             color=THEME["ORANGE"], fontfamily=THEME["FONT"])
    fig.text(0.50, 0.93,
             r"$S(X)^{i,j}=\int_0^T\!\int_0^t dX^i(s)\,dX^j(t)$"
             f"     $d={CONFIG['N_PC']}$   $D={CONFIG['SIG_DEPTH']}$   "
             f"$W={CONFIG['WINDOW']}d$   components=${CONFIG['GRID_N']}$",
             ha="center", va="center", fontsize=11,
             color=THEME["TEXT_DIM"], fontfamily=THEME["FONT"])

    sn = bundle["sig_norm"]
    ln = bundle["levy_norm"]
    l2p = bundle["level2_power"]
    fig.text(0.96, 0.885,
             f"max\u2016S\u2016={sn.max():.2f}    peak\u2016L\u2016_F={ln.max():.2f}    "
             f"L2%={l2p.mean()*100:.0f}%",
             ha="right", va="center", fontsize=10, fontweight="bold",
             color=THEME["YELLOW"], fontfamily=THEME["FONT"])

    fig.text(0.98, 0.012, THEME["WATERMARK"],
             ha="right", va="bottom", fontsize=10,
             color=THEME["TEXT_DIM"], fontfamily=THEME["FONT"], alpha=0.60)


def _draw_3d_surface(ax, bundle):
    # CRITICAL: set the 2D background of the 3D axes to pure black.
    # Without this, the area between the subplot boundary and the 3D
    # wireframe box defaults to white — this is the primary source of
    # the "white background" that no amount of savefig tweaking can fix.
    ax.set_facecolor(THEME["BG"])

    SIG = bundle["SIG_mesh"]
    T_M = bundle["T_mesh"]
    Z = bundle["sig_surface"]
    N_t = bundle["N_t"]
    N_sig = bundle["N_sig"]
    bnd_l2, bnd_l3 = bundle["level_boundaries"]
    crash_mask = bundle["crash_mask"]
    sn = bundle["sig_norm"]
    ln = bundle["levy_norm"]

    pane = (0.02, 0.02, 0.02, 1)
    ax.xaxis.set_pane_color(pane)
    ax.yaxis.set_pane_color(pane)
    ax.zaxis.set_pane_color(pane)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"]["color"] = (0.13, 0.13, 0.13, 0.6)
        axis._axinfo["grid"]["linewidth"] = 0.4

    ax.plot_surface(SIG, T_M, Z, cmap=CMAP_SIGNATURE, alpha=0.95,
                    rstride=1, cstride=1,
                    edgecolor=(1.0, 0.30, 0.55, 0.10), linewidth=0.18,
                    antialiased=True, zorder=1)

    z_floor = -0.03
    ax.contourf(SIG, T_M, Z, zdir="z", offset=z_floor,
                cmap=CMAP_SIGNATURE, alpha=0.25, levels=14)

    for bx, col, lbl in [(bnd_l2 - 0.5, THEME["CYAN"], "L1"),
                          (bnd_l3 - 0.5, THEME["ORANGE"], "L2")]:
        ys_plane = np.array([[0, N_t - 1], [0, N_t - 1]])
        xs_plane = np.array([[bx, bx], [bx, bx]])
        zs_plane = np.array([[0, 0], [1.15, 1.15]])
        ax.plot_surface(xs_plane, ys_plane, zs_plane,
                        color=col, alpha=0.06, zorder=2)
        ax.plot([bx, bx], [0, N_t - 1], [0.005, 0.005],
                color=col, lw=1.2, alpha=0.6, zorder=5)

    ax.plot([N_sig - 1, N_sig - 1], [0, N_t - 1], [0.005, 0.005],
            color="#ffffff", lw=0.6, alpha=0.3, zorder=5)

    ax.text(bnd_l2 / 2, N_t - 2, 1.18, "L1", color=THEME["CYAN"],
            fontsize=8, ha="center", fontweight="bold", alpha=0.7)
    ax.text((bnd_l2 + bnd_l3) / 2, N_t - 2, 1.18, "L2", color=THEME["MAGENTA"],
            fontsize=8, ha="center", fontweight="bold", alpha=0.7)
    ax.text((bnd_l3 + N_sig) / 2, N_t - 2, 1.18, "L3", color="#ffffff",
            fontsize=8, ha="center", fontweight="bold", alpha=0.5)

    sn_norm = sn / (sn.max() + 1e-30)
    x_ridge = np.full(N_t, N_sig // 2, dtype=float)
    t_ridge = np.arange(N_t, dtype=float)
    for lw_g, a_g in [(7.0, 0.09), (3.0, 0.42), (1.4, 0.94)]:
        ax.plot(x_ridge, t_ridge, sn_norm, color=THEME["YELLOW"],
                lw=lw_g, alpha=a_g, zorder=20)

    ln_norm = ln / (ln.max() + 1e-30)
    x_levy = np.full(N_t, 10.0)
    for lw_g, a_g in [(6.0, 0.08), (2.5, 0.35), (1.2, 0.88)]:
        ax.plot(x_levy, t_ridge, ln_norm, color=THEME["MAGENTA"],
                lw=lw_g, alpha=a_g, zorder=19)

    levy_comp_idx = [bnd_l2 + 1, bnd_l2 + 5, bnd_l2 + 6,
                     bnd_l2 + 10, bnd_l2 + 11, bnd_l2 + 15]
    for ci in range(N_t):
        if crash_mask[ci]:
            for comp_i in levy_comp_idx:
                if comp_i < N_sig and Z[comp_i, ci] > 0.45:
                    ax.scatter([comp_i], [ci], [Z[comp_i, ci] + 0.02],
                               s=22, color=THEME["MAGENTA"], zorder=30, alpha=0.85)

    crash_groups = []
    in_crash = False
    for ci in range(N_t):
        if crash_mask[ci] and not in_crash:
            crash_start = ci
            in_crash = True
        elif not crash_mask[ci] and in_crash:
            crash_groups.append((crash_start, ci))
            in_crash = False
    if in_crash:
        crash_groups.append((crash_start, N_t))

    for cs, ce in crash_groups:
        mid = (cs + ce) / 2.0
        xs_c = np.array([[mid, mid], [mid, mid]])
        ys_c = np.array([[cs - 0.5, ce + 0.5], [cs - 0.5, ce + 0.5]])
        zs_c = np.array([[0, 0], [1.15, 1.15]])
        ax.plot_surface(xs_c, ys_c, zs_c, color=THEME["RED"],
                        alpha=0.10, zorder=3)

    ax.set_xlabel("Signature Component", fontsize=10, fontweight="bold",
                  color=THEME["TEXT_DIM"], labelpad=12, fontfamily=THEME["FONT"])
    ax.set_ylabel("Window Index", fontsize=10, fontweight="bold",
                  color=THEME["TEXT_DIM"], labelpad=10, fontfamily=THEME["FONT"])
    ax.set_zlabel("|log S(X)| normalised", fontsize=10, fontweight="bold",
                  color=THEME["TEXT_DIM"], labelpad=10, fontfamily=THEME["FONT"])
    ax.tick_params(axis="both", colors=THEME["TEXT_DIM"], labelsize=7)

    xticks = [0, bnd_l2, bnd_l3, N_sig - 1]
    xticklabels = ["1", str(bnd_l2), str(bnd_l3), str(N_sig - 1)]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)

    ax.set_box_aspect(CONFIG["BOX_ASPECT"])
    ax.view_init(elev=CONFIG["ELEV_DEFAULT"], azim=CONFIG["AZIM_DEFAULT"])
    ax.set_zlim(-0.02, 1.2)


def _draw_r1(ax, bundle):
    _style_ax(ax)
    td = bundle["time_days"]
    sn = bundle["sig_norm"]
    l1p = bundle["level1_power"] * sn
    l2p = bundle["level2_power"] * sn
    l3p = bundle["level3_power"] * sn

    ax.fill_between(td, 0, sn, color=THEME["ORANGE"], alpha=0.12)
    ax.fill_between(td, 0, l1p, color=THEME["CYAN"], alpha=0.55, label="L1")
    ax.fill_between(td, l1p, l1p + l2p, color=THEME["MAGENTA"], alpha=0.55, label="L2")
    ax.fill_between(td, l1p + l2p, l1p + l2p + l3p, color=THEME["YELLOW"], alpha=0.55, label="L3")

    for s_start, s_end, _ in CONFIG["STRESS"]:
        ax.axvline(s_start, color=THEME["RED"], lw=0.8, ls="--", alpha=0.5)
        ax.axvline(s_end, color=THEME["RED"], lw=0.8, ls="--", alpha=0.5)

    ax.set_ylabel("\u2016S(X)\u2016", color=THEME["TEXT_DIM"], fontsize=9)
    ax.set_title("SIGNATURE NORM", color=THEME["ORANGE"], fontsize=9,
                 fontweight="bold", pad=4)
    leg = ax.legend(loc="upper left", fontsize=7, facecolor=THEME["BG"],
                    edgecolor=THEME["GRID"])
    for t in leg.get_texts():
        t.set_color(THEME["TEXT_DIM"])


def _draw_r2(ax, bundle):
    _style_ax(ax)
    td = bundle["time_days"]
    ln = bundle["levy_norm"]

    ax.fill_between(td, 0, ln, color=THEME["MAGENTA"], alpha=0.25)
    ax.plot(td, ln, color=THEME["MAGENTA"], lw=1.2, alpha=0.9)
    mean_ln = ln.mean()
    ax.axhline(mean_ln, color=THEME["TEXT_DIM"], lw=0.7, ls=":", alpha=0.5)

    for s_start, s_end, _ in CONFIG["STRESS"]:
        ax.axvline(s_start, color=THEME["RED"], lw=0.8, ls="--", alpha=0.5)

    ax.annotate("L\u00c9VY AREA \u2248 0 \u2192 crash", xy=(0.5, 0.92),
                xycoords="axes fraction", fontsize=6.5,
                color=THEME["TEXT_DIM"], ha="center", alpha=0.7)
    ax.set_ylabel("\u2016L\u2016_F", color=THEME["TEXT_DIM"], fontsize=9)
    ax.set_title("L\u00c9VY AREA NORM", color=THEME["MAGENTA"], fontsize=9,
                 fontweight="bold", pad=4)


def _draw_r3(ax, bundle):
    _style_ax(ax)
    td = bundle["time_days"]
    l1f = bundle["level1_power"]
    l2f = bundle["level2_power"]
    l3f = bundle["level3_power"]

    ax.fill_between(td, 0, l1f, color=THEME["CYAN"], alpha=0.6, label="L1%")
    ax.fill_between(td, l1f, l1f + l2f, color=THEME["MAGENTA"], alpha=0.6, label="L2%")
    ax.fill_between(td, l1f + l2f, l1f + l2f + l3f, color=THEME["ORANGE"], alpha=0.6, label="L3%")

    for s_start, s_end, _ in CONFIG["STRESS"]:
        ax.axvline(s_start, color=THEME["RED"], lw=0.8, ls="--", alpha=0.5)

    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Fraction", color=THEME["TEXT_DIM"], fontsize=9)
    ax.set_title("LEVEL POWER", color=THEME["YELLOW"], fontsize=9,
                 fontweight="bold", pad=4)
    leg = ax.legend(loc="upper left", fontsize=7, facecolor=THEME["BG"],
                    edgecolor=THEME["GRID"])
    for t in leg.get_texts():
        t.set_color(THEME["TEXT_DIM"])


def _draw_r4(ax, bundle):
    _style_ax(ax)
    td = bundle["time_days"]
    ce = bundle["chen_error"]
    ce_safe = np.clip(ce, 1e-16, None)

    ax.semilogy(td, ce_safe, color=THEME["GREEN"], lw=1.0, alpha=0.9)

    threshold = 1e-6
    spike_mask = ce > threshold
    if spike_mask.any():
        spike_idx = np.where(spike_mask)[0]
        for si in spike_idx:
            ax.scatter(td[si], ce_safe[si], s=18, color=THEME["RED"],
                       zorder=10, alpha=0.9)
        ax.annotate("DISCRETISATION\nARTEFACT",
                    xy=(td[spike_idx[0]], ce_safe[spike_idx[0]]),
                    xytext=(td[spike_idx[0]] + 30, ce_safe[spike_idx[0]] * 10),
                    fontsize=6, color=THEME["RED"], alpha=0.8,
                    arrowprops=dict(arrowstyle="->", color=THEME["RED"], lw=0.6))

    for s_start, s_end, _ in CONFIG["STRESS"]:
        ax.axvline(s_start, color=THEME["RED"], lw=0.8, ls="--", alpha=0.3)

    ax.set_ylabel("Residual", color=THEME["TEXT_DIM"], fontsize=9)
    ax.set_xlabel("Calendar Day", color=THEME["TEXT_DIM"], fontsize=9)
    ax.set_title("CHEN IDENTITY CHECK", color=THEME["GREEN"], fontsize=9,
                 fontweight="bold", pad=4)


def _grab_rgb(fig):
    """
    Extract pure RGB pixels from a rendered matplotlib figure.

    Bypasses fig.savefig() entirely — no PNG encoding, no alpha channel,
    no PIL round-trip.  Grabs the raw RGBA buffer from the Agg canvas,
    alpha-composites against pure black in numpy, and returns an RGB
    PIL Image.  This eliminates every known source of white bleed:
      - no savefig transparent/facecolor parameter confusion
      - no PNG encoder edge artefacts
      - no alpha→RGB conversion ambiguity
      - no figure-edge drawn border
    """
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = (rgba[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def render_static(bundle, config=CONFIG):
    fig = plt.figure(figsize=config["FIG_SIZE"], dpi=config["DPI"],
                     facecolor=THEME["BG"])
    fig.patch.set_facecolor(THEME["BG"])

    gs = GridSpec(4, 2, width_ratios=[2.2, 1],
                  left=0.05, right=0.97, top=0.87, bottom=0.07,
                  hspace=0.42, wspace=0.10)

    ax_3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_r1 = fig.add_subplot(gs[0, 1])
    ax_r2 = fig.add_subplot(gs[1, 1])
    ax_r3 = fig.add_subplot(gs[2, 1])
    ax_r4 = fig.add_subplot(gs[3, 1])

    _draw_3d_surface(ax_3d, bundle)
    _draw_r1(ax_r1, bundle)
    _draw_r2(ax_r2, bundle)
    _draw_r3(ax_r3, bundle)
    _draw_r4(ax_r4, bundle)

    _draw_title_block(fig, bundle)

    out = config["STATIC_PNG"]
    img = _grab_rgb(fig)
    plt.close(fig)
    img.save(out)

    print(f"[VISUAL] Static PNG saved \u2192 {out}")