"""
MODULE 4 — GIF animation.
120 frames @ 10fps: REVEAL (45) -> HOLD (20) -> ORBIT (55).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['figure.facecolor'] = '#000000'
matplotlib.rcParams['savefig.facecolor'] = '#000000'
matplotlib.rcParams['savefig.pad_inches'] = 0
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from PIL import Image
from config import THEME, CMAP_SIGNATURE, CMAP_LEVY, CONFIG
from visual import _style_ax, _draw_title_block, _grab_rgb


def _quintic_ease(t):
    t = np.clip(t, 0, 1)
    return 6 * t**5 - 15 * t**4 + 10 * t**3


def _get_phase(frame, total):
    n1, n2, n3 = 45, 20, 55
    if frame < n1:
        return "REVEAL", frame / max(n1 - 1, 1)
    elif frame < n1 + n2:
        return "HOLD", (frame - n1) / max(n2 - 1, 1)
    else:
        return "ORBIT", (frame - n1 - n2) / max(n3 - 1, 1)


def _draw_3d_frame(ax, bundle, n_reveal, elev, azim):
    # CRITICAL: set the 2D background of the 3D axes to pure black.
    # Without this, the area between the subplot boundary and the 3D
    # wireframe box defaults to white.
    ax.set_facecolor(THEME["BG"])

    SIG = bundle["SIG_mesh"][:, :n_reveal]
    T_M = bundle["T_mesh"][:, :n_reveal]
    Z = bundle["sig_surface"][:, :n_reveal]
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
                    edgecolor=(1.0, 0.30, 0.55, 0.08), linewidth=0.15,
                    antialiased=True, zorder=1)

    if n_reveal >= 2:
        z_floor = -0.03
        ax.contourf(SIG, T_M, Z, zdir="z", offset=z_floor,
                    cmap=CMAP_SIGNATURE, alpha=0.22, levels=10)

    for bx, col in [(bnd_l2 - 0.5, THEME["CYAN"]), (bnd_l3 - 0.5, THEME["ORANGE"])]:
        if n_reveal >= 2:
            ys_p = np.array([[0, n_reveal - 1], [0, n_reveal - 1]])
            xs_p = np.array([[bx, bx], [bx, bx]])
            zs_p = np.array([[0, 0], [1.15, 1.15]])
            ax.plot_surface(xs_p, ys_p, zs_p, color=col, alpha=0.06, zorder=2)
        ax.plot([bx, bx], [0, n_reveal - 1], [0.005, 0.005],
                color=col, lw=1.0, alpha=0.5, zorder=5)

    sn_norm = sn / (sn.max() + 1e-30)
    t_arr = np.arange(n_reveal, dtype=float)
    x_r = np.full(n_reveal, N_sig // 2, dtype=float)
    for lw_g, a_g in [(6.0, 0.08), (2.5, 0.38), (1.2, 0.90)]:
        ax.plot(x_r, t_arr, sn_norm[:n_reveal], color=THEME["YELLOW"],
                lw=lw_g, alpha=a_g, zorder=20)

    ln_norm = ln / (ln.max() + 1e-30)
    x_lv = np.full(n_reveal, 10.0)
    for lw_g, a_g in [(5.0, 0.07), (2.0, 0.32), (1.0, 0.85)]:
        ax.plot(x_lv, t_arr, ln_norm[:n_reveal], color=THEME["MAGENTA"],
                lw=lw_g, alpha=a_g, zorder=19)

    levy_comp_idx = [bnd_l2 + 1, bnd_l2 + 5, bnd_l2 + 6, bnd_l2 + 10, bnd_l2 + 11]
    for ci in range(n_reveal):
        if crash_mask[ci]:
            for comp_i in levy_comp_idx:
                if comp_i < N_sig and Z[comp_i, ci] > 0.45:
                    ax.scatter([comp_i], [ci], [Z[comp_i, ci] + 0.02],
                               s=18, color=THEME["MAGENTA"], zorder=30, alpha=0.8)

    crash_groups = []
    in_crash = False
    for ci in range(n_reveal):
        if crash_mask[ci] and not in_crash:
            crash_start = ci
            in_crash = True
        elif not crash_mask[ci] and in_crash:
            crash_groups.append((crash_start, ci))
            in_crash = False
    if in_crash:
        crash_groups.append((crash_start, n_reveal))
    for cs, ce in crash_groups:
        mid = (cs + ce) / 2.0
        xs_c = np.array([[mid, mid], [mid, mid]])
        ys_c = np.array([[cs - 0.5, ce + 0.5], [cs - 0.5, ce + 0.5]])
        zs_c = np.array([[0, 0], [1.15, 1.15]])
        ax.plot_surface(xs_c, ys_c, zs_c, color=THEME["RED"], alpha=0.10, zorder=3)

    ax.set_xlabel("Signature Component", fontsize=9, fontweight="bold",
                  color=THEME["TEXT_DIM"], labelpad=10, fontfamily=THEME["FONT"])
    ax.set_ylabel("Window Index", fontsize=9, fontweight="bold",
                  color=THEME["TEXT_DIM"], labelpad=8, fontfamily=THEME["FONT"])
    ax.set_zlabel("|log S|", fontsize=9, fontweight="bold",
                  color=THEME["TEXT_DIM"], labelpad=8, fontfamily=THEME["FONT"])
    ax.tick_params(axis="both", colors=THEME["TEXT_DIM"], labelsize=6)
    xticks = [0, bnd_l2, bnd_l3, N_sig - 1]
    ax.set_xticks(xticks)
    ax.set_xticklabels(["1", str(bnd_l2), str(bnd_l3), str(N_sig - 1)])
    ax.set_box_aspect(CONFIG["BOX_ASPECT"])
    ax.view_init(elev=elev, azim=azim)
    ax.set_zlim(-0.02, 1.2)


def _draw_r_panels(axes, bundle, n_reveal):
    td = bundle["time_days"][:n_reveal]
    sn = bundle["sig_norm"][:n_reveal]
    l1p = bundle["level1_power"][:n_reveal]
    l2p = bundle["level2_power"][:n_reveal]
    l3p = bundle["level3_power"][:n_reveal]
    ln = bundle["levy_norm"][:n_reveal]
    ce = bundle["chen_error"][:n_reveal]

    ax = axes[0]
    _style_ax(ax)
    l1v = l1p * sn
    l2v = l2p * sn
    l3v = l3p * sn
    ax.fill_between(td, 0, sn, color=THEME["ORANGE"], alpha=0.12)
    ax.fill_between(td, 0, l1v, color=THEME["CYAN"], alpha=0.5)
    ax.fill_between(td, l1v, l1v + l2v, color=THEME["MAGENTA"], alpha=0.5)
    ax.fill_between(td, l1v + l2v, l1v + l2v + l3v, color=THEME["YELLOW"], alpha=0.5)
    for s_start, s_end, _ in CONFIG["STRESS"]:
        ax.axvline(s_start, color=THEME["RED"], lw=0.6, ls="--", alpha=0.4)
    ax.set_ylabel("\u2016S\u2016", color=THEME["TEXT_DIM"], fontsize=8)
    ax.set_title("SIGNATURE NORM", color=THEME["ORANGE"], fontsize=8,
                 fontweight="bold", pad=3)

    ax = axes[1]
    _style_ax(ax)
    ax.fill_between(td, 0, ln, color=THEME["MAGENTA"], alpha=0.2)
    ax.plot(td, ln, color=THEME["MAGENTA"], lw=1.0, alpha=0.85)
    ax.axhline(ln.mean(), color=THEME["TEXT_DIM"], lw=0.6, ls=":", alpha=0.4)
    for s_start, s_end, _ in CONFIG["STRESS"]:
        ax.axvline(s_start, color=THEME["RED"], lw=0.6, ls="--", alpha=0.4)
    ax.set_ylabel("\u2016L\u2016_F", color=THEME["TEXT_DIM"], fontsize=8)
    ax.set_title("L\u00c9VY AREA", color=THEME["MAGENTA"], fontsize=8,
                 fontweight="bold", pad=3)

    ax = axes[2]
    _style_ax(ax)
    ax.fill_between(td, 0, l1p, color=THEME["CYAN"], alpha=0.55)
    ax.fill_between(td, l1p, l1p + l2p, color=THEME["MAGENTA"], alpha=0.55)
    ax.fill_between(td, l1p + l2p, l1p + l2p + l3p, color=THEME["ORANGE"], alpha=0.55)
    ax.set_ylim(0, 1.02)
    for s_start, s_end, _ in CONFIG["STRESS"]:
        ax.axvline(s_start, color=THEME["RED"], lw=0.6, ls="--", alpha=0.4)
    ax.set_ylabel("Fraction", color=THEME["TEXT_DIM"], fontsize=8)
    ax.set_title("LEVEL POWER", color=THEME["YELLOW"], fontsize=8,
                 fontweight="bold", pad=3)

    ax = axes[3]
    _style_ax(ax)
    ce_safe = np.clip(ce, 1e-16, None)
    ax.semilogy(td, ce_safe, color=THEME["GREEN"], lw=0.9, alpha=0.85)
    spike_mask = ce > 1e-6
    if spike_mask.any():
        si = np.where(spike_mask)[0]
        ax.scatter(td[si], ce_safe[si], s=14, color=THEME["RED"], zorder=10, alpha=0.8)
    ax.set_ylabel("Residual", color=THEME["TEXT_DIM"], fontsize=8)
    ax.set_xlabel("Day", color=THEME["TEXT_DIM"], fontsize=8)
    ax.set_title("CHEN CHECK", color=THEME["GREEN"], fontsize=8,
                 fontweight="bold", pad=3)


def _render_frame(bundle, frame_idx, total_frames):
    phase, progress = _get_phase(frame_idx, total_frames)
    N_t = bundle["N_t"]

    if phase == "REVEAL":
        t_cutoff = _quintic_ease(progress)
        n_reveal = max(1, int(t_cutoff * N_t))
        elev = 8 + (CONFIG["ELEV_DEFAULT"] - 8) * _quintic_ease(progress)
        azim = CONFIG["AZIM_DEFAULT"] + 10 * _quintic_ease(progress)
    elif phase == "HOLD":
        n_reveal = N_t
        elev = CONFIG["ELEV_DEFAULT"] + 3 * np.sin(2 * np.pi * 0.75 * progress * 2)
        azim = CONFIG["AZIM_DEFAULT"] + 10 + 4 * np.sin(2 * np.pi * 0.75 * progress * 2)
    else:
        n_reveal = N_t
        azim = CONFIG["AZIM_DEFAULT"] + 10 + 360 * progress
        elev = CONFIG["ELEV_DEFAULT"] + 20 * np.sin(np.pi * progress * 1.6)

    fig = plt.figure(figsize=CONFIG["FIG_SIZE"], dpi=CONFIG["GIF_DPI"],
                     facecolor=THEME["BG"])
    fig.patch.set_facecolor(THEME["BG"])

    gs = GridSpec(4, 2, width_ratios=[2.2, 1],
                  left=0.05, right=0.97, top=0.87, bottom=0.07,
                  hspace=0.42, wspace=0.10)

    ax_3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_r = [fig.add_subplot(gs[i, 1]) for i in range(4)]

    _draw_3d_frame(ax_3d, bundle, n_reveal, elev, azim)
    _draw_r_panels(ax_r, bundle, n_reveal)
    _draw_title_block(fig, bundle)

    day_str = str(bundle["time_days"][min(n_reveal - 1, N_t - 1)])
    sn_val = bundle["sig_norm"][min(n_reveal - 1, N_t - 1)]
    ln_val = bundle["levy_norm"][min(n_reveal - 1, N_t - 1)]
    fig.text(0.05, 0.012,
             f"Day {day_str}  |  \u2016S\u2016={sn_val:.2f}  |  "
             f"\u2016L\u2016={ln_val:.2f}  |  {phase}",
             fontsize=8, color=THEME["YELLOW"], fontfamily=THEME["FONT"], alpha=0.7)

    bar_y = 0.003
    bar_h = 0.005
    fig.patches.append(Rectangle((0.05, bar_y), 0.90, bar_h,
                                  transform=fig.transFigure,
                                  facecolor="#1a1a1a", edgecolor="none", zorder=50))
    fill_w = 0.90 * (frame_idx + 1) / total_frames
    fig.patches.append(Rectangle((0.05, bar_y), fill_w, bar_h,
                                  transform=fig.transFigure,
                                  facecolor="#9932cc", edgecolor="none", zorder=51))
    phase_marks = {"REVEAL": 45, "HOLD": 65, "ORBIT": 120}
    for pname, pend in phase_marks.items():
        px = 0.05 + 0.90 * pend / total_frames
        fig.text(px, bar_y + bar_h + 0.003, pname, fontsize=5.5,
                 color=THEME["TEXT_DIM"], alpha=0.5, fontfamily=THEME["FONT"])

    # Bypass savefig entirely — grab raw pixels from the Agg canvas
    img = _grab_rgb(fig)
    plt.close(fig)
    return img


def render_animation(bundle, config=CONFIG):
    import os
    os.makedirs(config["OUT_DIR"], exist_ok=True)

    n_frames = config["GIF_FRAMES"]
    frames = []
    print(f"[ANIM] Rendering {n_frames} frames at {config['GIF_DPI']} DPI ...")

    for f in range(n_frames):
        phase, _ = _get_phase(f, n_frames)
        img = _render_frame(bundle, f, n_frames)
        frames.append(img)
        if (f + 1) % 10 == 0 or f == 0:
            print(f"  frame {f + 1:3d}/{n_frames}  [{phase}]")

    out = config["ANIM_GIF"]
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=1000 // config["GIF_FPS"], loop=0,
                   optimize=False)
    print(f"[ANIM] GIF saved \u2192 {out}")