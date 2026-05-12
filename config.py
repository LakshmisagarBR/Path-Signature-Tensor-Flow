"""
Configuration module — theme, colormaps, and all project parameters.
"""

from matplotlib.colors import LinearSegmentedColormap

THEME = {
    "BG":           "#000000",
    "PANEL_BG":     "#0a0a0a",
    "GRID":         "#1a1a1a",
    "SPINE":        "#333333",
    "TEXT":         "#ffffff",
    "TEXT_DIM":     "#aaaaaa",
    "ORANGE":       "#ff9500",
    "ORANGE_HOT":   "#ff6b00",
    "CYAN":         "#00f2ff",
    "YELLOW":       "#ffd400",
    "GREEN":        "#00ff41",
    "RED":          "#ff3050",
    "MAGENTA":      "#ff1493",
    "PINK":         "#ff2a9e",
    "BLUE":         "#00bfff",
    "FONT":         "Arial",
    "WATERMARK":    "@Laksh",
}

CMAP_SIGNATURE = LinearSegmentedColormap.from_list("signature_tensor", [
    "#000000",
    "#0a0020",
    "#1a0060",
    "#0030aa",
    "#00f2ff",
    "#4a0080",
    "#ff1493",
    "#ff6b00",
    "#ff9500",
    "#ffffff",
], N=512)

CMAP_LEVY = LinearSegmentedColormap.from_list("levy_area", [
    "#00f2ff",
    "#003344",
    "#000000",
    "#3a0000",
    "#ff9500",
], N=256)

CONFIG = {
    "T_DAYS":      504,
    "SEED":        42,
    "N_ASSETS":    30,
    "N_PC":        5,
    "SIG_DEPTH":   3,
    "WINDOW":      40,
    "STEP":        4,
    "SUBSAMPLE":   70,
    "GRID_N":      156,
    "OUT_DIR":     "outputs",
    "STATIC_PNG":  "outputs/signature_tensor_flow.png",
    "ANIM_GIF":    "outputs/signature_animation.gif",
    "DPI":         100,
    "FIG_SIZE":    (19.2, 10.8),
    "GIF_DPI":     80,
    "GIF_FPS":     10,
    "GIF_FRAMES":  120,
    "ELEV_DEFAULT": 28,
    "AZIM_DEFAULT": -55,
    "BOX_ASPECT":  [2.2, 1.8, 0.85],
    "STRESS":      [(80, 110, 2.5), (210, 270, 4.2), (380, 420, 5.8)],
    "GARCH":       {"omega": 2e-6, "alpha": 0.05, "beta": 0.93},
    "BORDER_SCRUB": 8,
}