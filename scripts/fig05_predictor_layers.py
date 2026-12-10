# -*- coding: utf-8 -*-
"""
FIGURE 5 — INTEGRATED 13 GEOTHERMAL PREDICTOR LAYERS (v5, viridis, Times New Roman)

One composite figure with panels (a)-(m).

Exports:
1. PNG — 600 dpi
2. TIFF — 600 dpi
3. PDF — vector format

IMPORTANT:
The ML_Data seismicity raster is selected explicitly to avoid
the duplicate-file error.
"""

import os
import gc
import logging
import warnings

import numpy as np
import pandas as pd
import rasterio

import matplotlib.pyplot as plt

from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

from matplotlib.colors import (
    LinearSegmentedColormap,
    Normalize,
    TwoSlopeNorm,
    PowerNorm,
    LightSource
)

from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.figure import Figure
import matplotlib.patheffects as pe

from scipy.ndimage import gaussian_filter


warnings.filterwarnings("ignore")
logging.getLogger("matplotlib").setLevel(logging.ERROR)


# ============================================================================
# 1. PROJECT DIRECTORIES
# ============================================================================

BASE = os.environ.get("EARS_BASE", ".")

DSD = os.path.join(BASE, "Data_sources")
ML = os.path.join(BASE, "ML_Data")

OUT = os.path.join(BASE, "Final_Lineament_Products")

os.makedirs(OUT, exist_ok=True)


# ============================================================================
# 2. EXPLICIT SEISMICITY RASTER SELECTION — FIXED
# ============================================================================

# Prefer the model-ready raster in ML_Data.
# This avoids the ambiguity between Data_sources and ML_Data.

SEIS_RASTER_PATH = os.path.join(
    ML,
    "EARS_Seismicity_Density.tif"
)

# If the ML_Data version is absent, use the Data_sources version.
if not os.path.isfile(SEIS_RASTER_PATH):

    alternative = os.path.join(
        DSD,
        "EARS_Seismicity_Density.tif"
    )

    if os.path.isfile(alternative):

        SEIS_RASTER_PATH = alternative

    else:

        SEIS_RASTER_PATH = None


if SEIS_RASTER_PATH is not None:

    print("\nSelected seismicity-density raster:")
    print(SEIS_RASTER_PATH)

    ml_copy = os.path.join(
        ML,
        "EARS_Seismicity_Density.tif"
    )

    dsd_copy = os.path.join(
        DSD,
        "EARS_Seismicity_Density.tif"
    )

    if os.path.isfile(ml_copy) and os.path.isfile(dsd_copy):

        print(
            "Both copies exist. Using ML_Data version "
            "as the model-ready predictor."
        )

else:

    print(
        "\nNo existing seismicity raster found. "
        "Density will be calculated from the earthquake CSV."
    )


# ============================================================================
# 3. COMMON GEOGRAPHIC GRID
# ============================================================================

WEST = 30.0
EAST = 45.0

SOUTH = -5.0
NORTH = 15.0

WIDTH = 300
HEIGHT = 400

TARGET_SHAPE = (HEIGHT, WIDTH)

TARGET_CRS = "EPSG:4326"

EXTENT = [WEST, EAST, SOUTH, NORTH]

TARGET_TRANSFORM = from_bounds(
    WEST,
    SOUTH,
    EAST,
    NORTH,
    WIDTH,
    HEIGHT
)


# ============================================================================
# 4. FIGURE SETTINGS
# ============================================================================

DPI = 600              # export resolution; use 300 if memory is still short
PREVIEW_WIDTH_PX = 1500 # on-screen preview only
COLOR_STYLE = "viridis" # "viridis", "rgb" or "scientific"

# Final print size (inches): fonts appear at the sizes set below.
FIG_W, FIG_H = 7.5, 9.25

SHOW_SYMBOLS = True
SHOW_RIFT_LINES = True
SHOW_REGION_LABELS = True
SHOW_HILLSHADE = True

SEIS_SIGMA_KM = 30.0

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",      # Times-style superscripts in units
    "font.size": 7,
    "mathtext.default": "regular",
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})


# ============================================================================
# 5. INPUT RASTER FILES — 12 DIRECT RASTERS
# ============================================================================

RASTER_FILES = {

    "surf_lineament":
        "EARS_Lineament_Dens_Surf.tif",

    "sub_lineament":
        "EARS_Lineament_Dens_Grav.tif",

    "elevation":
        "EARS_Elevation_TB_m.tif",

    "slope":
        "EARS_Slope_Mean_deg.tif",

    "res_bouguer":
        "EARS_Bouguer_Residual_mGal.tif",

    "magnetic":
        "EARS_Magnetic_Anomaly_Final.tif",

    "moho":
        "EARS_Moho_Depth_km.tif",

    "curie":
        "EARS_Curie_Point_Depth_km.tif",

    "gradient":
        "EARS_Geothermal_Gradient_Ckm.tif",

    "volcano_distance":
        "EARS_Dist_to_Volcanoes_km.tif",

    "earthquake_distance":
        "EARS_Dist_to_Quakes_km.tif",

    "heat_flow":
        "EARS_HeatFlow_Interpolated_mWm2.tif"

}


CSV_FILES = {

    "sites":
        os.path.join(ML, "EARS_geothermal_sites.csv"),

    "volcanoes":
        os.path.join(DSD, "EARS_holocene_volcanoes.csv"),

    "earthquakes":
        os.path.join(DSD, "EARS_quakes_shallow.csv")

}


# ============================================================================
# 6. RASTER LOADING FUNCTIONS
# ============================================================================

def find_raster(filename):

    for folder in [ML, DSD, OUT]:

        path = os.path.join(folder, filename)

        if os.path.isfile(path):

            return path

    raise FileNotFoundError(
        f"Raster not found: {filename}"
    )


def clean_nodata(arr, nodata=None):

    arr = np.asarray(
        arr,
        dtype="float32"
    )

    arr[~np.isfinite(arr)] = np.nan

    if nodata is not None:

        if np.isfinite(nodata):

            arr[arr == nodata] = np.nan

    arr[arr <= -9998] = np.nan

    return arr


def load_raster(path, name):

    with rasterio.open(path) as src:

        arr = clean_nodata(
            src.read(1),
            src.nodata
        )

        # Already on the common display grid.
        if (

            arr.shape == TARGET_SHAPE

            and src.crs is not None

            and src.crs.to_string().upper()
            in ["EPSG:4326", "OGC:CRS84"]

            and np.allclose(
                tuple(src.transform)[:6],
                tuple(TARGET_TRANSFORM)[:6],
                atol=1e-8
            )

        ):

            return arr

        # If the raster has no CRS, accept only the
        # established 400 x 300 common-grid rasters.
        if src.crs is None:

            if arr.shape == TARGET_SHAPE:

                print(
                    f"WARNING: {name} has no CRS metadata. "
                    "Assuming the established WGS84 grid."
                )

                return arr

            raise ValueError(
                f"{name} has no CRS and cannot be reprojected."
            )

        dst = np.full(
            TARGET_SHAPE,
            np.nan,
            dtype="float32"
        )

        reproject(

            source=arr,

            destination=dst,

            src_transform=src.transform,
            src_crs=src.crs,

            dst_transform=TARGET_TRANSFORM,
            dst_crs=TARGET_CRS,

            src_nodata=np.nan,
            dst_nodata=np.nan,

            resampling=Resampling.bilinear

        )

        return dst


# ============================================================================
# 7. LOAD THE 12 RASTER PREDICTORS
# ============================================================================

print("\nLoading predictor rasters...\n")

rasters = {}

for key, filename in RASTER_FILES.items():

    path = find_raster(filename)

    rasters[key] = load_raster(
        path,
        key
    )

    print(
        f"Loaded {key:22s} "
        f"{filename:42s} "
        f"{rasters[key].shape}"
    )


# ============================================================================
# 8. LOAD GEOTHERMAL SITES, VOLCANOES AND EARTHQUAKES
# ============================================================================

def load_points(path, required=False):

    if not os.path.isfile(path):

        if required:

            raise FileNotFoundError(path)

        print("Optional point file not found:", path)

        return pd.DataFrame(
            columns=["lon", "lat"]
        )

    df = pd.read_csv(path)

    lon_col = next(
        (c for c in df.columns if "lon" in c.lower()),
        None
    )

    lat_col = next(
        (c for c in df.columns if "lat" in c.lower()),
        None
    )

    if lon_col is None or lat_col is None:

        raise ValueError(
            f"Longitude/latitude columns not found in {path}"
        )

    out = pd.DataFrame({

        "lon": pd.to_numeric(
            df[lon_col],
            errors="coerce"
        ),

        "lat": pd.to_numeric(
            df[lat_col],
            errors="coerce"
        )

    }).dropna()

    out = out[

        out.lon.between(WEST, EAST)

        & out.lat.between(SOUTH, NORTH)

    ]

    return out


sites = load_points(
    CSV_FILES["sites"],
    required=SHOW_SYMBOLS
)

volcanoes = load_points(
    CSV_FILES["volcanoes"]
)

earthquakes = load_points(
    CSV_FILES["earthquakes"]
)


# ============================================================================
# 9. SEISMICITY DENSITY — LOAD EXISTING ML RASTER
# ============================================================================

if SEIS_RASTER_PATH is not None:

    rasters["seismicity_density"] = load_raster(
        SEIS_RASTER_PATH,
        "seismicity_density"
    )

    print(
        "\nLoaded existing seismicity-density raster:",
        rasters["seismicity_density"].shape
    )

else:

    if earthquakes.empty:

        raise RuntimeError(
            "Neither seismicity raster nor earthquake CSV is available."
        )

    print(
        "\nCalculating seismicity density from earthquake locations..."
    )

    grid = np.zeros(
        TARGET_SHAPE,
        dtype="float32"
    )

    pixel_km = (
        (NORTH - SOUTH) / HEIGHT * 111.32
    )

    sigma_pixels = max(
        1,
        int(round(SEIS_SIGMA_KM / pixel_km))
    )

    rows = (
        (NORTH - earthquakes.lat.values)
        / ((NORTH - SOUTH) / HEIGHT)
    ).astype(int)

    cols = (
        (earthquakes.lon.values - WEST)
        / ((EAST - WEST) / WIDTH)
    ).astype(int)

    rows = np.clip(
        rows,
        0,
        HEIGHT - 1
    )

    cols = np.clip(
        cols,
        0,
        WIDTH - 1
    )

    np.add.at(
        grid,
        (rows, cols),
        1.0
    )

    rasters["seismicity_density"] = (
        gaussian_filter(
            grid,
            sigma=sigma_pixels
        ) / (pixel_km ** 2)
    )

    print(
        "Calculated density using sigma =",
        SEIS_SIGMA_KM,
        "km"
    )

    print(
        "WARNING: this calculated version must be checked "
        "against the RF training predictor."
    )


# ============================================================================
# 10. RIFT GEOMETRY
# ============================================================================

EAST_RIFT = [

    (42.5, 15),
    (41.7, 12.8),
    (41.2, 11.7),
    (40.2, 10.2),
    (39.2, 8.7),
    (38.4, 7.2),
    (37.4, 5.6),
    (36.8, 4.2),
    (36.4, 2.2),
    (36.2, 0.6),
    (36.1, -0.9),
    (36.2, -2.6),
    (36.4, -4.2),
    (36.6, -5)

]

REDSEA = [

    (41.2, 11.7),
    (40.4, 13.2),
    (39.6, 15)

]

ADEN = [

    (41.6, 11.4),
    (43.2, 11.7),
    (45, 11.2)

]

WEST_RIFT = [

    (31.4, 3.8),
    (30.9, 2.6),
    (30.4, 1.4),
    (30.0, 0.2),
    (29.8, -1.2),
    (30.0, -2.8),
    (30.2, -4.4),
    (30.4, -5)

]

RIFT_LINES = [
    EAST_RIFT,
    REDSEA,
    ADEN,
    WEST_RIFT
]


# ============================================================================
# 11. COLOUR MAPS
# ============================================================================

# Soft hypsometric tints: lowland green -> tan -> brown -> pale summit
HYPSO = LinearSegmentedColormap.from_list(
    "hypso",
    ["#2f6b4f", "#7fa66a", "#d9d3a0", "#c49a62", "#8c6246", "#f2efea"]
)


def trim(name, lo=0.0, hi=1.0):
    """Use only part of a colour map so overlays stay visible."""
    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(
        f"{name}_trim", base(np.linspace(lo, hi, 256))
    )


# ============================================================================
# 12. PANEL DEFINITIONS - 13 PREDICTORS (grouped colour families)
# ============================================================================

def spec(key, title, unit, cmap, low, high, fmt, **extra):
    return dict(key=key, title=title, unit=unit, cmap=cmap,
                low=low, high=high, fmt=fmt, **extra)


PANEL_SPECS = [
    # Structure and terrain
    spec("surf_lineament", "Surface lineaments", "km km$^{-2}$",
         trim("YlGnBu"), 0, 97, "%.2f"),
    spec("sub_lineament", "Subsurface lineaments", "km km$^{-2}$",
         trim("YlGnBu"), 0, 99, "%.2f"),
    spec("elevation", "Elevation", "m",
         HYPSO, 0.5, 99.5, "%.0f", elevation=True),
    spec("slope", "Slope", "degrees",
         trim("YlOrBr"), 0, 98, "%.0f"),
    # Potential fields (diverging, centred on zero)
    spec("res_bouguer", "Residual Bouguer", "mGal",
         "RdBu_r", 0, 98, "%.0f", symmetric=True),
    spec("magnetic", "Magnetic anomaly", "nT",
         "PuOr_r", 0, 98, "%.0f", symmetric=True),
    # Crustal depths
    spec("moho", "Moho depth", "km",
         "cividis", 2, 98, "%.0f"),
    spec("curie", "Curie-point depth", "km",
         "cividis", 2, 98, "%.0f"),
    # Thermal
    spec("gradient", "Geothermal gradient", "\u00b0C km$^{-1}$",
         "inferno", 2, 98, "%.0f"),
    # Volcanic and seismic
    spec("volcano_distance", "Distance to volcanoes", "km",
         trim("YlGnBu_r"), 0, 98, "%.0f"),
    spec("earthquake_distance", "Distance to earthquakes", "km",
         trim("YlGnBu_r"), 0, 98, "%.0f"),
    spec("seismicity_density", "Seismicity density", "events km$^{-2}$",
         trim("magma_r"), 0, 97, "%.2g", power=0.25),
    spec("heat_flow", "Surface heat flow", "mW m$^{-2}$",
         "inferno", 2, 98, "%.0f"),
]


# Vivid blue-green-yellow-red style
if COLOR_STYLE == "rgb":
    RGB_MAPS = {
        "surf_lineament": "turbo", "sub_lineament": "turbo",
        "slope": "turbo", "res_bouguer": "RdBu_r", "magnetic": "RdBu_r",
        "moho": "turbo_r", "curie": "turbo_r",          # shallow = red
        "gradient": "turbo", "heat_flow": "turbo",      # high = red
        "volcano_distance": "turbo_r",                  # near = red
        "earthquake_distance": "turbo_r",
        "seismicity_density": "turbo",
    }
    for panel in PANEL_SPECS:
        panel["cmap"] = RGB_MAPS.get(panel["key"], panel["cmap"])


# Viridis style (same as the one-row figure)
if COLOR_STYLE == "viridis":
    for panel in PANEL_SPECS:
        key = panel["key"]
        if panel.get("symmetric"):
            panel["cmap"] = "RdBu_r"        # signed anomalies need a zero colour
        elif key in ("volcano_distance", "earthquake_distance"):
            panel["cmap"] = "viridis_r"     # near = yellow
        else:
            panel["cmap"] = "viridis"
        if key == "seismicity_density":
            panel["power"] = 0.20


# ============================================================================
# 13. DISPLAY HELPERS
# ============================================================================

def get_limits(arr, low=2, high=98, symmetric=False):
    values = arr[np.isfinite(arr)]
    if values.size == 0:
        raise ValueError("Raster has no valid values.")
    if symmetric:
        vmax = max(float(np.percentile(np.abs(values), high)), 1e-8)
        return -vmax, vmax
    vmin, vmax = np.percentile(values, [low, high])
    if vmax <= vmin:
        vmax = vmin + 1e-8
    return float(vmin), float(vmax)


def extend_mode(arr, vmin, vmax):
    """Arrow ends on the colour bar show that values were clipped."""
    below = np.nanmin(arr) < vmin
    above = np.nanmax(arr) > vmax
    if below and above:
        return "both"
    return "min" if below else "max" if above else "neither"


def make_elevation_rgb(arr, cmap, norm):
    finite = np.isfinite(arr)
    z = np.where(finite, arr, np.nanmedian(arr[finite]))
    dx = (EAST - WEST) / WIDTH * 111320 * np.cos(np.radians((NORTH + SOUTH) / 2))
    dy = (NORTH - SOUTH) / HEIGHT * 111320
    shade = LightSource(azdeg=315, altdeg=45).hillshade(
        z, vert_exag=5, dx=dx, dy=dy
    )
    rgb = cmap(norm(np.where(finite, arr, 0)))[..., :3]
    rgb = rgb * (0.65 + 0.45 * shade[..., None])
    rgb[~finite] = 1.0
    return np.clip(rgb, 0, 1)


HALO = [pe.withStroke(linewidth=2.0, foreground="white")]

REGION_LABELS = [
    (42.4, 13.4, "Afar", 0),
    (39.7, 8.0, "MER", 58),
    (37.7, 1.0, "Kenya Rift", 85),
    (31.7, 1.2, "Albertine", 72),
]


def add_overlays(ax, key):
    if SHOW_RIFT_LINES:
        for line in RIFT_LINES:
            x, y = zip(*line)
            ax.plot(x, y, color="red", lw=0.8, alpha=0.85, zorder=7)

    # Region names appear once (elevation panel) to avoid clutter
    if SHOW_REGION_LABELS and key == "elevation":
        for x, y, text, angle in REGION_LABELS:
            ax.text(x, y, text, rotation=angle, fontsize=6, fontweight="bold",
                    ha="center", va="center", zorder=11, color="darkred",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.4))

    if not SHOW_SYMBOLS:
        return

    if key == "volcano_distance":
        ax.scatter(volcanoes.lon, volcanoes.lat, marker="^", s=5,
                   c="red", edgecolors="black", linewidths=0.3, zorder=9)

    if key in ("earthquake_distance", "seismicity_density"):
        ax.scatter(earthquakes.lon, earthquakes.lat, marker="o", s=0.5,
                   c="red", alpha=0.6, edgecolors="black", linewidths=0.1, zorder=8)

    ax.scatter(sites.lon, sites.lat, marker="*", s=14, c="#ffe100",
               edgecolors="black", linewidths=0.35, zorder=10)


def lon_format(x, pos):
    return f"{x:.0f}\u00b0E"


def lat_format(y, pos):
    if y == 0:
        return "0\u00b0"
    return f"{abs(y):.0f}\u00b0{'N' if y > 0 else 'S'}"


# ============================================================================
# 14. LAYOUT AND PLOTTING (positions in inches)
# ============================================================================

LEFT, TOP = 0.40, 0.50
CELL_W, CELL_H = 1.76, 2.26
MAP_W = 1.28
MAP_H = MAP_W * (NORTH - SOUTH) / (EAST - WEST)

plt.close("all")   # free figures left over from earlier runs
fig = Figure(figsize=(FIG_W, FIG_H), facecolor="white")


def add_ax(x, y_top, w, h):
    return fig.add_axes([x / FIG_W, 1 - (y_top + h) / FIG_H,
                         w / FIG_W, h / FIG_H])


fig.text(0.5, 1 - 0.16 / FIG_H,
         "Geological, geophysical, thermal and volcanic\u2013seismic predictor layers",
         ha="center", va="center", fontsize=10.5, fontweight="bold")

for idx, s in enumerate(PANEL_SPECS):

    row, col = divmod(idx, 4)
    x0 = LEFT + col * CELL_W
    y0 = TOP + row * CELL_H

    ax = add_ax(x0, y0, MAP_W, MAP_H)
    ax.set_facecolor("#e6e6e6")          # no-data areas

    arr = rasters[s["key"]]
    vmin, vmax = get_limits(arr, s["low"], s["high"], s.get("symmetric", False))
    cmap = plt.get_cmap(s["cmap"])

    if s.get("symmetric") and vmin < 0 < vmax:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    elif s.get("power") is not None:
        norm = PowerNorm(gamma=s["power"], vmin=max(0, vmin), vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)

    if s.get("elevation") and SHOW_HILLSHADE:
        ax.imshow(make_elevation_rgb(arr, cmap, norm), extent=EXTENT,
                  origin="upper", interpolation="nearest")
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    else:
        mappable = ax.imshow(arr, extent=EXTENT, origin="upper",
                             cmap=cmap, norm=norm, interpolation="nearest")

    add_overlays(ax, s["key"])

    ax.set_xlim(WEST, EAST)
    ax.set_ylim(SOUTH, NORTH)
    ax.set_aspect("equal")
    ax.set_xticks([35, 40])
    ax.set_yticks(np.arange(-5, 16, 5))
    ax.xaxis.set_major_formatter(FuncFormatter(lon_format))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_format))
    ax.tick_params(direction="out", labelsize=6, length=2, width=0.5, pad=1,
                   labelleft=(col == 0))

    ax.set_title(f"({chr(97 + idx)}) {s['title']}", fontsize=7.4,
                 fontweight="bold", loc="left", pad=4)

    cax = add_ax(x0 + MAP_W + 0.06, y0 + 0.17, 0.075, MAP_H - 0.17)
    cb = fig.colorbar(mappable, cax=cax, extend=extend_mode(arr, vmin, vmax),
                      extendfrac=0.04)

    if s.get("power") is not None:
        # evenly spaced along the non-linear bar
        ticks = norm.inverse(np.array([0, 0.4, 0.6, 0.8, 1.0]))
        cb.set_ticks(np.asarray(ticks, dtype=float))
    else:
        cb.locator = MaxNLocator(nbins=5)
        cb.update_ticks()
    cb.minorticks_off()
    cb.ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, pos, fmt=s["fmt"]: (fmt % v).replace("-", "\u2212")))
    cb.ax.tick_params(labelsize=6, length=1.8, width=0.4, pad=1)
    cb.outline.set_linewidth(0.4)

    fig.text((x0 + MAP_W + 0.02) / FIG_W, 1 - (y0 + 0.07) / FIG_H, s["unit"],
             ha="left", va="center", fontsize=6)


# ============================================================================
# 15. COMPACT LEGEND (no explanatory text)
# ============================================================================

def marker(m, face, edge, size, label):
    return Line2D([], [], ls="none", marker=m, markerfacecolor=face,
                  markeredgecolor=edge, markeredgewidth=0.5,
                  markersize=size, label=label)


handles = [
    marker("*", "#ffe100", "black", 11, "Documented geothermal sites"),
    marker("^", "red", "black", 7, "Holocene volcanoes (j)"),
    marker("o", "red", "black", 4, "Shallow earthquakes (k, l)"),
    Line2D([], [], color="red", lw=1.2, label="Simplified rift traces"),
]

legend_ax = add_ax(LEFT + CELL_W, TOP + 3 * CELL_H, 3 * CELL_W - 0.4, MAP_H)
legend_ax.set_axis_off()
legend_ax.legend(handles=handles, loc="center", frameon=True, fancybox=False,
                 edgecolor="#bbbbbb", fontsize=8.5, labelspacing=1.1,
                 borderpad=1.2, title="Map symbols",
                 title_fontproperties={"weight": "bold", "size": 9})


# ============================================================================
# 16. EXPORT PNG, TIFF AND PDF
# ============================================================================

paths = {
    ext: os.path.join(OUT, f"Fig5_Integrated_13_Predictors_v5.{ext}")
    for ext in ("png", "tif", "pdf")
}

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

print("\nSaving PNG...", flush=True)
fig.savefig(paths["png"], dpi=DPI)

print("Saving PDF...", flush=True)
fig.savefig(paths["pdf"], dpi=300)   # text and lines stay vector; 600 here uses far more memory

fig.clear()
del fig
gc.collect()

# TIFF and preview are made from the PNG, so the figure is not drawn again
print("Saving TIFF...", flush=True)
with Image.open(paths["png"]) as im:
    rgb = im.convert("RGB")
rgb.save(paths["tif"], dpi=(DPI, DPI))
rgb.thumbnail((PREVIEW_WIDTH_PX, PREVIEW_WIDTH_PX * 2))

print("\nSeismicity raster used:", SEIS_RASTER_PATH)
print("\nOutput files:")
for p in paths.values():
    print(p)

try:
    from IPython.display import display
    display(rgb)          # low-resolution preview
except ImportError:
    pass
