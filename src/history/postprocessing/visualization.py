"""
Contains functions to generate post-processing Visualization
"""

import math
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Generator, Iterable, Literal, Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from rasterio.enums import Resampling
from rasterio.windows import Window
from tqdm import tqdm

from history.postprocessing.io import parse_filename
from history.utils import is_output_up_to_date, skip_overwrite, write_file

logger = logging.getLogger(__name__)

#######################################################################################################################
##                                                  MOSAIC VISUALIZATION
#######################################################################################################################


def generate_dems_mosaic(
    dem_files_dict: dict[str, list[str | Path]],
    output_path: str | Path,
    vmin: float,
    vmax: float,
    title: str = "",
    overwrite: bool = False,
    *,
    quicklooks_dir: str | Path,
    max_workers: int | None = None,
) -> None:
    """
    Generate a mosaic figure composed of multiple DEM images.

    This function creates a multi-panel visualization where each subplot displays
    a DEM (Digital Elevation Model). The DEMs are provided as a dictionary in which
    each key corresponds to a subplot title, and each value is a file path (or list
    of paths) to the DEM data. A global colorbar is added for consistent elevation
    scaling across all panels.

    Parameters
    ----------
    dem_files_dict : dict[str, list[str | Path]]
        A dictionary mapping subplot titles to one or multiple raster file paths
        representing the DEMs to display.
    output_path : str | Path
        Path where the generated mosaic figure will be saved. The parent
        directories must already exist or be creatable.
    vmin : float
        Minimum elevation value used to normalize the DEM color scaling.
    vmax : float
        Maximum elevation value used to normalize the DEM color scaling.
    title : str, optional
        A global title displayed above the entire mosaic figure. Default is an
        empty string.
    overwrite : bool, optional
        Set to True to force overwriting existing output. Default is False.
    quicklooks_dir : str | Path
        Directory caching the downsampled rasters (see :func:`_read_quicklook`).
    max_workers : int | None, optional
        Number of threads generating the missing quicklooks. Defaults to the ThreadPoolExecutor default.

    Returns
    -------
    None
        The function saves the generated figure to ``output_path`` and does not
        return any value.
    """
    if skip_overwrite(list(dem_files_dict.values()), _mosaic_output_paths(len(dem_files_dict), output_path), overwrite):
        return

    _build_quicklooks(dem_files_dict.values(), quicklooks_dir, max_workers=max_workers)

    for fig, axes, page in _mosaic_pages(dem_files_dict.items(), output_path, title):
        for ax, (subtitle, file) in zip(axes, page):
            dem = _read_quicklook(file, quicklooks_dir)

            ax.imshow(dem, cmap="terrain", vmin=vmin, vmax=vmax)
            ax.set_title(subtitle)

        # add the global color bar
        cbar = fig.colorbar(
            ScalarMappable(cmap="terrain", norm=plt.Normalize(vmin=vmin, vmax=vmax)),
            ax=axes,
            orientation="vertical",
        )
        cbar.set_label("Altitude (m)")


def generate_ddems_mosaic(
    ddem_files_dict: dict[str, list[str | Path]],
    output_path: str | Path,
    vmin: float = -10,
    vmax: float = 10,
    title: str = "",
    overwrite: bool = False,
    *,
    quicklooks_dir: str | Path,
    max_workers: int | None = None,
) -> None:
    """
    Generate a mosaic of dDEM (differential DEM) rasters and save it as an image.

    This function creates a multi-panel figure where each subplot displays one
    dDEM raster provided in the input dictionary. Values are clipped to the
    specified range before visualization, and all panels share a common
    colorbar using the *coolwarm* colormap. The output mosaic is written to
    the path indicated by `output_path`.

    Parameters
    ----------
    ddem_files_dict : dict[str, list[str | Path]]
        A dictionary mapping subplot titles to one or more raster file paths
        representing the dDEM to display.
    output_path : str | Path
        Path where the final mosaic figure will be saved.
    vmin : float, optional
        Minimum value for clipping and colormap normalization. Default is -10.
    vmax : float, optional
        Maximum value for clipping and colormap normalization. Default is 10.
    title : str, optional
        Global title for the mosaic figure. Default is an empty string.
    overwrite : bool, optional
        Set to True to force overwriting existing output. Default is False.
    quicklooks_dir : str | Path
        Directory caching the downsampled rasters (see :func:`_read_quicklook`).
    max_workers : int | None, optional
        Number of threads generating the missing quicklooks. Defaults to the ThreadPoolExecutor default.

    Returns
    -------
    None
        The function saves the generated mosaic to `output_path` and does not
        return any value.
    """
    if skip_overwrite(list(ddem_files_dict.values()), _mosaic_output_paths(len(ddem_files_dict), output_path), overwrite):
        return

    _build_quicklooks(ddem_files_dict.values(), quicklooks_dir, max_workers=max_workers)

    for fig, axes, page in _mosaic_pages(ddem_files_dict.items(), output_path, title):
        for ax, (subtitle, file) in zip(axes, page):
            try:
                dem = _read_quicklook(file, quicklooks_dir)
                dem = np.clip(dem, vmin, vmax)

                ax.imshow(dem, cmap="coolwarm", vmin=vmin, vmax=vmax)
                ax.set_title(subtitle)
            except Exception as e:
                logger.error(f"Issue plotting file {file}: {e}")
                continue

        # add the global color bar
        cbar = fig.colorbar(
            ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=vmin, vmax=vmax)),
            ax=axes,
            orientation="vertical",
        )
        cbar.set_label("Altitude difference: DEM - ref (m)")


def generate_slopes_mosaic(
    dem_files_dict: dict[str, list[str | Path]],
    output_path: str | Path,
    vmin: float = 0,
    vmax: float = 40,
    title: str = "",
    overwrite: bool = False,
    *,
    quicklooks_dir: str | Path,
    max_workers: int | None = None,
) -> None:
    """
    Generate a mosaic of slope maps derived from elevation rasters.

    This function computes slope (in degrees) for each raster provided in the
    input dictionary and arranges the resulting maps into a multi-panel mosaic.
    Slopes are calculated using the gradient of the DEM, converted to degrees,
    clipped to the specified range, and visualized using the *terrain* colormap.
    All panels share a global vertical colorbar, and the final mosaic is saved
    to the specified output path.

    Parameters
    ----------
    dem_files_dict : dict[str, list[str | Path]]
        A dictionary mapping subplot titles to one or more elevation raster files
        from which slopes will be computed.
    output_path : str | Path
        Path where the final slope mosaic figure will be saved.
    vmin : float, optional
        Minimum value for clipping and colormap normalization. Default is 0.
    vmax : float, optional
        Maximum value for clipping and colormap normalization. Default is 15.
    title : str, optional
        Global title for the mosaic figure. Default is an empty string.
    overwrite : bool, optional
        Set to True to force overwriting existing output. Default is False.
    quicklooks_dir : str | Path
        Directory caching the downsampled rasters (see :func:`_read_quicklook`).
    max_workers : int | None, optional
        Number of threads generating the missing quicklooks. Defaults to the ThreadPoolExecutor default.

    Returns
    -------
    None
        The function saves the generated mosaic to `output_path` and does not
        return any value.
    """
    if skip_overwrite(list(dem_files_dict.values()), _mosaic_output_paths(len(dem_files_dict), output_path), overwrite):
        return

    _build_quicklooks(dem_files_dict.values(), quicklooks_dir, "slope", max_workers=max_workers)

    for fig, axes, page in _mosaic_pages(dem_files_dict.items(), output_path, title):
        for ax, (subtitle, file) in zip(axes, page):
            slope_dem = np.clip(_read_quicklook(file, quicklooks_dir, "slope"), vmin, vmax)

            ax.imshow(slope_dem, cmap="terrain", vmin=vmin, vmax=vmax)
            ax.axis("off")
            ax.set_title(subtitle)

        # add the global color bar
        cbar = fig.colorbar(
            ScalarMappable(cmap="terrain", norm=plt.Normalize(vmin=vmin, vmax=vmax)), ax=axes, orientation="vertical"
        )
        cbar.set_label("Slope (Degree)")



def generate_hillshades_mosaic(
    dem_files_dict: dict[str, list[str | Path]],
    output_path: str | Path,
    vmin: float = 0,
    vmax: float = 1,
    title: str = "",
    overwrite: bool = False,
    *,
    quicklooks_dir: str | Path,
    max_workers: int | None = None,
) -> None:
    """
    Generate a mosaic of hillshade visualizations from elevation rasters.

    This function computes hillshades for each raster provided in the input
    dictionary and arranges the resulting shaded-relief images into a multi-panel
    mosaic. Hillshades are generated using a fixed illumination geometry
    (azimuth 315°, altitude 45°), clipped based on the 99th percentile to
    enhance contrast, and displayed using a grayscale colormap. A global
    vertical colorbar is added, and the final figure is saved to the specified
    output path.

    Parameters
    ----------
    dem_files_dict : dict[str, list[str | Path]]
        A dictionary mapping subplot titles to elevation raster file paths
        from which hillshades will be computed.
    output_path : str | Path
        Path where the final mosaic figure will be saved.
    vmin : float, optional
        Minimum value for colormap normalization. Default is 0.
    vmax : float, optional
        Maximum value for colormap normalization. Default is 1.
    title : str, optional
        Global title for the hillshade mosaic. Default is an empty string.
    overwrite : bool, optional
        Set to True to force overwriting existing output. Default is False.
    quicklooks_dir : str | Path
        Directory caching the downsampled rasters (see :func:`_read_quicklook`).
    max_workers : int | None, optional
        Number of threads generating the missing quicklooks. Defaults to the ThreadPoolExecutor default.

    Returns
    -------
    None
        The function saves the generated hillshade mosaic to `output_path`.
    """
    if skip_overwrite(list(dem_files_dict.values()), _mosaic_output_paths(len(dem_files_dict), output_path), overwrite):
        return

    _build_quicklooks(dem_files_dict.values(), quicklooks_dir, "hillshade", max_workers=max_workers)

    for fig, axes, page in _mosaic_pages(dem_files_dict.items(), output_path, title):
        for ax, (subtitle, file) in zip(axes, page):
            hillshade = _read_quicklook(file, quicklooks_dir, "hillshade")

            ax.imshow(hillshade, cmap="gray", vmin=0, vmax=np.nanpercentile(hillshade.filled(np.nan), 99))
            ax.axis("off")
            ax.set_title(subtitle)

        # add the global color bar
        cbar = fig.colorbar(
            ScalarMappable(cmap="gray", norm=plt.Normalize(vmin=vmin, vmax=vmax)),
            ax=axes,
            orientation="vertical",
        )
        cbar.set_label("Hillshade")


def generate_sparse_pointclouds_mosaic(
    diff_files_dict: dict[str, str | Path],
    output_path: str | Path,
    title: str = "",
    overwrite: bool = False,
    vmin: float = -10,
    vmax: float = 10,
) -> None:
    """
    Generate a mosaic of sparse point clouds, each colored by its elevation difference with a
    reference DEM.

    ``diff_files_dict`` maps each code to a point cloud diff file (as produced by
    ``pipeline.generate_sparsecloud_diff``), whose Z values already hold the elevation
    difference with the reference DEM. One subplot is created per point cloud, computed and
    drawn one at a time (rather than precomputing all point clouds' data upfront) to keep
    memory usage low regardless of how many point clouds are in the mosaic.
    """
    if skip_overwrite(list(diff_files_dict.values()), _mosaic_output_paths(len(diff_files_dict), output_path), overwrite):
        return

    # local import: keeps laspy out of this module's top-level imports.
    import laspy

    logger.info(f"Generating mosaic of sparse point clouds with {len(diff_files_dict)} input files...")

    # median of the clouds' bounds (robust to outlying clouds), shared by all subplots
    bounds = []
    for f in diff_files_dict.values():
        with laspy.open(f) as reader:
            h = reader.header
            bounds.append((h.x_min, h.x_max, h.y_min, h.y_max))
    x_min, x_max, y_min, y_max = np.median(bounds, axis=0)

    for fig, axes, page in _mosaic_pages(diff_files_dict.items(), output_path, title):
        for ax, (code, file) in zip(axes, page):
            try:
                las = laspy.read(file)
                x, y, dz = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
                ax.scatter(x, y, c=dz, s=1, cmap="coolwarm", vmin=vmin, vmax=vmax)
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)
                ax.set_aspect("equal")
                ax.set_title(code)
            except Exception as e:
                logger.error(f"Issue plotting point cloud {file}: {e}")
                continue

        # add the global color bar
        cbar = fig.colorbar(
            ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=vmin, vmax=vmax)),
            ax=axes,
            orientation="vertical",
        )
        cbar.set_label("Elevation difference (m)")


def generate_provided_dems_mosaic(
    diff_files_dict: dict[str, Path],
    output_path: Path,
    title: str = "",
    overwrite: bool = False,
    vmin: float = -10,
    vmax: float = 10,
    *,
    quicklooks_dir: str | Path,
) -> None:
    """
    Plot a mosaic of elevation differences between each provided DEM and the reference DEM.

    ``diff_files_dict`` maps each code to a precomputed diff raster (as produced by
    ``pipeline.generate_dem_diff``), so this function only reads and plots them.
    """
    if skip_overwrite([*diff_files_dict.values()], _mosaic_output_paths(len(diff_files_dict), output_path), overwrite):
        return

    logger.info(f"Generating mosaic of provided DEMs with {len(diff_files_dict)} input files...")

    for fig, axes, page in _mosaic_pages(diff_files_dict.items(), output_path, title):
        for ax, (code, file) in zip(axes, page):
            try:
                ddem = _read_quicklook(file, quicklooks_dir)

                ax.imshow(ddem, cmap="coolwarm", vmin=vmin, vmax=vmax, interpolation="bilinear")

                ax.set_aspect("equal")
                ax.set_title(code)
            except Exception as e:
                logger.error(f"Issure plotting provided DEM {file} : {e}")
                continue

        # add the global color bar
        cbar = fig.colorbar(
            ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=vmin, vmax=vmax)),
            ax=axes,
            orientation="vertical",
        )
        cbar.set_label("Elevation difference (m)")


#######################################################################################################################
##                                                  EXTRINSICS VISUALIZATION
#######################################################################################################################


def generate_extrinsics_position_mosaic(
    extrinsics_df: pd.DataFrame,
    initial_extrinsics_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "",
    overwrite: bool = False,
) -> None:
    """
    Generate a mosaic of camera XY positions per submission, relative to each camera's initial position.

    One subplot per submission; each point is a camera plotted at (x_map - initial_x_map,
    y_map - initial_y_map), so the initial (provided) camera position sits at the origin.
    ``extrinsics_df`` and ``initial_extrinsics_df`` are expected to cover a single (site, dataset)
    group; ``initial_extrinsics_df`` is the camera position file provided alongside the raw images
    (e.g. ``camera_model_extrinsics.csv``).
    """
    merged = _merge_extrinsics_with_initial(extrinsics_df, initial_extrinsics_df)
    if merged.empty:
        logger.warning("No extrinsics data could be matched with initial positions -> skipping plot.")
        return

    codes = sorted(merged["code"].unique())

    if skip_overwrite(None, _mosaic_output_paths(len(codes), output_path), overwrite):
        return

    for fig, axes, page in _mosaic_pages(codes, output_path, title):
        for ax, code in zip(axes, page):
            ax.axis("on")
            group = merged.loc[merged["code"] == code]
            ax.scatter(group["dx"], group["dy"], s=15, alpha=0.7, edgecolor="black", linewidth=0.3)
            ax.axhline(0, color="grey", linewidth=0.8)
            ax.axvline(0, color="grey", linewidth=0.8)
            ax.set_box_aspect(1)
            ax.set_title(code, fontsize=9)

        fig.supxlabel("X (m)")
        fig.supylabel("Y (m)")


def generate_extrinsics_z_boxplot(
    extrinsics_df: pd.DataFrame,
    initial_extrinsics_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "",
    overwrite: bool = False,
) -> None:
    """
    Generate a boxplot of per-camera altitude shifts (optimized minus initial Z), one box per submission.

    ``extrinsics_df`` and ``initial_extrinsics_df`` are expected to cover a single (site, dataset)
    group, see :func:`generate_extrinsics_position_mosaic`.
    """
    if skip_overwrite(None, output_path, overwrite):
        return

    merged = _merge_extrinsics_with_initial(extrinsics_df, initial_extrinsics_df)
    if merged.empty:
        logger.warning("No extrinsics data could be matched with initial positions -> skipping plot.")
        return

    codes = sorted(merged["code"].unique())
    data = [merged.loc[merged["code"] == code, "dz"].to_numpy() for code in codes]

    fig = Figure(figsize=(max(6, len(codes) * 0.5), 8))
    ax = fig.add_subplot(1, 1, 1)
    ax.boxplot(data)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticklabels(codes, rotation=90, ha="right")
    ax.set_ylabel("Altitude shift: optimized minus initial (m)")
    fig.suptitle(title, fontsize=16, wrap=True)
    fig.tight_layout()

    with write_file(output_path) as out:
        fig.savefig(out)


def _beeswarm_offsets(values: pd.Series | np.ndarray, spacing: float = 0.06, nbins: int = 20) -> np.ndarray:
    """Compute x-offsets that spread out points sharing similar values, like a beeswarm plot.

    Values are grouped into ``nbins`` equal-width bins; points in the same bin are stacked
    symmetrically around 0, so close values push apart instead of overlapping.
    """
    values = np.asarray(values)
    order = np.argsort(values)
    sorted_values = values[order]

    vmin, vmax = sorted_values.min(), sorted_values.max()
    if vmax == vmin:
        bin_idx = np.zeros(len(values), dtype=int)
    else:
        bin_idx = np.minimum(((sorted_values - vmin) / (vmax - vmin) * nbins).astype(int), nbins - 1)

    offsets = np.empty(len(values))
    for b in np.unique(bin_idx):
        mask = bin_idx == b
        k = mask.sum()
        offsets[mask] = (np.arange(k) - (k - 1) / 2) * spacing

    result = np.empty(len(values))
    result[order] = offsets
    return result


def generate_intrinsics_boxplots(
    intrinsics_df: pd.DataFrame,
    variables: Sequence[tuple[str, str]],
    output_path: str | Path,
    title: str = "",
    overwrite: bool = False,
) -> None:
    """
    Generate one beeswarm scatter plot per intrinsics variable, side by side in a single figure, one point per code.

    Points are jittered horizontally by local density (see :func:`_beeswarm_offsets`) so that
    submissions with close values stay readable instead of overlapping.

    ``intrinsics_df`` is expected to cover a single (site, dataset) group, indexed by submission
    ``code``. ``variables`` is a list of ``(column, ylabel)`` pairs, e.g.
    ``[("focal_length", "Focal length (mm)"), ("pixel_pitch", "Pixel pitch (mm)")]``; each becomes
    its own axis so more variables can be added without changing the plot layout logic.
    """
    if skip_overwrite(None, output_path, overwrite):
        return

    codes = intrinsics_df.index.tolist()
    color_by_code = dict(zip(codes, plt.get_cmap("tab20")(np.linspace(0, 1, len(codes)))))

    fig = Figure(figsize=(2 * len(variables), 8))
    axes = fig.subplots(1, len(variables), squeeze=False)[0]

    for ax, (column, ylabel) in zip(axes, variables):
        values = intrinsics_df[column].dropna()
        if values.empty:
            logger.warning(f"No {column} data found -> skipping subplot.")
            ax.set_axis_off()
            continue
        offsets = _beeswarm_offsets(values.to_numpy())
        for (code, value), offset in zip(values.items(), offsets):
            ax.scatter(
                1 + offset, value, s=40, alpha=0.8, color=color_by_code[code], edgecolor="black", linewidth=0.3, label=code
            )
        margin = max(0.5, np.abs(offsets).max() + 0.1)
        ax.set_xlim(1 - margin, 1 + margin)
        ax.set_xticks([])
        ax.set_ylabel(ylabel)

    handles, labels = {}, []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in handles:
                handles[label] = handle
                labels.append(label)
    fig.legend([handles[label] for label in labels], labels, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.suptitle(title, fontsize=16)
    fig.tight_layout()

    with write_file(output_path) as out:
        fig.savefig(out, bbox_inches="tight")


def generate_principal_point_scatter(
    intrinsics_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "",
    overwrite: bool = False,
) -> None:
    """
    Generate a scatter plot of the principal point spread across submissions, one point per code.

    ``intrinsics_df`` is expected to cover a single (site, dataset) group, indexed by
    submission ``code`` with ``principal_point_x_mm``/``principal_point_y_mm`` columns,
    see :func:`generate_extrinsics_z_boxplot`.
    """
    if skip_overwrite(None, output_path, overwrite):
        return

    points = intrinsics_df[["principal_point_x_mm", "principal_point_y_mm"]].dropna()
    if points.empty:
        logger.warning("No principal point data found -> skipping plot.")
        return

    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(points)))

    fig = Figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    for (code, row), color in zip(points.iterrows(), colors):
        ax.scatter(
            row["principal_point_x_mm"],
            row["principal_point_y_mm"],
            s=40,
            alpha=0.8,
            color=color,
            edgecolor="black",
            linewidth=0.3,
            label=code,
        )

    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("Principal point X (mm)")
    ax.set_ylabel("Principal point Y (mm)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.suptitle(title, fontsize=16)
    fig.tight_layout()

    with write_file(output_path) as out:
        fig.savefig(out)


#######################################################################################################################
##                                                  STATISTICS VISUALIZATION
#######################################################################################################################


def barplot_var(
    global_df: pd.DataFrame, output_path: str | Path, colname: str, title: str = "", overwrite: bool = False
) -> None:
    """
    Generate a grouped bar plot for a specified column in a DataFrame and save it to a file.

    The function groups the data by `site` and `dataset`, sorts values within each group,
    assigns distinct colors per group, and creates a vertical bar plot with proper labels,
    title, and legend. The resulting figure is saved to `output_path`.

    Parameters
    ----------
    global_df : pd.DataFrame
        DataFrame containing the data. Must have columns `site`, `dataset`, and the target `colname`.
    output_path : str | Path
        File path where the generated plot will be saved. Parent directories are created if needed.
    colname : str
        Name of the column in `global_df` to plot as bar heights.
    title : str, optional
        Title for the plot (default is empty).

    Returns
    -------
    None
        Saves the plot to `output_path` without returning a value.

    Notes
    -----
    - Each unique combination of `site` and `dataset` is treated as a separate color group.
    - The x-axis labels correspond to the DataFrame index, rotated for readability.
    """
    file_cols = [c for c in global_df.columns if c == "file" or c.endswith("_file")]
    inputs = pd.concat([global_df[c].dropna() for c in file_cols]).values if file_cols else None
    if skip_overwrite(inputs, output_path, overwrite):
        return

    df = global_df.dropna(subset=[colname]).copy(True)

    # Créer la colonne groupe
    df["group"] = df["site"] + "_" + df["dataset"]

    # Trier par groupe puis point_count
    df_sorted = df.sort_values(["group", colname], ascending=[True, True])

    # Couleurs par groupe
    unique_groups = df_sorted["group"].unique()
    color_map = {g: f"C{i}" for i, g in enumerate(unique_groups)}

    # Plot
    fig = Figure(figsize=(15, 8))
    ax = fig.add_subplot(1, 1, 1)

    bars = []
    labels = []
    x = range(len(df_sorted))

    # iterate on numpy arrays (fast and robust)
    values = df_sorted[colname].to_numpy()
    groups = df_sorted["group"].to_numpy()

    for i, (val, grp) in enumerate(zip(values, groups)):
        bar = ax.bar(i, val, color=color_map[grp])
        # add one legend entry per group (use the Rectangle, not the BarContainer)
        if grp not in labels:
            bars.append(bar[0])
            labels.append(grp)

    # Mise en forme
    ax.set_xticks(x)
    ax.set_xticklabels(df_sorted.index, rotation=90, ha="right")
    ax.set_ylabel(colname)
    ax.set_title(title)
    ax.legend(bars, labels, title="Groupes")

    fig.tight_layout()
    with write_file(output_path) as out:
        fig.savefig(out)


def generate_plot_coreg_shifts(
    df: pd.DataFrame, output_path: str | Path, title: str = "", overwrite: bool = False, inputs=None
) -> None:
    """
    Generate a bar plot of coregistration shifts (X, Y, Z) from a DataFrame and save it to a file.

    The function drops rows with missing shift values, sorts them by the mean absolute shift,
    and creates a vertical bar plot with values labeled on top of each bar. The resulting
    figure is saved to `output_path`.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the columns "coreg_shift_x", "coreg_shift_y", and "coreg_shift_z".
    output_path : str | Path
        File path where the generated plot will be saved. Parent directories are created if needed.
    title : str, optional
        Title of the plot (default is empty).

    Returns
    -------
    None
        Saves the plot to `output_path` without returning a value.

    Notes
    -----
    - Rows with NaN values in any of the shift columns are ignored.
    - Shifts are displayed in meters with labels above each bar.
    """
    if skip_overwrite(inputs, output_path, overwrite):
        return

    colnames = ["coreg_shift_x", "coreg_shift_y", "coreg_shift_z"]
    dropped_df = (
        df.dropna(subset=colnames)
        .assign(mean_abs_shift=df[colnames].abs().mean(axis=1))
        .sort_values(by="mean_abs_shift")
        .drop(columns="mean_abs_shift")
    )
    if len(dropped_df) == 0:
        return

    fig = Figure(figsize=(15, 10))
    ax = fig.add_subplot(1, 1, 1)
    dropped_df[colnames].plot(kind="bar", ax=ax)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", label_type="edge", padding=3)
    ax.set_ylabel("Coregistration shifts (meters)")

    fig.suptitle(title, fontsize=16)
    fig.tight_layout()

    with write_file(output_path) as out:
        fig.savefig(out)


def generate_plot_nmad_before_vs_after(
    df: pd.DataFrame, output_path: str | Path, title: str = "", overwrite: bool = False
) -> None:
    """
    Generate a bar plot comparing NMAD values before and after DEM coregistration.

    The function filters rows with valid 'ddem_before_nmad' and 'ddem_after_nmad' values,
    sorts them by the after-coregistration NMAD, and plots both sets of values side by side.
    Bars are annotated with their numeric values. The figure is saved to `output_path`.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the columns 'ddem_before_nmad' and 'ddem_after_nmad'.
    output_path : str | Path
        Path where the generated plot will be saved. Parent directories are created if needed.
    title : str, optional
        Title of the plot (default is an empty string).

    Returns
    -------
    None
        The plot is saved to the specified path without returning a value.
    """
    file_cols = [c for c in ("ddem_before_file", "ddem_after_file") if c in df.columns]
    inputs = pd.concat([df[c].dropna() for c in file_cols]).values if file_cols else None
    if skip_overwrite(inputs, output_path, overwrite):
        return

    colnames = ["ddem_before_nmad", "ddem_after_nmad"]
    dropped_df = df.dropna(subset=colnames).sort_values(by="ddem_after_nmad")
    if len(dropped_df) == 0:
        return

    fig = Figure(figsize=(12, 7))
    ax = fig.add_subplot(1, 1, 1)
    dropped_df[colnames].plot(kind="bar", ax=ax)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", label_type="edge", padding=3)
    ax.set_ylabel("DDEM NMAD")
    fig.suptitle(title, fontsize=16)
    fig.tight_layout()

    with write_file(output_path) as out:
        fig.savefig(out)


#######################################################################################################################
##                                                  OTHER VISUALIZATION
#######################################################################################################################


def visualize_files_presence_map(
    directories: list[str | Path], output_path: str | Path | None = None, overwrite: bool = False
) -> None:
    """
    Create a visual presence/absence map of files across multiple directories.

    This function scans each provided directory, parses filenames to extract a unique
    'code', and marks whether a file exists for that code in each directory. The resulting
    boolean matrix is then visualized as a heatmap, where True indicates file presence
    and False indicates absence.

    Parameters
    ----------
    directories : list[str | Path]
        List of directories to scan for files. Only files with parsable codes are considered.
    output_path : str or Path or None, optional
        If provided the plot is saved there; otherwise it is displayed interactively.
    """
    directories: list[Path] = [Path(d) for d in directories if d.is_dir()]

    if output_path is not None:
        input_files = [f for d in directories for f in d.iterdir() if f.is_file()]
        if skip_overwrite(input_files, output_path, overwrite):
            return
    rows: dict[str, dict] = {}

    for directory in directories:
        for file in directory.iterdir():
            if file.is_file():
                code, metadata = parse_filename(file)
                row = rows.setdefault(code, {"site": metadata["site"], "dataset": metadata["dataset"]})
                row[directory.name] = True

    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "code"
    col_labels = [c for c in df.columns if c not in ("site", "dataset")]
    df[col_labels] = df[col_labels].astype(pd.BooleanDtype()).fillna(False)

    group_cols = [c for c in ("site", "dataset") if c in df.columns and df[c].notna().any()]
    groups = (
        [(key, grp[col_labels].sort_index()) for key, grp in df.groupby(group_cols, sort=True)]
        if group_cols
        else [("all", df[col_labels].sort_index())]
    )

    n_groups = len(groups)
    ncols_fig = min(3, n_groups)
    nrows_fig = math.ceil(n_groups / ncols_fig)

    cell_w, cell_h = 1.2, 0.28
    subplot_w = max(3.5, len(col_labels) * cell_w + 1.5)
    subplot_h = max(2.0, max(len(grp) for _, grp in groups) * cell_h + 1.2)
    fig, axes = plt.subplots(
        nrows_fig, ncols_fig, figsize=(ncols_fig * subplot_w + 1.0, nrows_fig * subplot_h + 0.6), squeeze=False
    )
    for ax in axes.ravel():
        ax.axis("off")

    for idx, (key, grp) in enumerate(groups):
        ax = axes[idx // ncols_fig][idx % ncols_fig]
        ax.axis("on")
        _plot_boolean_df(grp, ax=ax, title=" / ".join(key) if isinstance(key, tuple) else str(key))

    fig.suptitle("Submission file presence", fontsize=13, weight="bold", y=1.01)
    fig.tight_layout()

    if output_path:
        with write_file(output_path) as out:
            plt.savefig(out, bbox_inches="tight")

    if output_path is None:
        plt.show()
    else:
        plt.close()


def visualize_files_size_map(df: pd.DataFrame, output_path: str | Path | None = None, overwrite: bool = False) -> None:
    """
    Create a visual file-size matrix for submission files.

    Rows are submission codes; columns are the file-type columns recognised by
    ``scan_submissions`` (dense/sparse point clouds, DEM, orthoimage).  Each cell
    is colour-coded by size and annotated with a human-readable label (e.g. "1.2 GB").
    Missing files are shown in light grey with a dash.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame returned by ``scan_submissions``, indexed by submission code.
        Expected columns (subset): ``dense_pointcloud_file``, ``sparse_pointcloud_file``,
        ``dem_file``, ``orthoimage_file``.
    output_path : str or Path or None, optional
        If provided the plot is saved there; otherwise it is displayed interactively.
    """
    if output_path is not None:
        file_cols = [c for c in df.columns if c.endswith("_file")]
        inputs = pd.concat([df[c].dropna() for c in file_cols]).values if file_cols else None
        if skip_overwrite(inputs, output_path, overwrite):
            return

    _SIZE_COLS = {
        "dense_pointcloud_file": "dense PC",
        "sparse_pointcloud_file": "sparse PC",
        "dem_file": "DEM",
        "orthoimage_file": "ortho",
    }

    def _fmt_size(n_bytes: float) -> str:
        for unit, threshold in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
            if n_bytes >= threshold:
                return f"{n_bytes / threshold:.1f} {unit}"
        return f"{n_bytes:.0f} B"

    def _fill_size_arrays(group_df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, list[list[str]]]:
        values = np.full((len(group_df), len(cols)), np.nan)
        labels = [["—"] * len(cols) for _ in range(len(group_df))]
        for j, col in enumerate(cols):
            for i, (_, row) in enumerate(group_df.iterrows()):
                path = row.get(col)
                if pd.notna(path) and Path(path).is_file():
                    size = Path(path).stat().st_size
                    values[i, j] = size
                    labels[i][j] = _fmt_size(size)
        return values, labels

    def _draw_matrix(
        ax: plt.Axes, group_df: pd.DataFrame, size_values: np.ndarray, text_labels: list, col_labels: list, title: str
    ) -> None:
        n_rows, n_cols = size_values.shape
        cmap = plt.get_cmap("YlOrRd")
        missing_color = np.array([0.827, 0.827, 0.827, 1.0])  # lightgrey

        # Build an RGBA image where each column is normalised independently.
        rgba = np.ones((n_rows, n_cols, 4))
        for j in range(n_cols):
            col_vals = size_values[:, j]
            valid = col_vals[~np.isnan(col_vals)]
            col_vmin = float(valid.min()) if len(valid) else 0.0
            col_vmax = float(valid.max()) if len(valid) else 1.0
            col_range = col_vmax - col_vmin if col_vmax != col_vmin else 1.0
            for i in range(n_rows):
                if np.isnan(col_vals[i]):
                    rgba[i, j] = missing_color
                else:
                    rgba[i, j] = cmap((col_vals[i] - col_vmin) / col_range)

        ax.imshow(rgba, aspect="auto", origin="lower", extent=(0, n_cols, 0, n_rows))
        # Grid lines
        for x in range(n_cols + 1):
            ax.axvline(x, color="grey", linewidth=0.8)
        for y in range(n_rows + 1):
            ax.axhline(y, color="grey", linewidth=0.8)

        for i in range(n_rows):
            for j in range(n_cols):
                ax.text(j + 0.5, i + 0.5, text_labels[i][j], ha="center", va="center", fontsize=7.5)
        ax.set_xticks(np.arange(n_cols) + 0.5)
        ax.set_yticks(np.arange(n_rows) + 0.5)
        ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=9)
        ax.set_yticklabels(group_df.index, fontsize=8)
        ax.set_title(title, fontsize=10, weight="bold")

    present_cols = [c for c in _SIZE_COLS if c in df.columns]
    col_labels = [_SIZE_COLS[c] for c in present_cols]

    group_cols = [c for c in ("site", "dataset") if c in df.columns]
    if group_cols:
        groups = [(key, grp) for key, grp in df.groupby(group_cols, sort=True)]
    else:
        groups = [("all", df)]

    n_groups = len(groups)
    ncols_fig = min(3, n_groups)
    nrows_fig = math.ceil(n_groups / ncols_fig)

    # Each sub-table: width fixed by number of file columns; height by number of rows.
    cell_w, cell_h = 1.4, 0.30
    subplot_w = max(3.5, len(present_cols) * cell_w + 1.5)
    subplot_h = max(2.0, max(len(grp) for _, grp in groups) * cell_h + 1.2)
    fig_width = ncols_fig * subplot_w + 1.0
    fig_height = nrows_fig * subplot_h + 0.6

    fig, axes = plt.subplots(nrows_fig, ncols_fig, figsize=(fig_width, fig_height), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for idx, (key, grp) in enumerate(groups):
        ax = axes[idx // ncols_fig][idx % ncols_fig]
        ax.axis("on")
        size_values, text_labels = _fill_size_arrays(grp, present_cols)
        title = " / ".join(key) if isinstance(key, tuple) else str(key)
        _draw_matrix(ax, grp, size_values, text_labels, col_labels, title)

    fig.suptitle("Submission file sizes", fontsize=13, weight="bold", y=1.01)
    fig.tight_layout()

    if output_path:
        with write_file(output_path) as out:
            plt.savefig(out, bbox_inches="tight")

    if output_path is None:
        plt.show()
    else:
        plt.close()


def generate_coregistration_individual_plots(
    df: pd.DataFrame, output_directory: str | Path, overwrite: bool = False, vmin: float = -10, vmax: float = 10
) -> None:
    """
    Generate side-by-side plots of dDEMs before and after coregistration for each code.

    For each row in the DataFrame containing paths to 'ddem_before_file' and 'ddem_after_file',
    this function reads the rasters, clips values to [vmin, vmax], and creates a two-panel
    image showing the dDEM before and after coregistration with summary statistics (mean, median, NMAD)
    in the titles. Each plot is saved as a PNG in the specified output directory.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'ddem_before_file' and 'ddem_after_file' columns, plus statistics.
    output_directory : str | Path
        Directory where the plots will be saved. Created if it does not exist.
    overwrite : bool, optional
        If True, existing plots will be overwritten. Default is False.
    vmin : float, optional
        Minimum value for color clipping in the plots. Default is -10.
    vmax : float, optional
        Maximum value for color clipping in the plots. Default is 10.

    Returns
    -------
    None
        Saves individual PNG plots for each code; does not return anything.
    """
    output_directory = Path(output_directory)

    dropped_df = df.dropna(subset=["ddem_before_file", "ddem_after_file"])

    for code, row in dropped_df.iterrows():
        output_path = output_directory / f"{code}.png"

        input_files = [row["ddem_before_file"], row["ddem_after_file"]]
        if skip_overwrite(input_files, output_path, overwrite):
            continue

        # open the raw dDEM and the coregistered dDEM
        ddem_before = _read_raster_with_max_size(row["ddem_before_file"])
        ddem_after = _read_raster_with_max_size(row["ddem_after_file"])

        ddem_before = np.clip(ddem_before, vmin, vmax)
        ddem_after = np.clip(ddem_after, vmin, vmax)

        # create the figure
        fig = Figure(figsize=(10, 5), constrained_layout=True)
        axes = fig.subplots(1, 2)

        # add the dDEMs and their titles
        axes[0].imshow(ddem_before, cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[0].axis("off")
        axes[0].set_title(
            f"dDEM before coregistration \n(mean: {row['ddem_before_mean']:.3f}, med: {row['ddem_before_median']:.3f}, nmad: {row['ddem_before_nmad']:.3f})"
        )

        axes[1].imshow(ddem_after, cmap="coolwarm", vmin=vmin, vmax=vmax)
        axes[1].axis("off")
        axes[1].set_title(
            f"dDEM after coregistration \n(mean: {row['ddem_after_mean']:.3f}, med: {row['ddem_after_median']:.3f}, nmad: {row['ddem_after_nmad']:.3f})"
        )

        # add a global color bar
        cbar = fig.colorbar(
            ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=vmin, vmax=vmax)),
            ax=axes,
            orientation="vertical",
            fraction=0.03,
            pad=0.02,
        )
        cbar.set_label("Altitude difference: DEM - ref (m)")

        with write_file(output_path) as out:
            fig.savefig(out)


#######################################################################################################################
##                                                  PRIVATE FUNCTIONS
#######################################################################################################################


_MOSAIC_NCOLS, _MOSAIC_NROWS = 4, 6
_MOSAIC_MAX_PER_PAGE = _MOSAIC_NCOLS * _MOSAIC_NROWS
_MOSAIC_MIN_WIDTH = 8  # inches; keeps the long subplot titles from being cut on narrow grids


def _mosaic_output_paths(n: int, output_path: str | Path) -> list[Path]:
    """Return the file paths a mosaic of `n` subplots is saved to (`_p1`, `_p2`... suffixes if paginated)."""
    output_path = Path(output_path)
    n_pages = math.ceil(n / _MOSAIC_MAX_PER_PAGE)
    if n_pages <= 1:
        return [output_path]
    return [output_path.with_name(f"{output_path.stem}_p{p}{output_path.suffix}") for p in range(1, n_pages + 1)]


def _mosaic_pages(items: Iterable, output_path: str | Path, title: str = "") -> Generator[tuple[Figure, list[Axes], list], None, None]:
    """Yield `(fig, axes, page_items)` per page of at most 24 sorted subplots filled row by row on a grid of at most 4 columns and 6 rows, saving each figure once the caller is done."""
    items = sorted(items)
    output_path = Path(output_path)
    paths = _mosaic_output_paths(len(items), output_path)
    # remove files of a previous run that used a different page count
    for old in [output_path, *output_path.parent.glob(f"{output_path.stem}_p*{output_path.suffix}")]:
        if old not in paths:
            old.unlink(missing_ok=True)

    per_page = math.ceil(len(items) / len(paths))
    for k, path in enumerate(paths):
        page = items[k * per_page : (k + 1) * per_page]
        ncols = min(len(page), _MOSAIC_NCOLS)
        nrows = math.ceil(len(page) / _MOSAIC_NCOLS)
        fig = Figure(figsize=(max(4 * ncols, _MOSAIC_MIN_WIDTH), 4 * nrows), constrained_layout=True)
        axes = fig.subplots(nrows, ncols, squeeze=False).flatten().tolist()
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{title} (page {k + 1}/{len(paths)})" if len(paths) > 1 else title, fontsize=16)

        yield fig, axes, page

        with write_file(path) as out:
            fig.savefig(out)
        del fig


def _plot_boolean_df(
    df: pd.DataFrame,
    title: str = "Boolean Matrix",
    output_path: str | None = None,
    show: bool = True,
    cell_width: float = 0.6,
    cell_height: float = 0.4,
    min_width: float = 6,
    min_height: float = 4,
    ax: Axes | None = None,
) -> None:
    """
    Plot a boolean DataFrame as a black/white matrix using pcolormesh,
    with automatic figure size based on the DataFrame shape.
    If *ax* is provided, draws into that axes and skips figure creation/saving.
    """
    matrix = df.astype(int).values
    n_rows, n_cols = df.shape

    if ax is None:
        fig_width = max(min_width, n_cols * cell_width)
        fig_height = max(min_height, n_rows * cell_height)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        standalone = True
    else:
        fig = None
        standalone = False

    cmap = plt.get_cmap("binary")
    ax.pcolormesh(matrix, cmap=cmap, edgecolors="grey", linewidth=1, shading="auto")

    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_xticklabels(df.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(df.index, fontsize=9)

    ax.set_xticks(np.arange(n_cols), minor=True)
    ax.set_yticks(np.arange(n_rows), minor=True)
    ax.grid(which="minor", color="grey", linestyle="-", linewidth=0.8, alpha=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_title(title, fontsize=10 if not standalone else 14, weight="bold")

    if standalone:
        fig.tight_layout()
        if output_path:
            with write_file(output_path) as out:
                plt.savefig(out)
        if show:
            plt.show()
        else:
            plt.close()


def _merge_extrinsics_with_initial(extrinsics_df: pd.DataFrame, initial_extrinsics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Join a (site, dataset) group's submitted cameras with their initial positions on ``image_file_name``.

    Adds ``dx``/``dy``/``dz`` columns holding the shift between the submitted (x_map, y_map, alt)
    and the initial ones.
    """
    initial_df = initial_extrinsics_df.rename(columns=lambda c: c.strip().lower().replace(" ", "_"))
    merged = extrinsics_df.reset_index().merge(
        initial_df[["image_file_name", "x_map", "y_map", "alt"]],
        on="image_file_name",
        how="inner",
        suffixes=("", "_initial"),
    )
    merged["dx"] = merged["x_map"] - merged["x_map_initial"]
    merged["dy"] = merged["y_map"] - merged["y_map_initial"]
    merged["dz"] = merged["alt"] - merged["alt_initial"]
    return merged


_QUICKLOOK_MAXSIZE = 600


def _quicklook(file: str | Path, quicklooks_dir: str | Path, product: Literal["hillshade", "slope"] | None = None) -> Path:
    """Return the cached downsampled GeoTIFF of `file`, generating it if missing or older than `file`.

    With `product`, the terrain product (Horn, as `gdaldem`) is computed at full resolution and only then downsampled:
    deriving it from an already averaged DEM would smooth out the relief it highlights (see `_write_quicklook`).
    Quicklooks are stored in `quicklooks_dir / <parent dir name of file>[_<product>] / <file name>`, the parent dir
    name avoids collisions between rasters sharing a file name (e.g. raw and coregistered DEMs).
    """
    file = Path(file)
    path = Path(quicklooks_dir) / (f"{file.parent.name}_{product}" if product else file.parent.name) / file.name
    if not is_output_up_to_date(file, path):
        _write_quicklook(file, path, product)
    return path


def _write_quicklook(file: Path, path: Path, product: Literal["hillshade", "slope"] | None) -> None:
    """Write `file` (or its slope in degrees / hillshade in 0-255) averaged down to at most `_QUICKLOOK_MAXSIZE` px.

    Processed in strips of rows with a 1-pixel halo, so memory stays low whatever the raster size.

    Tested on a synthetic DEM with a nodata hole, whose size is a multiple of the block size: the output matches
    rasterio's average resampling (no product) and `gdaldem` slope/hillshade (Horn), the latter within 8-bit rounding.
    """
    az, alt = math.radians(315), math.radians(45)
    with rasterio.open(file) as src:
        xres, yres = abs(src.transform.a), abs(src.transform.e)
        f = max(1, math.ceil(max(src.height, src.width) / _QUICKLOOK_MAXSIZE))  # integer block size to average
        out_h, out_w = math.ceil(src.height / f), math.ceil(src.width / f)
        out = np.empty((out_h, out_w), dtype="float32")

        step = max(1, 1024 // f)  # output rows per strip
        for o0 in range(0, out_h, step):
            o1 = min(out_h, o0 + step)
            r0, r1 = o0 * f, min(src.height, o1 * f)
            rr0, rr1 = max(r0 - 1, 0), min(r1 + 1, src.height)
            # NaN padding: the halo outside the raster makes the terrain product undefined on the edges, like gdaldem
            z = np.full((r1 - r0 + 2, src.width + 2), np.nan, dtype="float32")
            data = src.read(1, window=Window(0, rr0, src.width, rr1 - rr0), masked=True)
            z[rr0 - r0 + 1 : rr1 - r0 + 1, 1:-1] = data.astype("float32").filled(np.nan)

            if product is None:
                res = z[1:-1, 1:-1]
            else:
                a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
                d, e, g, h, i = z[1:-1, :-2], z[1:-1, 2:], z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
                dzdx = ((c + 2 * e + i) - (a + 2 * d + g)) / (8 * xres)
                dzdy = ((a + 2 * b + c) - (g + 2 * h + i)) / (8 * yres)
                if product == "slope":
                    res = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
                else:
                    light = np.sin(alt) - np.cos(alt) * (dzdx * np.sin(az) + dzdy * np.cos(az))
                    cang = light / np.sqrt(1 + dzdx**2 + dzdy**2)
                    res = np.where(cang <= 0, 1, 1 + 254 * cang)

            # NaN-aware block average, padded to whole blocks
            full = np.full(((o1 - o0) * f, out_w * f), np.nan, dtype="float32")
            full[: res.shape[0], : res.shape[1]] = res
            valid = np.isfinite(full)
            blocks = (o1 - o0, f, out_w, f)
            with np.errstate(invalid="ignore", divide="ignore"):
                total = np.where(valid, full, 0).reshape(blocks).sum(axis=(1, 3))
                out[o0:o1] = total / valid.reshape(blocks).sum(axis=(1, 3))

        profile = {
            "driver": "GTiff",
            "count": 1,
            "dtype": "float32",
            "height": out_h,
            "width": out_w,
            "crs": src.crs,
            "transform": src.transform * src.transform.scale(src.width / out_w, src.height / out_h),  # keeps the extent
            "nodata": np.nan,
            "compress": "deflate",
            "predictor": 3,
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)


def _build_quicklooks(
    files, quicklooks_dir: str | Path, product: Literal["hillshade", "slope"] | None = None, max_workers: int | None = None
) -> None:
    """Generate the missing quicklooks of `files` in parallel threads with a progress bar."""
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_quicklook, file, quicklooks_dir, product) for file in files]
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Quicklooks{f' ({product})' if product else ''}"):
            future.result()


def _read_quicklook(file: str | Path, quicklooks_dir: str | Path, product: Literal["hillshade", "slope"] | None = None):
    """Read the first band of the quicklook of `file` as a masked array."""
    with rasterio.open(_quicklook(file, quicklooks_dir, product)) as src:
        return src.read(1, masked=True)


def _read_raster_with_max_size(file: str, maxsize: int = 2000):
    with rasterio.open(file) as src:
        h, w = src.height, src.width
        max_dim = max(h, w)
        reduction_factor = math.ceil(max_dim / maxsize)

        new_height = h // reduction_factor
        new_width = w // reduction_factor

        dem = src.read(
            1,
            out_shape=(new_height, new_width),
            resampling=Resampling.nearest,
            masked=True,
        )

    return dem
