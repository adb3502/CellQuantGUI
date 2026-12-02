"""
ROI export utilities for ImageJ-compatible ROI files.

Generates ROI zip files that can be imported directly into ImageJ/Fiji,
with Cell_XXX naming to match CellID in results CSV.
"""

from pathlib import Path
from typing import Union, List, Tuple, Optional
import numpy as np
import struct
import zipfile
import io as iomodule
from dataclasses import dataclass


@dataclass
class ROIData:
    """Container for ROI information."""
    cell_id: int
    name: str
    coordinates: np.ndarray
    area: int
    centroid: Tuple[float, float]


def create_imagej_roi_bytes(
    coordinates: np.ndarray,
    roi_type: int = 7
) -> Optional[bytes]:
    """
    Create ImageJ ROI binary data from coordinates.

    Based on ImageJ ROI format specification:
    https://imagej.nih.gov/ij/developer/source/ij/io/RoiDecoder.java.html

    Args:
        coordinates: Nx2 array of (y, x) coordinates
        roi_type: ROI type (0=polygon, 7=freehand)

    Returns:
        Binary ROI data or None if coordinates are empty
    """
    n_coords = len(coordinates)
    if n_coords == 0:
        return None

    # Get bounding box
    y_coords = coordinates[:, 0]
    x_coords = coordinates[:, 1]
    top = int(np.min(y_coords))
    left = int(np.min(x_coords))
    bottom = int(np.max(y_coords))
    right = int(np.max(x_coords))

    # Build header (64 bytes)
    header = bytearray(64)
    header[0:4] = b'Iout'  # Magic number
    header[4:6] = struct.pack('>h', 228)  # Version
    header[6:8] = struct.pack('>h', roi_type)  # Type
    header[8:10] = struct.pack('>h', top)  # Top
    header[10:12] = struct.pack('>h', left)  # Left
    header[12:14] = struct.pack('>h', bottom)  # Bottom
    header[14:16] = struct.pack('>h', right)  # Right
    header[16:18] = struct.pack('>h', n_coords)  # N coordinates

    # Build coordinate data (relative to bounding box)
    coord_data = bytearray()
    for y, x in coordinates:
        coord_data.extend(struct.pack('>h', int(x - left)))
        coord_data.extend(struct.pack('>h', int(y - top)))

    return bytes(header + coord_data)


def extract_cell_contours(
    masks: np.ndarray,
    cell_ids: Optional[List[int]] = None
) -> List[ROIData]:
    """
    Extract contours for all cells in a mask.

    Args:
        masks: Label mask array
        cell_ids: Optional list of specific cell IDs to extract

    Returns:
        List of ROIData objects
    """
    from skimage.measure import find_contours, regionprops

    if cell_ids is None:
        cell_ids = np.unique(masks)
        cell_ids = cell_ids[cell_ids != 0]  # Exclude background

    rois = []

    # Get region properties for centroids
    props = regionprops(masks)
    centroid_map = {p.label: p.centroid for p in props}
    area_map = {p.label: p.area for p in props}

    for cell_id in cell_ids:
        cell_id = int(cell_id)

        # Get binary mask for this cell
        cell_mask = (masks == cell_id).astype(np.uint8)

        # Find contours
        contours = find_contours(cell_mask, 0.5)

        if len(contours) > 0:
            # Use the longest contour (main boundary)
            contour = max(contours, key=len)

            rois.append(ROIData(
                cell_id=cell_id,
                name=f"Cell_{cell_id:03d}",
                coordinates=contour,
                area=area_map.get(cell_id, 0),
                centroid=centroid_map.get(cell_id, (0, 0))
            ))

    return rois


def save_rois_imagej(
    masks: np.ndarray,
    save_path: Union[str, Path],
    cell_ids: Optional[List[int]] = None
) -> Tuple[Path, int]:
    """
    Save ROIs to ImageJ-compatible zip file.

    Creates a zip file containing .roi files with Cell_XXX naming
    that matches CellID in the results CSV.

    Args:
        masks: Label mask array
        save_path: Path for output zip file
        cell_ids: Optional list of specific cell IDs to export

    Returns:
        Tuple of (output path, number of ROIs saved)

    Example:
        >>> path, n = save_rois_imagej(masks, "rois.zip")
        >>> print(f"Saved {n} ROIs to {path}")
    """
    save_path = Path(save_path)

    # Extract contours
    rois = extract_cell_contours(masks, cell_ids)

    # Write directly to zip in memory (faster than temp files)
    with zipfile.ZipFile(save_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for roi in rois:
            roi_data = create_imagej_roi_bytes(roi.coordinates)
            if roi_data:
                roi_name = f"{roi.name}.roi"
                zipf.writestr(roi_name, roi_data)

    return save_path, len(rois)


def export_rois_zip(
    masks: np.ndarray,
    output_dir: Optional[Union[str, Path]] = None,
    base_name: str = "rois",
    include_metadata: bool = True
) -> Path:
    """
    Export ROIs with optional metadata CSV.

    Args:
        masks: Label mask array
        output_dir: Output directory (defaults to current)
        base_name: Base name for output files
        include_metadata: Whether to include metadata CSV in zip

    Returns:
        Path to output zip file
    """
    import csv

    output_dir = Path(output_dir) if output_dir else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / f"{base_name}.zip"

    # Extract contours
    rois = extract_cell_contours(masks)

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Add ROI files
        for roi in rois:
            roi_data = create_imagej_roi_bytes(roi.coordinates)
            if roi_data:
                zipf.writestr(f"{roi.name}.roi", roi_data)

        # Add metadata CSV
        if include_metadata and rois:
            csv_buffer = iomodule.StringIO()
            writer = csv.writer(csv_buffer)
            writer.writerow(['CellID', 'ROI_Name', 'Area', 'Centroid_Y', 'Centroid_X'])
            for roi in rois:
                writer.writerow([
                    roi.cell_id,
                    roi.name,
                    roi.area,
                    f"{roi.centroid[0]:.2f}",
                    f"{roi.centroid[1]:.2f}"
                ])
            zipf.writestr('roi_metadata.csv', csv_buffer.getvalue())

    return zip_path


def load_imagej_roi(roi_data: bytes) -> Optional[np.ndarray]:
    """
    Parse ImageJ ROI binary data.

    Args:
        roi_data: Binary ROI data

    Returns:
        Nx2 array of (y, x) coordinates or None
    """
    if len(roi_data) < 64:
        return None

    # Check magic number
    if roi_data[0:4] != b'Iout':
        return None

    # Parse header
    roi_type = struct.unpack('>h', roi_data[6:8])[0]
    top = struct.unpack('>h', roi_data[8:10])[0]
    left = struct.unpack('>h', roi_data[10:12])[0]
    n_coords = struct.unpack('>h', roi_data[16:18])[0]

    # Parse coordinates
    coords = []
    offset = 64
    for _ in range(n_coords):
        if offset + 4 > len(roi_data):
            break
        x = struct.unpack('>h', roi_data[offset:offset+2])[0] + left
        y = struct.unpack('>h', roi_data[offset+2:offset+4])[0] + top
        coords.append([y, x])
        offset += 4

    return np.array(coords) if coords else None


def load_rois_from_zip(
    zip_path: Union[str, Path]
) -> dict:
    """
    Load ROIs from ImageJ zip file.

    Args:
        zip_path: Path to ROI zip file

    Returns:
        Dictionary mapping ROI name -> coordinates array
    """
    zip_path = Path(zip_path)
    rois = {}

    with zipfile.ZipFile(zip_path, 'r') as zipf:
        for name in zipf.namelist():
            if name.endswith('.roi'):
                roi_data = zipf.read(name)
                coords = load_imagej_roi(roi_data)
                if coords is not None:
                    roi_name = Path(name).stem
                    rois[roi_name] = coords

    return rois


# ── Full decoder (ImageJ RoiDecoder offsets) ──────────────────────────────

_HEADER_SIZE = 64
_T_POLYGON, _T_RECT, _T_OVAL, _T_FREEHAND, _T_TRACED = 0, 1, 2, 7, 8
_POLY_KINDS = {
    _T_POLYGON: "polygon",
    _T_FREEHAND: "freehand",
    _T_TRACED: "traced",
}
_SUB_PIXEL_RESOLUTION = 128
_CURVE_STEPS = 8


@dataclass
class RoiShape:
    """A decoded ImageJ ROI.

    ``kind`` is ``polygon``, ``freehand``, ``traced``, ``rect``, ``oval`` or
    ``composite``. ``polygons`` holds ``(x, y)`` float arrays in ImageJ pixel
    coordinates (several for a composite: its subpaths, to be combined by
    even-odd fill). ``rect`` and ``oval`` are ``(x, y, width, height)``.
    """
    kind: str
    polygons: List[np.ndarray]
    rect: Optional[Tuple[float, float, float, float]] = None
    oval: Optional[Tuple[float, float, float, float]] = None


def _short(data: bytes, off: int) -> int:
    """ImageJ ``getShort``: signed, except that values that would be below
    -5000 are read as unsigned (so coordinates up to 60535 work)."""
    val = struct.unpack_from('>h', data, off)[0]
    if val < -5000:
        val += 65536
    return val


def decode_roi(data: bytes) -> Optional[RoiShape]:
    """Decode one ImageJ ``.roi`` file.

    Supports polygon (0), rect (1), oval (2), freehand (7), traced (8),
    composite (a rect with a non-zero shape-ROI size) and sub-pixel
    coordinates. Line, point, angle and the other types, and truncated data,
    return ``None``. Raises ``ValueError`` when ``data`` is not an ROI file.
    """
    if len(data) < _HEADER_SIZE or data[0:4] != b'Iout':
        raise ValueError("not an ImageJ ROI file")
    roi_type = data[6]
    top, left = _short(data, 8), _short(data, 10)
    bottom, right = _short(data, 12), _short(data, 14)
    n = struct.unpack_from('>H', data, 16)[0]
    shape_size = struct.unpack_from('>i', data, 36)[0]
    options = struct.unpack_from('>h', data, 50)[0]
    sub_pixel = bool(options & _SUB_PIXEL_RESOLUTION)

    if roi_type == _T_RECT and shape_size > 0:
        return _decode_composite(data, shape_size, left, top, right, bottom)
    if roi_type in (_T_RECT, _T_OVAL):
        if sub_pixel:
            box = struct.unpack_from('>ffff', data, 18)
        else:
            box = (left, top, right - left, bottom - top)
        box = tuple(float(v) for v in box)
        if roi_type == _T_RECT:
            return RoiShape("rect", [], rect=box)
        return RoiShape("oval", [], oval=box)
    if roi_type in _POLY_KINDS:
        return _decode_polygon(data, _POLY_KINDS[roi_type], n, left, top, sub_pixel)
    return None


def _decode_polygon(data, kind, n, left, top, sub_pixel):
    base = _HEADER_SIZE
    if n < 1 or len(data) < base + 4 * n:
        return None
    xs = np.array([_short(data, base + 2 * i) for i in range(n)], dtype=float)
    ys = np.array([_short(data, base + 2 * n + 2 * i) for i in range(n)], dtype=float)
    pts = np.column_stack([xs + left, ys + top])
    if sub_pixel:
        base1 = base + 4 * n
        if len(data) < base1 + 8 * n:
            return None
        xf = np.frombuffer(data, dtype='>f4', count=n, offset=base1).astype(float)
        yf = np.frombuffer(data, dtype='>f4', count=n, offset=base1 + 4 * n).astype(float)
        pts = np.column_stack([xf, yf])
    return RoiShape(kind, [pts])


def _decode_composite(data, size, left, top, right, bottom):
    if size > (len(data) - _HEADER_SIZE) // 4:
        return None
    arr = np.frombuffer(data, dtype='>f4', count=size, offset=_HEADER_SIZE).astype(float)
    subpaths: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    i = 0
    last = (0.0, 0.0)
    while i < size:
        seg = int(arr[i])
        i += 1
        if seg in (0, 1):                       # MOVETO, LINETO
            if i + 2 > size:
                return None
            pt = (arr[i], arr[i + 1])
            i += 2
            if seg == 0:
                if len(cur) > 2:
                    subpaths.append(cur)
                cur = []
            cur.append(pt)
            last = pt
        elif seg in (2, 3):                     # QUADTO, CUBICTO
            k = 4 if seg == 2 else 6
            if i + k > size:
                return None
            ctrl = [last] + [(arr[i + j], arr[i + j + 1]) for j in range(0, k, 2)]
            i += k
            cur.extend(_flatten_bezier(ctrl))
            last = cur[-1]
        elif seg == 4:                          # CLOSE
            continue
        else:
            return None
    if len(cur) > 2:
        subpaths.append(cur)
    if not subpaths:
        return None
    polys = [np.array(p, dtype=float) for p in subpaths]
    # The shape array holds image coordinates; if it instead sits at the origin
    # while the header bounds do not, it is relative to the bounds.
    lo = np.min([p.min(axis=0) for p in polys], axis=0)
    if (left or top) and abs(lo[0]) < 1e-3 and abs(lo[1]) < 1e-3:
        polys = [p + np.array([left, top], dtype=float) for p in polys]
    return RoiShape("composite", polys)


def _flatten_bezier(ctrl):
    """Points along a quadratic or cubic Bezier (de Casteljau), excluding its start."""
    t = np.linspace(0.0, 1.0, _CURVE_STEPS + 1)[1:, None]
    layer = [np.broadcast_to(np.array(c, dtype=float), (len(t), 2)) for c in ctrl]
    while len(layer) > 1:
        layer = [(1 - t) * layer[j] + t * layer[j + 1] for j in range(len(layer) - 1)]
    return [tuple(p) for p in layer[0]]


def load_roiset(
    path: Union[str, Path], skipped: Optional[List[str]] = None
) -> List[Tuple[str, RoiShape]]:
    """Read a ``.roi`` or a ``.zip`` of ``.roi`` files: ``[(name, RoiShape)]`` in
    file order, the name being the entry's file name without extension.

    ROIs of an unsupported type (line, point, angle, ...) are left out; their
    names are appended to ``skipped`` when it is given. Anything in a zip that
    is not a ``.roi`` entry is ignored. Raises ``ValueError`` for a file that is
    not an ImageJ ROI or ROI zip, ``OSError`` if it cannot be read.
    """
    path = Path(path)
    out: List[Tuple[str, RoiShape]] = []

    def take(name: str, data: bytes) -> None:
        shape = decode_roi(data)
        if shape is None:
            if skipped is not None:
                skipped.append(name)
        else:
            out.append((name, shape))

    if path.suffix.lower() == '.zip':
        try:
            with zipfile.ZipFile(path, 'r') as zf:
                for info in zf.infolist():
                    if info.is_dir() or not info.filename.lower().endswith('.roi'):
                        continue
                    take(Path(info.filename).stem, zf.read(info))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"not a ROI zip: {path.name}") from exc
    else:
        take(path.stem, path.read_bytes())
    return out
