"""
ROI export utilities for ImageJ-compatible ROI files.

Generates ROI zip files that can be imported directly into ImageJ/Fiji,
with Cell_XXX naming to match CellID in results CSV.
"""

import hashlib
import os
from pathlib import Path
from typing import Iterator, Union, List, Tuple, Optional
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

    # Coordinates relative to the bounding box: ImageJ stores all n x values,
    # then all n y values (RoiDecoder reads x at 64 + 2i, y at 64 + 2n + 2i).
    rel_x = [int(x - left) for x in x_coords]
    rel_y = [int(y - top) for y in y_coords]
    coord_data = struct.pack(f'>{n_coords}h', *rel_x) + struct.pack(f'>{n_coords}h', *rel_y)

    return bytes(header) + coord_data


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

    # All n x values, then all n y values (see create_imagej_roi_bytes).
    n_coords = max(0, min(n_coords, (len(roi_data) - 64) // 4))
    if n_coords == 0:
        return None
    xs = struct.unpack_from(f'>{n_coords}h', roi_data, 64)
    ys = struct.unpack_from(f'>{n_coords}h', roi_data, 64 + 2 * n_coords)
    return np.array([[y + top, x + left] for x, y in zip(xs, ys)])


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
#
# A .roi file is big-endian. Header (64 bytes): 0 "Iout", 4 version (short),
# 6 type (byte), 8 top, 10 left, 12 bottom, 14 right (shorts, read with
# ImageJ's getShort: values below -5000 are taken as unsigned), 16 number of
# coordinates (unsigned short; 0 means "the int at 18" for more than 65535),
# 18..33 four floats (sub-pixel rect/oval x, y, width, height, or line ends),
# 34 stroke width, 36 shape-ROI size (int: floats in a composite's path),
# 40 stroke colour, 44 fill colour, 48 subtype (short), 50 options (short; 1 =
# spline fit, 128 = sub-pixel resolution), 52..53 arrow bytes, 54 rounded-rect
# corner diameter (short), 56 position (int: the slice of a plain stack, 0 for
# none), 60 header2 offset (int). Coordinates start at 64: n x shorts, then n y
# shorts, relative to (left, top); with sub-pixel resolution they are followed
# by n x floats and n y floats in absolute image coordinates. A composite
# (type rect, shape size > 0) stores at 64 a Java PathIterator path as floats:
# segment type (0 move, 1 line, 2 quad, 3 cubic, 4 close) and its points, in
# image coordinates. Header2 (64 bytes at its offset): 4, 8, 12 the channel,
# slice and frame of a hyperstack (ints, 0 for none), 16 name offset, 20 name
# length in UTF-16 characters.

_HEADER_SIZE = 64
_T_POLYGON, _T_RECT, _T_OVAL, _T_LINE, _T_FREELINE, _T_POLYLINE = 0, 1, 2, 3, 4, 5
_T_NOROI, _T_FREEHAND, _T_TRACED, _T_ANGLE, _T_POINT = 6, 7, 8, 9, 10
_POLY_KINDS = {
    _T_POLYGON: "polygon",
    _T_FREEHAND: "freehand",
    _T_TRACED: "traced",
}
_NOT_AREAS = {
    _T_LINE: "a straight line", _T_FREELINE: "a freehand line", _T_POLYLINE: "a segmented line",
    _T_NOROI: "not a selection", _T_ANGLE: "an angle", _T_POINT: "points",
}
_SUB_TEXT, _SUB_IMAGE = 1, 4
_SUB_PIXEL_RESOLUTION = 128
_SPLINE_FIT = 1
_CURVE_STEPS = 8

# Bounds for files that come from anywhere (an import).
MAX_ROI_BYTES = 16 << 20            # one .roi (4 M integer or 1.3 M sub-pixel vertices)
MAX_ZIP_ENTRIES = 500_000           # entries in a RoiSet.zip
MAX_ZIP_TOTAL_BYTES = 1 << 30       # .roi bytes read from one zip, in total
# A zip whose entries expand far beyond their compressed size (a zip bomb) is
# read only until this much has come out of it: real RoiSets deflate 2-10x.
MAX_ZIP_EXPANSION_BYTES = 64 << 20  # expanded bytes read before the ratio is checked
MAX_ZIP_EXPANSION_RATIO = 100       # expanded / compressed, over the entries read so far
MAX_PATH_SEGMENTS = 4_000_000       # segments in one composite path


@dataclass
class RoiShape:
    """A decoded ImageJ ROI.

    ``kind`` is ``polygon``, ``freehand``, ``traced``, ``rect``, ``oval`` or
    ``composite``. ``polygons`` holds ``(x, y)`` float arrays in ImageJ pixel
    coordinates (several for a composite: its subpaths, to be combined by
    even-odd fill). ``rect`` and ``oval`` are ``(x, y, width, height)``.
    ``name`` is the name stored in the ROI itself, if any. ``position`` is
    the slice of a plain stack the ROI belongs to and ``c``/``z``/``t`` its
    hyperstack channel, slice and frame (ImageJ's own fields; 0: not tied
    to one, i.e. on every plane).
    """
    kind: str
    polygons: List[np.ndarray]
    rect: Optional[Tuple[float, float, float, float]] = None
    oval: Optional[Tuple[float, float, float, float]] = None
    name: Optional[str] = None
    position: int = 0
    c: int = 0
    z: int = 0
    t: int = 0


def geometry_digest(shape: "RoiShape") -> str:
    """A digest of an ROI's geometry only (not its name, type code, colours or
    plane): equal for two ROIs that ImageJ would fill identically because they
    hold the same points or box. Used to recognise a cell's ROI that came back
    from Fiji unchanged."""
    h = hashlib.sha1()
    if shape.kind in ("rect", "oval"):
        h.update(shape.kind.encode("ascii"))
        h.update(np.asarray(shape.rect if shape.kind == "rect" else shape.oval, dtype="<f8").tobytes())
    else:
        h.update(b"poly")
        for p in shape.polygons:
            pts = np.ascontiguousarray(p, dtype="<f8")
            h.update(struct.pack("<q", len(pts)))
            h.update(pts.tobytes())
    return h.hexdigest()


def polygon_digest(points) -> str:
    """:func:`geometry_digest` of a one-polygon ROI with these ``(x, y)`` vertices."""
    h = hashlib.sha1(b"poly")
    pts = np.ascontiguousarray(points, dtype="<f8").reshape(-1, 2)
    h.update(struct.pack("<q", len(pts)))
    h.update(pts.tobytes())
    return h.hexdigest()


class RoiSkipped(ValueError):
    """An ROI that cannot be imported; the message says why."""


def _short(data: bytes, off: int) -> int:
    """ImageJ ``getShort``: signed, except that values that would be below
    -5000 are read as unsigned (so coordinates up to 60535 work)."""
    val = struct.unpack_from('>h', data, off)[0]
    if val < -5000:
        val += 65536
    return val


def _name_of(data: bytes) -> Optional[str]:
    hdr2 = struct.unpack_from('>i', data, 60)[0]
    if hdr2 < _HEADER_SIZE or hdr2 + 24 > len(data):
        return None
    offset, length = struct.unpack_from('>ii', data, hdr2 + 16)
    if offset <= 0 or length <= 0 or offset + 2 * length > len(data):
        return None
    try:
        return data[offset:offset + 2 * length].decode('utf-16-be')
    except UnicodeDecodeError:
        return None


def decode_roi(data: bytes) -> Optional[RoiShape]:
    """Decode one ImageJ ``.roi`` file.

    Supports polygon (0), rect (1), oval (2), freehand (7), traced (8),
    composite (a rect with a non-zero shape-ROI size) and sub-pixel
    coordinates. Line, point, angle and text ROIs return ``None``. Raises
    ``ValueError`` when ``data`` is not an ROI file, and :class:`RoiSkipped`
    (a ``ValueError``) when it is cut short or its counts do not fit its length.
    """
    try:
        return decode_roi_or_reason(data)
    except RoiSkipped as exc:
        if str(exc).startswith("unsupported:"):
            return None
        raise


def _planes_of(data: bytes) -> Tuple[int, int, int, int]:
    """``(position, c, z, t)``: the stack slice at 56 and, from header2, the
    hyperstack channel, slice and frame (0 where absent or not set)."""
    position = max(0, struct.unpack_from('>i', data, 56)[0])
    hdr2 = struct.unpack_from('>i', data, 60)[0]
    if hdr2 < _HEADER_SIZE or hdr2 + 16 > len(data):
        return position, 0, 0, 0
    c, z, t = (max(0, v) for v in struct.unpack_from('>iii', data, hdr2 + 4))
    return position, c, z, t


def decode_roi_or_reason(data: bytes) -> RoiShape:
    """As :func:`decode_roi`, but every ROI that is not an area raises
    :class:`RoiSkipped` with the reason (``"unsupported: ..."`` for a type
    that is not an area, or an area CellQuant cannot draw as ImageJ does:
    a spline-fitted outline or a rounded rectangle)."""
    shape = _decode_geometry(data)
    shape.position, shape.c, shape.z, shape.t = _planes_of(data)
    return shape


SPLINE_REASON = ("unsupported: a spline-fitted outline (its curve is not stored in the file; in Fiji, "
                 "Edit > Selection > Interpolate turns it into points, then save the ROIs again)")
ROUNDED_REASON = ("unsupported: a rounded rectangle (its round corners would be drawn square; in Fiji, "
                  "Edit > Selection > Interpolate turns it into points, then save the ROIs again)")


def _decode_geometry(data: bytes) -> RoiShape:
    if len(data) < _HEADER_SIZE or data[0:4] != b'Iout':
        raise ValueError("not an ImageJ ROI file")
    version = struct.unpack_from('>h', data, 4)[0]
    roi_type = data[6]
    top, left = _short(data, 8), _short(data, 10)
    bottom, right = _short(data, 12), _short(data, 14)
    n = struct.unpack_from('>H', data, 16)[0]
    shape_size = struct.unpack_from('>i', data, 36)[0]
    subtype = struct.unpack_from('>h', data, 48)[0]
    options = struct.unpack_from('>h', data, 50)[0]
    sub_pixel = version >= 222 and bool(options & _SUB_PIXEL_RESOLUTION)
    name = _name_of(data)

    if roi_type in _NOT_AREAS:
        raise RoiSkipped(f"unsupported: {_NOT_AREAS[roi_type]}, not an area")
    if subtype == _SUB_TEXT:
        raise RoiSkipped("unsupported: a text label, not an area")
    if subtype == _SUB_IMAGE:
        raise RoiSkipped("unsupported: an image overlay, not an area")
    # ImageJ draws these from more than the points in the file: never a silently different shape.
    if roi_type in _POLY_KINDS and options & _SPLINE_FIT:
        raise RoiSkipped(SPLINE_REASON)
    if roi_type == _T_RECT and shape_size <= 0 and struct.unpack_from('>h', data, 54)[0] > 0:
        raise RoiSkipped(ROUNDED_REASON)
    if roi_type == _T_RECT and shape_size > 0:
        return _decode_composite(data, shape_size, name)
    if roi_type in (_T_RECT, _T_OVAL):
        if sub_pixel and version >= 223:
            box = struct.unpack_from('>ffff', data, 18)
        else:
            box = (left, top, right - left, bottom - top)
        box = tuple(float(v) for v in box)
        if not all(np.isfinite(box)) or box[2] <= 0 or box[3] <= 0:
            raise RoiSkipped("the rectangle has no area")
        if roi_type == _T_RECT:
            return RoiShape("rect", [], rect=box, name=name)
        return RoiShape("oval", [], oval=box, name=name)
    if roi_type in _POLY_KINDS:
        if n == 0:
            n = struct.unpack_from('>i', data, 18)[0]
        return _decode_polygon(data, _POLY_KINDS[roi_type], n, left, top, sub_pixel, name)
    raise RoiSkipped(f"unsupported: unknown ROI type {roi_type}")


def _decode_polygon(data, kind, n, left, top, sub_pixel, name):
    base = _HEADER_SIZE
    per_point = 12 if sub_pixel else 4
    # The count is checked against the bytes that are there before anything is allocated.
    if n < 3:
        raise RoiSkipped("the polygon has fewer than 3 points")
    if n > (len(data) - base) // per_point:
        raise RoiSkipped("the file is shorter than its point count says")
    if sub_pixel:
        base1 = base + 4 * n
        pts = np.empty((n, 2), dtype=float)
        pts[:, 0] = np.frombuffer(data, dtype='>f4', count=n, offset=base1)
        pts[:, 1] = np.frombuffer(data, dtype='>f4', count=n, offset=base1 + 4 * n)
    else:
        # One float array, filled in place: no 64-bit integer copies of a large ROI.
        pts = np.empty((n, 2), dtype=float)
        pts[:, 0] = np.frombuffer(data, dtype='>i2', count=n, offset=base)
        pts[:, 1] = np.frombuffer(data, dtype='>i2', count=n, offset=base + 2 * n)
        # ImageJ reads relative coordinates with getShort too.
        pts[pts < -5000] += 65536
        pts[:, 0] += left
        pts[:, 1] += top
    if not np.isfinite(pts).all():
        raise RoiSkipped("the polygon has coordinates that are not numbers")
    return RoiShape(kind, [pts], name=name)


def _decode_composite(data, size, name):
    if size > (len(data) - _HEADER_SIZE) // 4:
        raise RoiSkipped("the file is shorter than its shape size says")
    arr = np.frombuffer(data, dtype='>f4', count=size, offset=_HEADER_SIZE).astype(float)
    subpaths: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    i = 0
    segments = 0
    last = (0.0, 0.0)
    while i < size:
        segments += 1
        if segments > MAX_PATH_SEGMENTS:
            raise RoiSkipped("the shape has too many segments")
        seg = arr[i]
        i += 1
        if seg in (0.0, 1.0):                   # MOVETO, LINETO
            if i + 2 > size:
                raise RoiSkipped("the shape's path is cut short")
            pt = (arr[i], arr[i + 1])
            i += 2
            if seg == 0.0:
                if len(cur) > 2:
                    subpaths.append(cur)
                cur = []
            cur.append(pt)
            last = pt
        elif seg in (2.0, 3.0):                 # QUADTO, CUBICTO
            k = 4 if seg == 2.0 else 6
            if i + k > size:
                raise RoiSkipped("the shape's path is cut short")
            ctrl = [last] + [(arr[i + j], arr[i + j + 1]) for j in range(0, k, 2)]
            i += k
            cur.extend(_flatten_bezier(ctrl))
            last = cur[-1]
        elif seg == 4.0:                        # CLOSE
            continue
        else:
            raise RoiSkipped("the shape's path has an unknown segment")
    if len(cur) > 2:
        subpaths.append(cur)
    if not subpaths:
        raise RoiSkipped("the shape has no area")
    # The path is in image coordinates (ImageJ ShapeRoi.getShapeAsArray;
    # roifile reads it the same way), whatever the header bounds say.
    polys = [np.array(p, dtype=float) for p in subpaths]
    if not all(np.isfinite(p).all() for p in polys):
        raise RoiSkipped("the shape has coordinates that are not numbers")
    return RoiShape("composite", polys, name=name)


def _flatten_bezier(ctrl):
    """Points along a quadratic or cubic Bezier (de Casteljau), excluding its start."""
    t = np.linspace(0.0, 1.0, _CURVE_STEPS + 1)[1:, None]
    layer = [np.broadcast_to(np.array(c, dtype=float), (len(t), 2)) for c in ctrl]
    while len(layer) > 1:
        layer = [(1 - t) * layer[j] + t * layer[j + 1] for j in range(len(layer) - 1)]
    return [tuple(p) for p in layer[0]]


def _entry_name(filename: str) -> str:
    """The ROI's name from a zip entry: its last path component without
    ``.roi`` (directories inside the zip are ignored, nothing is extracted)."""
    base = filename.replace('\\', '/').rsplit('/', 1)[-1]
    return base[:-4] if base.lower().endswith('.roi') else base


def _take(skipped, entry: str, data: bytes) -> Optional[Tuple[str, RoiShape]]:
    try:
        shape = decode_roi_or_reason(data)
    except ValueError as exc:
        reason = str(exc)
        if reason.startswith("unsupported: "):
            reason = reason[len("unsupported: "):]
        if skipped is not None:
            skipped.append(f"{entry}: {reason}")
        return None
    return shape.name or entry, shape


_EOCD = b'PK\x05\x06'          # end of central directory (22 bytes + comment)
_EOCD64_LOCATOR = b'PK\x06\x07'  # zip64 locator (20 bytes, right before the EOCD)
_EOCD64 = b'PK\x06\x06'          # zip64 end of central directory (56 bytes + extensible data)


def _zip_entry_count(f) -> int:
    """Entries a zip says it holds, from its end record, before the central
    directory is parsed (a zip of millions of tiny entries would otherwise
    cost gigabytes just to list). Reads at most the last 64 KiB + 22 bytes,
    plus the 20-byte zip64 locator and 56-byte zip64 record it points to.
    Raises ``zipfile.BadZipFile`` when there is no end record."""
    f.seek(0, os.SEEK_END)
    size = f.tell()
    tail_len = min(size, 22 + 0xFFFF)
    f.seek(size - tail_len)
    tail = f.read(tail_len)
    # The record whose comment ends exactly at the end of the file; failing that
    # (trailing bytes), the last signature with room for a record after it.
    at, fallback = tail.rfind(_EOCD), -1
    while at >= 0:
        if at + 22 <= len(tail):
            if at + 22 + struct.unpack_from('<H', tail, at + 20)[0] == len(tail):
                break
            fallback = max(fallback, at)
        at = tail.rfind(_EOCD, 0, at)
    if at < 0:
        at = fallback
    if at < 0:
        raise zipfile.BadZipFile("no end of central directory")
    total = struct.unpack_from('<H', tail, at + 10)[0]
    cd_offset = struct.unpack_from('<I', tail, at + 16)[0]
    if total != 0xFFFF and cd_offset != 0xFFFFFFFF:
        return total
    locator_at = size - tail_len + at - 20
    if locator_at >= 0:
        f.seek(locator_at)
        loc = f.read(20)
        if len(loc) == 20 and loc[:4] == _EOCD64_LOCATOR:
            record_at = struct.unpack_from('<Q', loc, 8)[0]
            if record_at + 56 <= size:
                f.seek(record_at)
                rec = f.read(56)
                if len(rec) == 56 and rec[:4] == _EOCD64:
                    return int(struct.unpack_from('<Q', rec, 32)[0])
            raise zipfile.BadZipFile("the zip64 end record is missing")
    return total      # exactly 65535 entries without zip64


def load_roiset(
    path: Union[str, Path], skipped: Optional[List[str]] = None
) -> List[Tuple[str, RoiShape]]:
    """Every ROI of :func:`iter_roiset`, as a list (small files and tests; an
    import streams them instead, so that only one decoded ROI is held at a time)."""
    return list(iter_roiset(path, skipped))


def iter_roiset(
    path: Union[str, Path], skipped: Optional[List[str]] = None
) -> Iterator[Tuple[str, RoiShape]]:
    """Read a ``.roi`` or a ``.zip`` of ``.roi`` files: ``(name, RoiShape)`` in
    file order, one at a time (each entry's bytes are read, decoded and
    released before the next). The name is the one stored in the ROI, else
    the entry's file name without ``.roi``.

    The file may come from anywhere, so everything is bounded before it is
    read: the number of entries (:data:`MAX_ZIP_ENTRIES`), each entry's
    declared and actual size (:data:`MAX_ROI_BYTES`), and the bytes read in
    total (:data:`MAX_ZIP_TOTAL_BYTES`). Nothing is extracted to disk.

    ROIs that are not areas (line, point, angle, text), entries that are
    damaged, too large or cut short are left out and ``"<entry>: <reason>"``
    is appended to ``skipped`` when it is given. Zip entries that are not
    ``.roi`` files are ignored. Raises ``ValueError`` for a file that is not
    an ImageJ ROI or ROI zip, ``OSError`` if it cannot be read.
    """
    path = Path(path)
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic != b'PK\x03\x04' and magic != b'PK\x05\x06':
            size = os.fstat(f.fileno()).st_size
            if size > MAX_ROI_BYTES:
                raise ValueError(f"{path.name} is too large for an ROI file")
            f.seek(0)
            data = f.read(size + 1)             # read(n) reserves n bytes: never the limit
            if len(data) > MAX_ROI_BYTES:
                raise ValueError(f"{path.name} is too large for an ROI file")
            if data[:4] != b'Iout':
                raise ValueError(f"{path.name} is not an ImageJ ROI or ROI zip")
            item = _take(skipped, path.stem, data)
            del data
            if item is not None:
                yield item
            return
        try:
            count = _zip_entry_count(f)
            if count > MAX_ZIP_ENTRIES:
                raise ValueError(f"{path.name} holds {count} entries; at most {MAX_ZIP_ENTRIES} can be imported")
            f.seek(0)
            zf = zipfile.ZipFile(f, 'r')
        except (zipfile.BadZipFile, struct.error, OverflowError, EOFError) as exc:  # a malformed directory is not a 500
            raise ValueError(f"{path.name} is not a ROI zip: {exc}") from exc
        with zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise ValueError(f"{path.name} holds too many entries")
            total = 0
            packed = 0
            for k, info in enumerate(infos):
                if info.is_dir() or not info.filename.lower().endswith('.roi'):
                    continue
                entry = _entry_name(info.filename)
                if info.file_size > MAX_ROI_BYTES:
                    if skipped is not None:
                        skipped.append(f"{entry}: larger than {MAX_ROI_BYTES >> 20} MB")
                    continue
                if total > MAX_ZIP_EXPANSION_BYTES and total > MAX_ZIP_EXPANSION_RATIO * max(1, packed):
                    if skipped is not None:
                        rest = sum(1 for i in infos[k:] if i.filename.lower().endswith('.roi'))
                        skipped.append(f"{rest} ROIs not read: the file expands to more than "
                                       f"{MAX_ZIP_EXPANSION_RATIO} times its size in the zip "
                                       f"(a damaged or hostile file)")
                    break
                if total + info.file_size > MAX_ZIP_TOTAL_BYTES:
                    if skipped is not None:
                        rest = sum(1 for i in infos[k:] if i.filename.lower().endswith('.roi'))
                        skipped.append(f"{rest} ROIs not read: the ROI set is larger than "
                                       f"{MAX_ZIP_TOTAL_BYTES >> 20} MB")
                    break
                try:
                    with zf.open(info) as fh:
                        # Never more than declared (+1 to see a lie): the declared size bounds memory.
                        data = fh.read(info.file_size + 1)
                except OSError:
                    raise
                except Exception as exc:  # noqa: BLE001 - a damaged entry is skipped, never fatal
                    if skipped is not None:
                        skipped.append(f"{entry}: damaged in the zip ({type(exc).__name__}: {exc})")
                    continue
                total += len(data)
                packed += info.compress_size
                if len(data) != info.file_size:
                    if skipped is not None:
                        skipped.append(f"{entry}: its size in the zip is wrong")
                    continue
                item = _take(skipped, entry, data)
                del data                            # released before the next entry is read
                if item is not None:
                    yield item
                    item = None
