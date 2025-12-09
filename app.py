from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import fitz  # PyMuPDF
from PIL import Image
import numpy as np
import io
import math

app = FastAPI()

# Tunable color thresholds
# Purple dot: hue around 270°, decent saturation and value.
PURPLE_H_MIN = 250/360
PURPLE_H_MAX = 295/360
PURPLE_S_MIN = 0.35
PURPLE_V_MIN = 0.45

# Gray track: low saturation, medium value
GRAY_S_MAX = 0.18
GRAY_V_MIN = 0.70  # light gray bar
ROW_SCAN_HALF_HEIGHT = 6   # pixels up/down for row scanning band
MIN_TRACK_PIXELS = 150     # reject short segments

def rgb_to_hsv(arr):
    # arr: HxWx3 in [0..255], return HSV in [0..1]
    arr = arr.astype(np.float32) / 255.0
    r, g, b = arr[...,0], arr[...,1], arr[...,2]
    cmax = np.max(arr, axis=-1)
    cmin = np.min(arr, axis=-1)
    delta = cmax - cmin

    # Hue
    hue = np.zeros_like(cmax)
    mask = delta != 0
    idx = (cmax == r) & mask
    hue[idx] = ( (g[idx]-b[idx]) / delta[idx] ) % 6
    idx = (cmax == g) & mask
    hue[idx] = ( (b[idx]-r[idx]) / delta[idx] ) + 2
    idx = (cmax == b) & mask
    hue[idx] = ( (r[idx]-g[idx]) / delta[idx] ) + 4
    hue = hue / 6.0

    # Saturation
    sat = np.zeros_like(cmax)
    sat[cmax != 0] = delta[cmax != 0] / cmax[cmax != 0]

    val = cmax
    return np.stack([hue, sat, val], axis=-1)

def find_purple_components(hsv):
    h = hsv[...,0]; s = hsv[...,1]; v = hsv[...,2]
    mask = (h >= PURPLE_H_MIN) & (h <= PURPLE_H_MAX) & (s >= PURPLE_S_MIN) & (v >= PURPLE_V_MIN)
    # Connected components via simple labeling
    # We use a fast approach: find coordinates of mask and cluster by proximity.
    ys, xs = np.where(mask)
    if xs.size == 0:
        return []
    pts = np.stack([xs, ys], axis=1)

    # DBSCAN-like simple clustering by radius to group contiguous pixels
    radius = 5
    visited = np.zeros(pts.shape[0], dtype=bool)
    components = []
    for i in range(pts.shape[0]):
        if visited[i]:
            continue
        cx, cy = pts[i]
        cluster = [i]
        visited[i] = True
        # Expand cluster
        changed = True
        while changed:
            changed = False
            for j in range(pts.shape[0]):
                if visited[j]:
                    continue
                xj, yj = pts[j]
                # if close to any point in cluster
                if np.any((np.abs(xj - pts[cluster,0]) <= radius) & (np.abs(yj - pts[cluster,1]) <= radius)):
                    visited[j] = True
                    cluster.append(j)
                    changed = True
        comp_pts = pts[cluster]
        # Reject tiny clusters
        if comp_pts.shape[0] < 25:
            continue
        cx = int(np.median(comp_pts[:,0]))
        cy = int(np.median(comp_pts[:,1]))
        components.append({'x': cx, 'y': cy, 'size': int(comp_pts.shape[0])})
    return components

def find_track_bounds(rgb, y, x_hint):
    h, w, _ = rgb.shape
    y0 = max(0, y-ROW_SCAN_HALF_HEIGHT)
    y1 = min(h, y+ROW_SCAN_HALF_HEIGHT+1)
    band = rgb[y0:y1, :, :]
    hsv_band = rgb_to_hsv(band)
    # Gray mask
    s = hsv_band[...,1]; v = hsv_band[...,2]
    mask_gray = (s <= GRAY_S_MAX) & (v >= GRAY_V_MIN)

    # For each column, count gray pixels in the band. A track will be a long contiguous run.
    counts = mask_gray.sum(axis=0)  # shape (w,)
    # Threshold at at least 60% of band height
    thresh = int(0.6 * (y1 - y0))
    is_track = counts >= thresh

    if not np.any(is_track):
        return None

    # Extract contiguous segments
    segments = []
    start = None
    for x in range(w):
        if is_track[x] and start is None:
            start = x
        elif not is_track[x] and start is not None:
            segments.append((start, x-1))
            start = None
    if start is not None:
        segments.append((start, w-1))

    # Choose segment that contains the dot hint if any, otherwise the widest segment
    chosen = None
    if x_hint is not None:
        for seg in segments:
            if seg[0] <= x_hint <= seg[1]:
                chosen = seg
                break
    if chosen is None:
        chosen = max(segments, key=lambda s: (s[1]-s[0]))

    # Reject too short
    if (chosen[1] - chosen[0]) < MIN_TRACK_PIXELS:
        return None

    return chosen  # (x_min, x_max)

def value_from_bounds(x, x_min, x_max):
    pct = (x - x_min) / (x_max - x_min)
    pct = max(0.0, min(1.0, pct))
    return {
        "percent_0_100": round(pct * 100, 1),
        "unit_0_10": round(pct * 10, 2),
        "unit_-5_5": round(pct * 10 - 5, 2),
        "raw_fraction": round(pct, 4)
    }

@app.post("/extract")
async def extract(pdf: UploadFile = File(...)):
    content = await pdf.read()
    doc = fitz.open(stream=content, filetype="pdf")
    results = []
    for page_index in range(len(doc)):
        # Rasterize page to PNG at 150 dpi. Adjust if needed.
        pix = doc.load_page(page_index).get_pixmap(dpi=150, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes()))
        rgb = np.array(img.convert("RGB"))

        hsv = rgb_to_hsv(rgb)
        dots = find_purple_components(hsv)

        page_rows = []
        for dot in dots:
            bounds = find_track_bounds(rgb, dot['y'], dot['x'])
            if bounds is None:
                continue
            x_min, x_max = bounds
            val = value_from_bounds(dot['x'], x_min, x_max)
            page_rows.append({
                "page": page_index + 1,
                "y": dot['y'],
                "x": dot['x'],
                "track_x_min": int(x_min),
                "track_x_max": int(x_max),
                "values": val,
                "label_left": None,
                "label_right": None
            })
        if page_rows:
            results.extend(page_rows)

    return JSONResponse({"file": pdf.filename, "rows": results})