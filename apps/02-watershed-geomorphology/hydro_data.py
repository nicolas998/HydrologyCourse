"""
Data access for the geomorphology app: USGS gauges (NWIS), watershed boundary
and upstream stream network (NLDI), NHDPlus V2 flowline attributes (USGS
GeoServer) and elevation (USGS 3DEP).

Every request is async. Inside shinylive (Pyodide in the browser) it goes
through the browser's fetch, so each service must allow cross-origin requests;
all of these do. Run normally (`shiny run`), the same functions use urllib in
a worker thread.
"""

import asyncio
import io
import json
import math
import sys
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

IN_BROWSER = sys.platform == "emscripten"

NWIS_SITE_URL = "https://waterservices.usgs.gov/nwis/site/"
NLDI_URL = "https://api.water.usgs.gov/nldi/linked-data"
NHD_WFS_URL = "https://api.water.usgs.gov/geoserver/wmadata/ows"
DEM_URL = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)

SQ_MI_TO_KM2 = 2.58999
MAX_AREA_KM2 = 5000
EARTH_RADIUS_M = 6371008.8

# NHDPlus V2 covers the conterminous US only
US_STATES = {
    "AL": "Alabama", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana",
    "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine",
    "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska",
    "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
    "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

# NHDPlus V2 value-added attributes used by the app
NHD_FIELDS = [
    "comid", "gnis_name", "streamorde", "streamcalc", "divergence", "lengthkm",
    "slope", "minelevsmo", "maxelevsmo", "totdasqkm", "hydroseq", "dnhydroseq",
    "pathlength", "levelpathi", "startflag",
]


class DataError(Exception):
    """A service answered, but without usable data."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

RETRIES = 2  # extra attempts after a network error or a 5xx/429 answer
RETRY_WAIT_S = 2


class _Retryable(Exception):
    pass


async def fetch_bytes(url, params=None, timeout=120, form=None, retries=RETRIES):
    """GET a URL (or POST `form` as a url-encoded body) and return the body as bytes.

    Network errors and server-side errors (5xx, 429) are retried a couple of
    times, because the USGS services occasionally fail for a moment. Other HTTP
    errors (e.g. 404 = no such item) raise DataError straight away.
    """
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    where = url.split("?")[0]
    body = urllib.parse.urlencode(form) if form is not None else None
    form_header = {"Content-Type": "application/x-www-form-urlencoded"}

    async def once():
        if IN_BROWSER:
            from pyodide.http import pyfetch

            try:
                if body is None:
                    resp = await pyfetch(url)
                else:
                    resp = await pyfetch(url, method="POST", body=body, headers=form_header)
            except Exception as e:  # network failure, CORS, ...
                raise _Retryable(f"network error from {where}: {e}") from e
            if resp.status >= 500 or resp.status == 429:
                raise _Retryable(f"HTTP {resp.status} from {where}")
            if not resp.ok:
                raise DataError(f"HTTP {resp.status} from {where}")
            return await resp.bytes()

        def _get():
            req = urllib.request.Request(
                url,
                data=body.encode() if body is not None else None,
                headers={"User-Agent": "hydrology-course-app",
                         **(form_header if body is not None else {})},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()

        try:
            return await asyncio.to_thread(_get)
        except urllib.error.HTTPError as e:
            if e.code >= 500 or e.code == 429:
                raise _Retryable(f"HTTP {e.code} from {where}") from e
            raise DataError(f"HTTP {e.code} from {where}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise _Retryable(f"network error from {where}: {e}") from e

    for attempt in range(retries + 1):
        try:
            return await once()
        except _Retryable as e:
            if attempt == retries:
                raise DataError(f"{e} (tried {retries + 1} times)") from e
            await asyncio.sleep(RETRY_WAIT_S * (attempt + 1))


async def fetch_text(url, params=None, timeout=120, form=None):
    """GET (or POST) a URL and return the body as text (see fetch_bytes)."""
    return (await fetch_bytes(url, params, timeout, form)).decode("utf-8")


def _read_rdb(text):
    """Parse a USGS RDB (tab-separated) table into a DataFrame of strings."""
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame()
    # lines[0] = header, lines[1] = column-format row, lines[2:] = data
    return pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)


# ---------------------------------------------------------------------------
# USGS gauges
# ---------------------------------------------------------------------------

def _sites_table(df):
    area_sq_mi = pd.to_numeric(df["drain_area_va"], errors="coerce")
    area_sq_mi = area_sq_mi.fillna(pd.to_numeric(df["contrib_drain_area_va"], errors="coerce"))
    return pd.DataFrame({
        "site_no": df["site_no"],
        "name": df["station_nm"],
        "lat": pd.to_numeric(df["dec_lat_va"], errors="coerce"),
        "lon": pd.to_numeric(df["dec_long_va"], errors="coerce"),
        "area_km2": area_sq_mi * SQ_MI_TO_KM2,
    })


async def fetch_state_gauges(state_cd):
    """
    Stream gauges in a state with daily discharge records, with their drainage
    area. Columns: site_no, name, lat, lon, area_km2.
    """
    text = await fetch_text(NWIS_SITE_URL, {
        "format": "rdb",
        "stateCd": state_cd,
        "siteType": "ST",
        "hasDataTypeCd": "dv",
        "parameterCd": "00060",
        "siteOutput": "expanded",
        "siteStatus": "all",
    })
    df = _read_rdb(text)
    if df.empty:
        return pd.DataFrame(columns=["site_no", "name", "lat", "lon", "area_km2"])
    out = _sites_table(df).dropna(subset=["lat", "lon"]).drop_duplicates("site_no")
    return out.sort_values("site_no").reset_index(drop=True)


async def fetch_site_info(site_no):
    """Name, location and drainage area (km2, NaN if unknown) of a USGS site."""
    text = await fetch_text(NWIS_SITE_URL, {
        "format": "rdb", "sites": site_no, "siteOutput": "expanded", "siteStatus": "all",
    })
    df = _read_rdb(text)
    if df.empty:
        raise DataError(f"USGS has no site {site_no}.")
    row = _sites_table(df).iloc[0]
    return {
        "site_no": site_no,
        "name": row["name"],
        "lat": float(row["lat"]),
        "lon": float(row["lon"]),
        "area_km2": float(row["area_km2"]) if pd.notna(row["area_km2"]) else float("nan"),
    }


# ---------------------------------------------------------------------------
# Watershed boundary and stream network
# ---------------------------------------------------------------------------

async def fetch_basin(site_no):
    """Drainage basin of a gauge as a GeoJSON FeatureCollection (WGS84)."""
    try:
        text = await fetch_text(
            f"{NLDI_URL}/nwissite/USGS-{site_no}/basin",
            {"simplified": "true", "splitCatchment": "false"},
        )
    except DataError as e:
        raise DataError(
            f"USGS NLDI has no watershed boundary for gauge {site_no} ({e})."
        ) from e
    gj = json.loads(text)
    if not gj.get("features"):
        raise DataError(f"USGS NLDI has no watershed boundary for gauge {site_no}.")
    return gj


async def fetch_network(site_no, chunk=1000):
    """
    NHDPlus V2 flowlines upstream of a gauge with their value-added attributes.

    Geometry comes from the NLDI upstream-with-tributaries navigation; the
    attributes (stream order, length, slope, elevations, topology) from the
    USGS GeoServer NHDPlus layer, requested in chunks of COMIDs. The request is
    a POST because the server rejects URLs longer than about 2,000 characters.

    Returns (DataFrame of attributes, dict comid -> list of [lon, lat]).
    """
    text = await fetch_text(
        f"{NLDI_URL}/nwissite/USGS-{site_no}/navigation/UT/flowlines", {"distance": 9999}
    )
    feats = json.loads(text).get("features", [])
    if not feats:
        raise DataError(f"USGS NLDI has no stream network upstream of gauge {site_no}.")

    geoms = {}
    for f in feats:
        g = f.get("geometry") or {}
        comid = int(f["properties"]["nhdplus_comid"])
        if g.get("type") == "LineString":
            geoms[comid] = g["coordinates"]
        elif g.get("type") == "MultiLineString":
            geoms[comid] = [p for part in g["coordinates"] for p in part]

    comids = sorted(geoms)

    async def attrs(ids):
        txt = await fetch_text(NHD_WFS_URL, form={
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeName": "wmadata:nhdflowline_network",
            "outputFormat": "application/json",
            "propertyName": ",".join(NHD_FIELDS),
            "CQL_FILTER": f"comid IN ({','.join(map(str, ids))})",
        })
        return [f["properties"] for f in json.loads(txt).get("features", [])]

    parts = await asyncio.gather(
        *[attrs(comids[i:i + chunk]) for i in range(0, len(comids), chunk)]
    )
    df = pd.DataFrame([p for part in parts for p in part])
    if df.empty:
        raise DataError("The NHDPlus attribute service returned no flowlines.")
    df = df[NHD_FIELDS].drop_duplicates("comid")
    df["comid"] = df["comid"].astype(int)
    for c in NHD_FIELDS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["gnis_name"] = df["gnis_name"].fillna("")
    return df.reset_index(drop=True), geoms


# ---------------------------------------------------------------------------
# Elevation (USGS 3DEP)
# ---------------------------------------------------------------------------

TERRAIN_TILES_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
DEM_3DEP_WAIT_S = 20  # then fall back to the terrain tiles


async def fetch_dem(bbox, max_pixels=1000, min_res_m=10.0, block=500):
    """
    Elevation grid (m) for a lon/lat bounding box.

    Source: the USGS 3DEP dynamic elevation service, requested in blocks of at
    most `block` x `block` cells (it refuses large single requests) and
    stitched together. If 3DEP fails, the same grid is built from AWS Terrain
    Tiles, which in the US are derived from 3DEP as well.

    Cells are square in degrees: 3DEP silently stretches the extent to make
    them so, which would misplace the grid if we asked for anything else. The
    box is therefore grown to a whole number of cells. The cell size is the
    finest of about 10 m (3DEP 1/3 arc-second) or whatever keeps the grid
    within max_pixels on its longer side.

    Returns dict: z (2-D, NaN where missing; row 0 = north), lon and lat of
    cell centres, cell size dx_m (east-west) and dy_m (north-south), source.
    """
    west, south, east, north = bbox
    m_per_deg = math.radians(1) * EARTH_RADIUS_M  # north-south metres per degree
    cell = max(min_res_m / m_per_deg, max(east - west, north - south) / max_pixels)
    nx = max(2, math.ceil((east - west) / cell))
    ny = max(2, math.ceil((north - south) / cell))
    north = south + ny * cell
    lon = west + cell * (np.arange(nx) + 0.5)
    lat = north - cell * (np.arange(ny) + 0.5)

    try:
        # 3DEP is sometimes slow or answers 502; don't keep students waiting
        z = await asyncio.wait_for(_dem_3dep(west, north, cell, nx, ny, block), DEM_3DEP_WAIT_S)
        source = "USGS 3DEP"
    except Exception:
        z = await _dem_terrain_tiles(lon, lat, cell * m_per_deg)
        source = "AWS Terrain Tiles (from 3DEP)"

    lat0 = math.radians((south + north) / 2)
    return {
        "z": z,
        "lon": lon,
        "lat": lat,
        "dx_m": cell * m_per_deg * math.cos(lat0),
        "dy_m": cell * m_per_deg,
        "source": source,
    }


async def _dem_3dep(west, north, cell, nx, ny, block):
    from PIL import Image

    async def one(c0, r0, w, h):
        x0, y1 = west + c0 * cell, north - r0 * cell
        raw = await fetch_bytes(DEM_URL, {
            "bbox": f"{x0},{y1 - h * cell},{x0 + w * cell},{y1}",
            "bboxSR": 4326,
            "imageSR": 4326,
            "size": f"{w},{h}",
            "format": "tiff",
            "pixelType": "F32",
            "noData": -9999,
            "interpolation": "RSP_BilinearInterpolation",
            "f": "image",
        }, retries=0)
        z = np.array(Image.open(io.BytesIO(raw)), dtype=np.float32)
        if z.shape != (h, w):
            raise DataError(f"3DEP returned a {z.shape} block instead of {(h, w)}.")
        return r0, c0, z

    jobs = [one(c0, r0, min(block, nx - c0), min(block, ny - r0))
            for r0 in range(0, ny, block) for c0 in range(0, nx, block)]
    z = np.full((ny, nx), np.nan, dtype=np.float32)
    for r0, c0, part in await asyncio.gather(*jobs):
        z[r0:r0 + part.shape[0], c0:c0 + part.shape[1]] = part
    z[z < -1000] = np.nan
    return z


async def _dem_terrain_tiles(lon, lat, cell_m):
    """Resample AWS Terrain Tiles (Web Mercator PNGs, 'terrarium' encoding) to a lon/lat grid."""
    from PIL import Image

    lat_mid = math.radians(float(lat.mean()))
    # finest zoom whose pixels are no larger than the grid cells (max 14)
    zoom = 14
    while zoom > 1 and 156543.03 * math.cos(lat_mid) / 2**(zoom - 1) <= cell_m:
        zoom -= 1
    n = 2**zoom

    def px(lo):  # global pixel column of longitudes
        return (np.asarray(lo) + 180) / 360 * n * 256

    def py(la):  # global pixel row of latitudes
        r = np.radians(np.asarray(la))
        return (1 - np.log(np.tan(r) + 1 / np.cos(r)) / math.pi) / 2 * n * 256

    gx, gy = px(lon), py(lat)
    tx0, tx1 = int(gx.min() // 256), int(gx.max() // 256)
    ty0, ty1 = int(gy.min() // 256), int(gy.max() // 256)

    async def tile(tx, ty):
        raw = await fetch_bytes(TERRAIN_TILES_URL.format(z=zoom, x=tx, y=ty))
        rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)
        return tx, ty, rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768

    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256), dtype=np.float32)
    tiles = await asyncio.gather(*[tile(tx, ty) for ty in range(ty0, ty1 + 1)
                                   for tx in range(tx0, tx1 + 1)])
    for tx, ty, elev in tiles:
        mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = elev

    # bilinear interpolation at the grid cell centres (pixel centres sit at +0.5)
    fx = np.clip(gx - tx0 * 256 - 0.5, 0, mosaic.shape[1] - 1.001)
    fy = np.clip(gy - ty0 * 256 - 0.5, 0, mosaic.shape[0] - 1.001)
    x0, y0 = fx.astype(int), fy.astype(int)
    wx, wy = (fx - x0)[None, :], (fy - y0)[:, None]
    a, b = mosaic[y0][:, x0], mosaic[y0][:, x0 + 1]
    c, d = mosaic[y0 + 1][:, x0], mosaic[y0 + 1][:, x0 + 1]
    return ((1 - wy) * ((1 - wx) * a + wx * b) + wy * ((1 - wx) * c + wx * d)).astype(np.float32)
