"""
Data access for the app: USGS gauges and daily streamflow (NWIS), watershed
boundaries (NLDI) and daily meteorology (NASA POWER).

Every request is async. Inside shinylive (Pyodide in the browser) it goes
through the browser's fetch, so each service must allow cross-origin requests;
all four used here do. Run normally (`shiny run`), the same functions use
urllib in a worker thread.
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
NWIS_DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
NLDI_URL = "https://api.water.usgs.gov/nldi/linked-data"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

SQ_MI_TO_KM2 = 2.58999
CFS_TO_CMS = 0.0283168
POWER_FIRST_YEAR = 1981

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware",
    "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii",
    "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
    "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

# Short column names used throughout the app, and their display labels
MET_LABELS = {
    "precip": "Precipitation (mm/day)",
    "tmax": "Max temperature (°C)",
    "tmin": "Min temperature (°C)",
    "rh": "Relative humidity (%)",
    "wind": "Wind speed at 2 m (m/s)",
    "rs": "Solar radiation (MJ/m²/day)",
    "ps": "Surface pressure (kPa)",
}
_POWER_PARAMS = {
    "PRECTOTCORR": "precip",
    "T2M_MAX": "tmax",
    "T2M_MIN": "tmin",
    "RH2M": "rh",
    "WS2M": "wind",
    "ALLSKY_SFC_SW_DWN": "rs",
    "PS": "ps",
}


class DataError(Exception):
    """A service answered, but without usable data."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

RETRIES = 2  # extra attempts after a network error or a 5xx/429 answer
RETRY_WAIT_S = 2


class _Retryable(Exception):
    pass


async def fetch_bytes(url, params=None, timeout=120):
    """GET a URL and return the body as bytes.

    Network errors and server-side errors (5xx, 429) are retried a couple of
    times, because the USGS services occasionally fail for a moment. Other HTTP
    errors (e.g. 404 = no such item) raise DataError straight away.
    """
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    where = url.split("?")[0]

    async def once():
        if IN_BROWSER:
            from pyodide.http import pyfetch

            try:
                resp = await pyfetch(url)
            except Exception as e:  # network failure, CORS, ...
                raise _Retryable(f"network error from {where}: {e}") from e
            if resp.status >= 500 or resp.status == 429:
                raise _Retryable(f"HTTP {resp.status} from {where}")
            if not resp.ok:
                raise DataError(f"HTTP {resp.status} from {where}")
            return await resp.bytes()

        def _get():
            req = urllib.request.Request(url, headers={"User-Agent": "hydrology-course-app"})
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

    for attempt in range(RETRIES + 1):
        try:
            return await once()
        except _Retryable as e:
            if attempt == RETRIES:
                raise DataError(f"{e} (tried {RETRIES + 1} times)") from e
            await asyncio.sleep(RETRY_WAIT_S * (attempt + 1))


async def fetch_text(url, params=None, timeout=120):
    """GET a URL and return the body as text (see fetch_bytes)."""
    return (await fetch_bytes(url, params, timeout)).decode("utf-8")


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

async def fetch_state_gauges(state_cd):
    """Stream gauges in a state that have daily mean discharge (see fetch_gauge_catalog)."""
    return await fetch_gauge_catalog(stateCd=state_cd, siteType="ST")


async def fetch_gauge_catalog(**selector):
    """
    Gauges with daily mean discharge and their period of record, for an NWIS
    site selector such as stateCd="FL" or sites="02249500".
    Returns columns: site_no, name, lat, lon, begin, end, count, years.
    """
    text = await fetch_text(NWIS_SITE_URL, {
        "format": "rdb",
        **selector,
        "hasDataTypeCd": "dv",
        "parameterCd": "00060",
        "seriesCatalogOutput": "true",
        "outputDataTypeCd": "dv",
        "siteStatus": "all",
    })
    df = _read_rdb(text)
    if df.empty:
        return pd.DataFrame(
            columns=["site_no", "name", "lat", "lon", "begin", "end", "count", "years"]
        )

    df = df[(df["parm_cd"] == "00060") & (df["stat_cd"] == "00003")]
    out = pd.DataFrame({
        "site_no": df["site_no"],
        "name": df["station_nm"],
        "lat": pd.to_numeric(df["dec_lat_va"], errors="coerce"),
        "lon": pd.to_numeric(df["dec_long_va"], errors="coerce"),
        "begin": pd.to_datetime(df["begin_date"], errors="coerce"),
        "end": pd.to_datetime(df["end_date"], errors="coerce"),
        "count": pd.to_numeric(df["count_nu"], errors="coerce"),
    }).dropna(subset=["lat", "lon", "begin", "end"])
    out["years"] = (out["count"] / 365.25).round(1)
    # A gauge can appear twice (e.g. two time series); keep the longest record
    out = out.sort_values("count", ascending=False).drop_duplicates("site_no")
    return out.sort_values("site_no").reset_index(drop=True)


async def fetch_site_info(site_no):
    """Name, location and drainage area (km2, NaN if unknown) of a USGS site."""
    text = await fetch_text(NWIS_SITE_URL, {
        "format": "rdb", "sites": site_no, "siteOutput": "expanded", "siteStatus": "all",
    })
    df = _read_rdb(text)
    if df.empty:
        raise DataError(f"USGS has no site {site_no}.")
    row = df.iloc[0]

    area_sq_mi = pd.to_numeric(row.get("drain_area_va"), errors="coerce")
    if pd.isna(area_sq_mi):
        area_sq_mi = pd.to_numeric(row.get("contrib_drain_area_va"), errors="coerce")

    return {
        "site_no": site_no,
        "name": row["station_nm"],
        "lat": float(row["dec_lat_va"]),
        "lon": float(row["dec_long_va"]),
        "state": row.get("state_cd"),
        "huc": row.get("huc_cd"),
        "area_km2": float(area_sq_mi) * SQ_MI_TO_KM2 if pd.notna(area_sq_mi) else float("nan"),
    }


async def fetch_streamflow(site_no, start, end):
    """Daily mean discharge (m3/s) as a Series indexed by date."""
    text = await fetch_text(NWIS_DV_URL, {
        "format": "json",
        "sites": site_no,
        "startDT": start,
        "endDT": end,
        "parameterCd": "00060",
        "statCd": "00003",
        "siteStatus": "all",
    })
    series = json.loads(text).get("value", {}).get("timeSeries", [])
    records = []
    for ts in series:
        for block in ts.get("values", []):
            for v in block.get("value", []):
                records.append((v["dateTime"][:10], v["value"]))
    if not records:
        raise DataError(f"No daily streamflow for gauge {site_no} between {start} and {end}.")

    df = pd.DataFrame(records, columns=["date", "q"])
    df["date"] = pd.to_datetime(df["date"])
    df["q"] = pd.to_numeric(df["q"], errors="coerce")
    df.loc[df["q"] < 0, "q"] = np.nan  # -999999 = ice / equipment problems
    q = df.groupby("date")["q"].mean() * CFS_TO_CMS
    q.name = "flow"
    return q


# ---------------------------------------------------------------------------
# Watershed boundary (NLDI)
# ---------------------------------------------------------------------------

async def fetch_basin(site_no, simplified=True):
    """Drainage basin of a gauge as a GeoJSON FeatureCollection (WGS84)."""
    try:
        text = await fetch_text(
            f"{NLDI_URL}/nwissite/USGS-{site_no}/basin",
            {"simplified": str(simplified).lower(), "splitCatchment": "false"},
        )
    except DataError as e:
        raise DataError(f"NLDI has no basin for gauge {site_no} ({e}).") from e
    gj = json.loads(text)
    if not gj.get("features"):
        raise DataError(f"NLDI has no basin for gauge {site_no}.")
    gj["features"][0].setdefault("properties", {})["site_no"] = site_no
    return gj


def _polygons(geojson):
    """Yield polygons (lists of rings of [lon, lat]) from a FeatureCollection."""
    for feat in geojson.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") == "Polygon":
            yield geom["coordinates"]
        elif geom.get("type") == "MultiPolygon":
            yield from geom["coordinates"]


def _ring_area_centroid(ring, lat0):
    """Signed area (km2) and centroid (x, y in km) of a ring, equirectangular at lat0."""
    r = 6371.0088
    k = math.cos(math.radians(lat0))
    xs = [math.radians(p[0]) * r * k for p in ring]
    ys = [math.radians(p[1]) * r for p in ring]
    a = cx = cy = 0.0
    for i in range(len(ring) - 1):
        cross = xs[i] * ys[i + 1] - xs[i + 1] * ys[i]
        a += cross
        cx += (xs[i] + xs[i + 1]) * cross
        cy += (ys[i] + ys[i + 1]) * cross
    a /= 2
    if a == 0:
        return 0.0, xs[0], ys[0]
    return a, cx / (6 * a), cy / (6 * a)


def basin_area_and_centroid(geojson):
    """
    Approximate area (km2) and area-weighted centroid (lat, lon) of a basin.
    Uses a local equirectangular projection: accurate to well under 1 % for
    basins of the size gauged by USGS.
    """
    polys = list(_polygons(geojson))
    if not polys:
        return float("nan"), None
    lats = [p[1] for poly in polys for p in poly[0]]
    lat0 = (min(lats) + max(lats)) / 2

    total = sx = sy = 0.0
    for poly in polys:
        for i, ring in enumerate(poly):
            a, cx, cy = _ring_area_centroid(ring, lat0)
            a = abs(a) if i == 0 else -abs(a)  # holes subtract
            total += a
            sx += a * cx
            sy += a * cy
    r = 6371.0088
    k = math.cos(math.radians(lat0))
    lat = math.degrees(sy / total / r)
    lon = math.degrees(sx / total / (r * k))
    return total, (lat, lon)


# ---------------------------------------------------------------------------
# NASA POWER meteorology
# ---------------------------------------------------------------------------

async def fetch_nasa_power(lat, lon, start, end):
    """
    Daily meteorology at a point from NASA POWER (MERRA-2 / satellite based,
    about 0.5 deg resolution). Returns columns named as in MET_LABELS.
    start, end: 'YYYY-MM-DD'.
    """
    text = await fetch_text(POWER_URL, {
        "parameters": ",".join(_POWER_PARAMS),
        "community": "AG",
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start": start.replace("-", ""),
        "end": end.replace("-", ""),
        "format": "JSON",
    })
    data = json.loads(text)
    try:
        params = data["properties"]["parameter"]
    except KeyError as e:
        msg = data.get("messages") or data.get("message") or "unexpected response"
        raise DataError(f"NASA POWER: {msg}") from e

    df = pd.DataFrame({short: pd.Series(params[long]) for long, short in _POWER_PARAMS.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "date"
    df = df.astype(float).where(lambda d: d > -990)  # -999 = missing
    return df[list(MET_LABELS)]
