"""
Geomorphological properties of a watershed from its boundary (GeoJSON), its
NHDPlus V2 stream network and a 3DEP elevation grid.

Kept deliberately simple and readable: each function implements one textbook
definition so students can follow the code.
"""

import math

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

EARTH_RADIUS_KM = 6371.0088


# ---------------------------------------------------------------------------
# Geometry helpers (local equirectangular projection, fine for < 5,000 km2)
# ---------------------------------------------------------------------------

def polygons(geojson):
    """Polygons (lists of rings of [lon, lat]) of a FeatureCollection."""
    out = []
    for feat in geojson.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") == "Polygon":
            out.append(geom["coordinates"])
        elif geom.get("type") == "MultiPolygon":
            out.extend(geom["coordinates"])
    return out


def bbox(geojson, pad=0.05):
    """(west, south, east, north) of the polygons, padded by a fraction of the size."""
    pts = np.array([p for poly in polygons(geojson) for p in poly[0]])
    w, s = pts.min(axis=0)
    e, n = pts.max(axis=0)
    dx, dy = (e - w) * pad, (n - s) * pad
    return w - dx, s - dy, e + dx, n + dy


def to_km(lon, lat, lat0):
    """Lon/lat (deg) to x/y (km) in an equirectangular projection centred at lat0."""
    k = math.radians(1) * EARTH_RADIUS_KM
    return np.asarray(lon) * k * math.cos(math.radians(lat0)), np.asarray(lat) * k


def _ring_area_perimeter(x, y):
    area = 0.5 * (np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))
    perim = np.hypot(np.diff(x), np.diff(y)).sum()
    return abs(area), perim


def basin_shape(geojson, outlet_lon, outlet_lat):
    """
    Area (km2), perimeter (km), basin length (km) and the classic shape indices:
      circularity ratio Rc = 4 pi A / P^2   (1 for a circle)
      elongation ratio  Re = D / Lb, D = diameter of a circle of area A (1 for a circle)
      form factor       Ff = A / Lb^2
    Basin length Lb is taken as the longest straight line from the outlet to the divide.
    """
    polys = polygons(geojson)
    lats = [p[1] for poly in polys for p in poly[0]]
    lat0 = (min(lats) + max(lats)) / 2
    area = perim = 0.0
    far = 0.0
    ox, oy = to_km(outlet_lon, outlet_lat, lat0)
    for poly in polys:
        for i, ring in enumerate(poly):
            r = np.asarray(ring)
            x, y = to_km(r[:, 0], r[:, 1], lat0)
            a, p = _ring_area_perimeter(x, y)
            area += a if i == 0 else -a
            perim += p
            if i == 0:
                far = max(far, np.hypot(x - ox, y - oy).max())
    return {
        "area": area,
        "perimeter": perim,
        "length": far,
        "circularity": 4 * math.pi * area / perim**2,
        "elongation": 2 * math.sqrt(area / math.pi) / far,
        "form_factor": area / far**2,
    }


def basin_mask(geojson, lon, lat):
    """Boolean grid (rows = lat, cols = lon): True for cell centres inside the basin."""
    xx, yy = np.meshgrid(lon, lat)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    mask = np.zeros(len(pts), dtype=bool)
    for poly in polygons(geojson):
        inside = MplPath(poly[0]).contains_points(pts)
        for hole in poly[1:]:
            inside &= ~MplPath(hole).contains_points(pts)
        mask |= inside
    return mask.reshape(xx.shape)


# ---------------------------------------------------------------------------
# Terrain: slope, relief, hypsometry, contours
# ---------------------------------------------------------------------------

def slope_degrees(dem):
    """Terrain slope (degrees) from centred finite differences of the elevation grid."""
    dzdy, dzdx = np.gradient(dem["z"], dem["dy_m"], dem["dx_m"])
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def hypsometry(z_basin, n=200):
    """
    Hypsometric curve: relative area a/A above each relative height h/H, with
    h measured from the lowest point and H the basin relief.
    The hypsometric integral HI = (mean - min) / (max - min) is the area under it.
    """
    z = np.sort(z_basin[np.isfinite(z_basin)])[::-1]
    zmin, zmax = z[-1], z[0]
    rel_area = np.arange(1, len(z) + 1) / len(z)
    rel_h = (z - zmin) / (zmax - zmin)
    idx = np.linspace(0, len(z) - 1, n).astype(int)
    return {
        "rel_area": np.r_[0, rel_area[idx]],
        "rel_height": np.r_[1, rel_h[idx]],
        "hi": (z.mean() - zmin) / (zmax - zmin),
        "zmin": zmin,
        "zmax": zmax,
        "zmean": z.mean(),
    }


def nice_interval(relief_m, target=15):
    """A round contour interval giving roughly `target` contours over the relief."""
    raw = max(relief_m, 1) / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def contour_geojson(dem, interval, max_cells=300):
    """Contour lines of the elevation grid as a GeoJSON FeatureCollection (lon/lat)."""
    import contourpy

    z = dem["z"]
    step = max(1, math.ceil(max(z.shape) / max_cells))  # coarser grid = lighter map layer
    z, lon, lat = z[::step, ::step], dem["lon"][::step], dem["lat"][::step]
    lo = math.ceil(np.nanmin(z) / interval) * interval
    hi = math.floor(np.nanmax(z) / interval) * interval
    gen = contourpy.contour_generator(lon, lat, z)
    features = []
    for level in np.arange(lo, hi + interval / 2, interval):
        lines = [ln.round(4).tolist() for ln in gen.lines(level) if len(ln) > 2]
        if lines:
            features.append({
                "type": "Feature",
                "properties": {"elev": float(level),
                               "major": bool(round(level / interval) % 5 == 0)},
                "geometry": {"type": "MultiLineString", "coordinates": lines},
            })
    return {"type": "FeatureCollection", "features": features}


# ---------------------------------------------------------------------------
# Stream network
# ---------------------------------------------------------------------------

def prepare_network(df):
    """
    Clean the NHDPlus flowlines and add the distance of each segment to the
    watershed outlet.

    - Minor divergences (streamcalc = 0) are dropped so the network is a tree.
    - The outlet is the most downstream segment (smallest hydroseq).
    - pathlength is the NHDPlus distance (km) from a segment's downstream end to
      the sea; subtracting the outlet's value gives the distance to the outlet.
    """
    net = df[(df["streamcalc"] > 0) & (df["lengthkm"] > 0)].copy()
    outlet = net.loc[net["hydroseq"].idxmin()]
    net["d_down"] = net["pathlength"] - outlet["pathlength"]  # km, downstream end
    net["d_up"] = net["d_down"] + net["lengthkm"]  # km, upstream end
    net["order"] = net["streamorde"].astype(int)
    net["elev_down"] = net["minelevsmo"] / 100  # cm -> m
    net["elev_up"] = net["maxelevsmo"] / 100
    net.attrs["outlet_comid"] = int(outlet["comid"])
    net.attrs["outlet_levelpath"] = outlet["levelpathi"]
    return net.reset_index(drop=True)


def strahler_streams(net):
    """
    Group segments into Strahler streams: a stream of order w starts where two
    streams of order w-1 meet (or at a source, for w = 1) and continues
    downstream while the order stays w. NHDPlus also splits streams at other
    points, so counting segments would overcount streams.

    Returns one row per stream: order, length (km), drainage area at its
    downstream end (km2), mean channel slope (m/m, length-weighted).
    """
    by_hs = net.set_index("hydroseq")
    upstream_orders = net.groupby("dnhydroseq")["order"].apply(set)

    rows = []
    for hs, seg in by_hs.iterrows():
        w = seg["order"]
        ups = upstream_orders.get(hs, set())
        if w in ups:
            continue  # continuation of a stream that started further upstream
        length = slope_len = 0.0
        cur = seg
        while True:
            length += cur["lengthkm"]
            slope_len += max(cur["slope"], 0) * cur["lengthkm"]
            nxt = cur["dnhydroseq"]
            if nxt not in by_hs.index or by_hs.at[nxt, "order"] != w:
                break
            cur = by_hs.loc[nxt]
        rows.append({"order": w, "length": length, "area": cur["totdasqkm"],
                     "slope": slope_len / length if length else np.nan})
    return pd.DataFrame(rows)


def horton(streams):
    """
    Horton's laws: per order w, number of streams N, mean length L, mean area A
    and mean slope S, and the ratios from a straight-line fit of log10(value)
    against order:
      bifurcation ratio RB = N(w) / N(w+1)
      length ratio      RL = L(w+1) / L(w)
      area ratio        RA = A(w+1) / A(w)
      slope ratio       RS = S(w) / S(w+1)
    """
    t = streams.groupby("order").agg(
        N=("length", "size"),
        L=("length", "mean"),
        L_total=("length", "sum"),
        A=("area", "mean"),
        S=("slope", "mean"),
    ).reset_index()

    def fit(tab, col, inverse=False):
        ok = tab[col] > 0
        if ok.sum() < 2:
            return np.nan
        b = np.polyfit(tab.loc[ok, "order"], np.log10(tab.loc[ok, col]), 1)[0]
        return 10 ** (-b if inverse else b)

    # The highest-order stream is cut short at the gauge, so its length is left
    # out of the length-ratio fit (its drainage area, the whole basin, is exact).
    inner = t[t["order"] < t["order"].max()] if len(t) > 2 else t
    ratios = {
        "RB": fit(t, "N", inverse=True),
        "RL": fit(inner, "L"),
        "RA": fit(t, "A"),
        "RS": fit(t, "S", inverse=True),
    }
    return t, ratios


def width_function(net, n_bins=40):
    """
    Width function W(x): the number of channels at flow distance x from the
    outlet. Each segment covers [d_down, d_up]; its length is shared among the
    distance bins it overlaps, and dividing by the bin width gives a count.
    """
    edges = np.linspace(0, net["d_up"].max(), n_bins + 1)
    w = np.zeros(n_bins)
    for d0, d1 in zip(net["d_down"], net["d_up"]):
        overlap = np.clip(np.minimum(edges[1:], d1) - np.maximum(edges[:-1], d0), 0, None)
        w += overlap
    width = w / np.diff(edges)
    return {"x": (edges[:-1] + edges[1:]) / 2, "edges": edges, "W": width}


def main_stem(net):
    """Longitudinal profile of the main stem (the outlet's NHDPlus level path)."""
    ms = net[net["levelpathi"] == net.attrs["outlet_levelpath"]].sort_values("d_down")
    x = np.r_[ms["d_down"].to_numpy(), ms["d_up"].iloc[-1]]
    z = np.r_[ms["elev_down"].to_numpy(), ms["elev_up"].iloc[-1]]
    named = ms[ms["gnis_name"] != ""].groupby("gnis_name")["lengthkm"].sum()
    return {"x": x, "z": z, "length": float(ms["lengthkm"].sum()),
            "name": named.idxmax() if len(named) else ""}  # name covering most length


# ---------------------------------------------------------------------------
# Time of concentration
# ---------------------------------------------------------------------------
# Units: A in km², L (main channel length) in km, S (main channel slope,
# drop / length) in m/m, Hm (mean basin elevation above the outlet) in m.
# Every equation returns Tc in hours. Forms follow the compilation of
# Silveira (2005, RBRH 10(1)), except Giandotti (original form with Hm) and
# Bransby-Williams (Australian Rainfall & Runoff form, converted to hours).

TC_GROUPS = {
    "LS": "length and slope",
    "A": "area and slope",
    "ALS": "area, length and slope / relief",
    "cover": "+ land cover (CN or C)",
    "free": "user-defined",
}


def _scs_storage_mm(cn):
    return 25400 / cn - 254


TC_EQUATIONS = [
    # key, name, formula (hours), developed for, group, function(p)
    ("kirpich", "Kirpich (1940)", "0.0663 L^0.77 S^-0.385",
     "Small agricultural watersheds in Tennessee (< 0.5 km²)", "LS",
     lambda p: 0.0663 * p["L"] ** 0.77 * p["S"] ** -0.385),
    ("scs", "SCS lag (1972)", "0.057 (1000/CN − 9)^0.7 L^0.8 S^-0.5",
     "Rural watersheds up to about 8 km²; Tc = lag / 0.6", "cover",
     lambda p: 0.057 * (1000 / p["CN"] - 9) ** 0.7 * p["L"] ** 0.8 * p["S"] ** -0.5),
    ("bransby", "Bransby-Williams (1922)", "0.243 L A^-0.1 S^-0.2",
     "Rural catchments; widely used in Australia and the UK", "ALS",
     lambda p: 14.6 / 60 * p["L"] * p["A"] ** -0.1 * p["S"] ** -0.2),
    ("giandotti", "Giandotti (1934)", "(4 √A + 1.5 L) / (0.8 √Hm)",
     "Italian mountain basins, about 170 to 70,000 km²", "ALS",
     lambda p: (4 * p["A"] ** 0.5 + 1.5 * p["L"]) / (0.8 * p["Hm"] ** 0.5)),
    ("faa", "FAA (1970)", "0.37 (1.1 − C) L^0.5 S^-0.333",
     "Overland flow on airfields and small urban surfaces", "cover",
     lambda p: 0.37 * (1.1 - p["C"]) * p["L"] ** 0.5 * p["S"] ** -0.333),
    ("simas", "Simas-Hawkins (1996)", "0.322 A^0.594 L^-0.594 S^-0.150 S_SCS^0.313",
     "Small US watersheds; S_SCS = 25400/CN − 254 (mm)", "cover",
     lambda p: (0.322 * p["A"] ** 0.594 * p["L"] ** -0.594 * p["S"] ** -0.150
                * _scs_storage_mm(p["CN"]) ** 0.313)),
    ("ventura", "Ventura", "0.127 √(A / S)",
     "Italian basins; uses only area and slope", "A",
     lambda p: 0.127 * (p["A"] / p["S"]) ** 0.5),
    ("pasini", "Pasini (1914)", "0.107 (A L)^(1/3) S^-0.5",
     "Italian rural basins", "ALS",
     lambda p: 0.107 * (p["A"] * p["L"]) ** (1 / 3) * p["S"] ** -0.5),
    ("johnstone", "Johnstone & Cross (1949)", "0.462 L^0.5 S^-0.25",
     "Basins of 65 to 4,200 km² in Ohio (Scioto and Sandusky rivers)", "LS",
     lambda p: 0.462 * p["L"] ** 0.5 * p["S"] ** -0.25),
    ("carter", "Carter (1961)", "0.0977 L^0.6 S^-0.3",
     "Partly urbanised basins under 21 km² near Washington, DC", "LS",
     lambda p: 0.0977 * p["L"] ** 0.6 * p["S"] ** -0.3),
    ("chow", "Ven te Chow (1962)", "0.160 L^0.64 S^-0.32",
     "Small rural watersheds in the US (0.01 to 18.5 km²)", "LS",
     lambda p: 0.160 * p["L"] ** 0.64 * p["S"] ** -0.32),
    ("corps", "Corps of Engineers", "0.191 L^0.76 S^-0.19",
     "US Army Corps of Engineers; rural basins", "LS",
     lambda p: 0.191 * p["L"] ** 0.76 * p["S"] ** -0.19),
    ("dooge", "Dooge (1956)", "0.365 A^0.41 S^-0.17",
     "Rural basins in Ireland, 140 to 930 km²", "A",
     lambda p: 0.365 * p["A"] ** 0.41 * p["S"] ** -0.17),
]


def concentration_times(A, L, S, Hm, CN, C, c_free, a_free):
    """Tc (hours) from every equation, plus the user's Tc = c A^a."""
    p = {"A": A, "L": L, "S": S, "Hm": Hm, "CN": CN, "C": C}
    rows = []
    for key, name, formula, origin, group, fn in TC_EQUATIONS:
        try:
            tc = float(fn(p))
        except (ZeroDivisionError, ValueError, OverflowError):
            tc = float("nan")
        rows.append((key, name, formula, origin, group, tc))
    rows.append(("free", "Your equation", f"{c_free:g} A^{a_free:g}",
                 "Defined by you", "free", float(c_free * A ** a_free)))
    df = pd.DataFrame(rows, columns=["key", "name", "formula", "origin", "group", "tc_h"])
    df.loc[~np.isfinite(df["tc_h"]) | (df["tc_h"] <= 0), "tc_h"] = np.nan
    return df
