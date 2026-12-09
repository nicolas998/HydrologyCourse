"""
App 2 - Watershed geomorphology

Pick a USGS gauge (watersheds up to 5,000 km2) and explore the form of its
watershed: Strahler stream order and Horton's laws, relief and slope, the
hypsometric curve, the width function and the time of concentration (13
empirical equations plus one of your own), computed from the NHDPlus stream
network and USGS 3DEP elevation.

Runs entirely in the browser with shinylive; also runs with `shiny run app.py`.
"""

import asyncio
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps, colors
from matplotlib.collections import LineCollection
from shiny import App, reactive, render, req, ui

import geomorph as gm
import hydro_data as hd

HERE = Path(__file__).parent
DEFAULT_STATE = "NC"
DEFAULT_SITE = "03439000"  # French Broad River at Rosman, NC (~176 km2)

plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.autolayout": True,
})
ORDER_CMAP = colormaps["Blues"]
DIST_CMAP = colormaps["viridis_r"]
TC_COLORS = {"LS": "#1f77b4", "A": "#2ca02c", "ALS": "#9467bd", "cover": "#ff7f0e",
             "free": "#d62728"}


def order_color(order, max_order):
    return colors.to_hex(ORDER_CMAP(0.35 + 0.65 * (order - 1) / max(max_order - 1, 1)))


def order_width(order):
    return 0.8 + 0.9 * order


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def step(n, title):
    return ui.tags.h6(ui.tags.span(str(n), class_="step-badge"), title, class_="step-title")


def concept(*children):
    """Short definition shown under a plot."""
    return ui.div(*children, class_="concept small")


sidebar = ui.sidebar(
    step(1, "Choose a gauge"),
    ui.input_select("state", "State", choices=hd.US_STATES, selected=DEFAULT_STATE),
    ui.input_slider("area_range", "Drainage area (km²)", 0, hd.MAX_AREA_KM2, (10, hd.MAX_AREA_KM2),
                    step=10, ticks=False),
    ui.layout_columns(
        ui.input_text("site_text", None, placeholder="…or type a gauge no."),
        ui.input_action_button("site_go", "Go", class_="btn-outline-primary"),
        col_widths=(8, 4),
        gap="0.5rem",
    ),
    ui.output_ui("site_summary"),
    ui.output_ui("status_line"),
    step(2, "Map layers"),
    ui.input_radio_buttons("color_by", "Colour the stream network by",
                           {"order": "Strahler order", "distance": "Distance to the outlet"}),
    ui.input_switch("show_contours", "Contour lines (from 3DEP)", value=True),
    ui.input_select("contour_interval", "Contour interval",
                    {"auto": "Automatic", "10": "10 m", "20": "20 m", "50": "50 m",
                     "100": "100 m", "200": "200 m"}),
    step(3, "Width function"),
    ui.input_slider("wf_bins", "Number of distance bins", 10, 80, 30, step=5, ticks=False),
    step(4, "Concentration time"),
    ui.input_slider("cn", "Curve number CN (SCS lag, Simas-Hawkins)", 30, 98, 70, ticks=False),
    ui.input_slider("runoff_c", "Runoff coefficient C (FAA)", 0.05, 0.95, 0.3, step=0.05,
                    ticks=False),
    ui.tags.label("Your equation: Tc [h] = c · A^α  (A in km²)", class_="form-label small"),
    ui.layout_columns(
        ui.input_numeric("free_c", "c", 0.3, min=0, step=0.05),
        ui.input_numeric("free_a", "α", 0.5, step=0.05),
        col_widths=(6, 6),
        gap="0.5rem",
    ),
    width=320,
    open="always",
)

tab_map = ui.nav_panel(
    "Watershed & network",
    ui.layout_columns(
        ui.card(ui.div(id="gauge_map", style="height: 620px;"), full_screen=True, class_="p-0"),
        ui.card(ui.card_header("Selected watershed"), ui.output_ui("site_card")),
        col_widths=(8, 4),
    ),
    ui.include_js(HERE / "map.js"),
    value="map",
)

app_ui = ui.page_sidebar(
    sidebar,
    ui.navset_card_underline(
        tab_map,
        ui.nav_panel("Stream order", ui.output_ui("order_tab"), value="order"),
        ui.nav_panel("Relief & slope", ui.output_ui("relief_tab"), value="relief"),
        ui.nav_panel("Hypsometric curve", ui.output_ui("hypso_tab"), value="hypso"),
        ui.nav_panel("Width function", ui.output_ui("width_tab"), value="width"),
        ui.nav_panel("Concentration time", ui.output_ui("tc_tab"), value="tc"),
        id="tabs",
    ),
    ui.head_content(
        ui.tags.link(rel="stylesheet", href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"),
        ui.tags.script(src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"),
        ui.tags.style("""
            .step-title { margin: 0.75rem 0 0.25rem; font-weight: 600; }
            .step-badge { display: inline-block; width: 1.4rem; height: 1.4rem;
                          margin-right: 0.4rem; border-radius: 50%; text-align: center;
                          line-height: 1.4rem; font-size: 0.8rem;
                          background: var(--bs-primary); color: white; }
            .sidebar .shiny-input-container { margin-bottom: 0.5rem; }
            .concept { color: #555; border-left: 3px solid var(--bs-primary);
                       padding: 0.25rem 0.75rem; margin-top: 0.5rem; }
            .leaflet-container { font: inherit; }
            .map-legend { background: white; padding: 6px 10px; border-radius: 4px;
                          box-shadow: 0 1px 4px rgba(0,0,0,.3); font-size: 0.8rem;
                          line-height: 1.3; }
            .map-legend i { display: inline-block; width: 22px; margin-right: 6px;
                            vertical-align: middle; }
        """),
    ),
    title="Watershed geomorphology",
    fillable=False,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def placeholder_message():
    return ui.div(
        ui.p("No watershed loaded yet."),
        ui.p("Click a gauge on the map (or type its number in the sidebar); its stream "
             "network and elevation data download automatically."),
        class_="text-muted p-4",
    )


def fmt(x, nd=0):
    return "—" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


def lonlat_aspect(ax, lat):
    """Make 1 km east-west look as long as 1 km north-south on a lon/lat plot."""
    ax.set_aspect(1 / math.cos(math.radians(lat)))


def draw_basin(ax, basin, **kw):
    for poly in gm.polygons(basin):
        ring = np.asarray(poly[0])
        ax.plot(ring[:, 0], ring[:, 1], color=kw.get("color", "#c0392b"), lw=kw.get("lw", 1.5))


def network_segments(net, geoms):
    return [np.asarray(geoms[c]) for c in net["comid"] if c in geoms]


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

def server(input, output, session):
    selected_site = reactive.value(DEFAULT_SITE)
    fit_gauges = {"next": False}  # zoom to a state's gauges only when the user changes state

    # Slow downloads run as extended tasks so the UI stays responsive.

    @reactive.extended_task
    async def gauges_task(state_cd):
        return await hd.fetch_state_gauges(state_cd)

    @reactive.extended_task
    async def site_task(site_no):
        info, basin = await asyncio.gather(hd.fetch_site_info(site_no), hd.fetch_basin(site_no))
        shape = gm.basin_shape(basin, info["lon"], info["lat"])
        area = info["area_km2"] if np.isfinite(info["area_km2"]) else shape["area"]
        if area > hd.MAX_AREA_KM2:
            raise hd.DataError(
                f"its watershed ({area:,.0f} km²) is larger than the {hd.MAX_AREA_KM2:,} km² "
                "this app handles. Choose a smaller one."
            )
        return {"info": info, "basin": basin, "shape": shape, "area": area}

    @reactive.extended_task
    async def data_task(site_info):
        """Network and elevation for a loaded site; keeps the site with its data."""
        (flowlines, geoms), dem = await asyncio.gather(
            hd.fetch_network(site_info["info"]["site_no"]), hd.fetch_dem(gm.bbox(site_info["basin"]))
        )
        return {"site": site_info, "flowlines": flowlines, "geoms": geoms, "dem": dem}

    def restart(task, *args):
        task.cancel()
        task.invoke(*args)

    def notify_errors(task, what):
        @reactive.effect
        @reactive.event(task.status)
        def _():
            if task.status() == "error":
                ui.notification_show(f"Could not load {what}: {task.error.get()}",
                                     type="error", duration=12)

    notify_errors(gauges_task, "the gauges of this state")
    notify_errors(data_task, "the stream network or elevation")

    # ---- gauges of the chosen state ---------------------------------------

    @reactive.effect
    def _load_state_gauges():
        restart(gauges_task, input.state())

    @reactive.effect
    @reactive.event(input.state, ignore_init=True)
    def _fit_next():
        fit_gauges["next"] = True

    @reactive.effect
    async def _send_gauges():
        if gauges_task.status() != "success":
            return
        g = gauges_task.value.get()
        lo, hi = input.area_range()
        g = g[(g["area_km2"] >= lo) & (g["area_km2"] <= hi)]
        await session.send_custom_message("geo_map", {
            "type": "gauges",
            "fit": fit_gauges["next"],
            "gauges": [
                {"site_no": r.site_no, "name": r.name, "lat": r.lat, "lon": r.lon,
                 "area": f"{r.area_km2:,.0f}"}
                for r in g.itertuples()
            ],
        })
        fit_gauges["next"] = False

    # ---- gauge selection ----------------------------------------------------

    def select(site_no):
        """Select a gauge; picking the current one again retries a failed load."""
        with reactive.isolate():
            same = site_no == selected_site()
        if not same:
            selected_site.set(site_no)
        elif site_task.status() in ("error", "cancelled"):
            restart(site_task, site_no)

    @reactive.effect
    @reactive.event(input.map_gauge_click)
    def _pick_from_map():
        select(input.map_gauge_click())

    @reactive.effect
    @reactive.event(input.site_go)
    def _pick_from_text():
        s = input.site_text().strip().removeprefix("USGS-")
        if not s.isdigit() or not 8 <= len(s) <= 15:
            ui.notification_show("A USGS gauge number has 8 to 15 digits, e.g. 03439000.",
                                 type="warning")
            return
        select(s)

    @reactive.effect
    @reactive.event(selected_site)
    def _load_site():
        data_task.cancel()
        restart(site_task, selected_site())

    @reactive.effect
    @reactive.event(site_task.status)
    async def _site_loaded():
        if site_task.status() != "success":
            return
        s = site_task.value.get()
        await session.send_custom_message("geo_map", {
            "type": "selection",
            "basin": s["basin"],
            "gauge": {k: s["info"][k] for k in ("site_no", "name", "lat", "lon")},
        })
        restart(data_task, s)

    def site():
        return site_task.value.get() if site_task.status() == "success" else None

    def loaded():
        """True once the network and DEM of the currently selected watershed are in."""
        if data_task.status() != "success" or site_task.status() != "success":
            return False
        return data_task.value.get()["site"] is site_task.value.get()

    # ---- derived quantities -------------------------------------------------

    @reactive.calc
    def data():
        req(loaded())
        return data_task.value.get()

    def dsite():
        """The site the loaded data belong to."""
        return data()["site"]

    @reactive.calc
    def net():
        return gm.prepare_network(data()["flowlines"])

    @reactive.calc
    def horton():
        streams = gm.strahler_streams(net())
        table, ratios = gm.horton(streams)
        return {"streams": streams, "table": table, "ratios": ratios}

    @reactive.calc
    def terrain():
        dem = data()["dem"]
        mask = gm.basin_mask(dsite()["basin"], dem["lon"], dem["lat"])
        slope = gm.slope_degrees(dem)
        return {"dem": dem, "mask": mask, "slope": slope,
                "hyp": gm.hypsometry(dem["z"][mask])}

    @reactive.calc
    def width():
        return gm.width_function(net(), input.wf_bins())

    @reactive.calc
    def stem():
        return gm.main_stem(net())

    @reactive.calc
    def summary():
        s, n, t = dsite(), net(), terrain()
        shape, hyp = s["shape"], t["hyp"]
        relief = hyp["zmax"] - hyp["zmin"]
        total_len = n["lengthkm"].sum()
        h = horton()
        return {
            "area": s["area"], "poly_area": shape["area"], "perimeter": shape["perimeter"],
            "length": shape["length"], "circularity": shape["circularity"],
            "elongation": shape["elongation"], "form_factor": shape["form_factor"],
            "zmin": hyp["zmin"], "zmax": hyp["zmax"], "zmean": hyp["zmean"], "relief": relief,
            "relief_ratio": relief / (shape["length"] * 1000),
            "slope_mean": float(np.nanmean(t["slope"][t["mask"]])),
            "max_order": int(n["order"].max()), "n_streams": len(h["streams"]),
            "total_length": total_len, "drainage_density": total_len / s["area"],
            "stream_frequency": len(h["streams"]) / s["area"],
            "hi": hyp["hi"], "res": (t["dem"]["dx_m"] + t["dem"]["dy_m"]) / 2,
            "dem_source": t["dem"]["source"],
        }

    # ---- map layers ------------------------------------------------------------

    @reactive.effect
    async def _send_network():
        if not loaded():
            return
        n, geoms = net(), data()["geoms"]
        max_order = int(n["order"].max())
        dmax = float(n["d_up"].max())
        by = input.color_by()
        feats = []
        for r in n.itertuples():
            if r.comid not in geoms:
                continue
            if by == "order":
                color, weight = order_color(r.order, max_order), order_width(r.order)
            else:
                color = colors.to_hex(DIST_CMAP((r.d_down + r.d_up) / 2 / dmax))
                weight = 1 + 0.6 * r.order
            name = r.gnis_name or "unnamed stream"
            feats.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": geoms[r.comid]},
                "properties": {
                    "color": color, "weight": weight,
                    "label": f"{name}<br>order {r.order} · {r.lengthkm:.2f} km · "
                             f"{r.d_down:.1f}–{r.d_up:.1f} km from outlet",
                },
            })
        if by == "order":
            legend = "<b>Strahler order</b><br>" + "<br>".join(
                f'<i style="border-top:{order_width(o):.0f}px solid {order_color(o, max_order)}">'
                f"</i>{o}" for o in range(1, max_order + 1)
            )
        else:
            stops = ", ".join(colors.to_hex(DIST_CMAP(v)) for v in np.linspace(0, 1, 6))
            legend = ("<b>Distance to outlet</b><br>"
                      f'<div style="width:140px;height:10px;background:linear-gradient(to right,'
                      f'{stops})"></div><span>0</span>'
                      f'<span style="float:right">{dmax:.0f} km</span>')
        await session.send_custom_message("geo_map", {
            "type": "network",
            "network": {"type": "FeatureCollection", "features": feats},
            "legend": legend,
        })

    @reactive.calc
    def contour_interval():
        if input.contour_interval() == "auto":
            hyp = terrain()["hyp"]
            return gm.nice_interval(hyp["zmax"] - hyp["zmin"])
        return float(input.contour_interval())

    @reactive.effect
    async def _send_contours():
        if not loaded():
            return
        contours = (gm.contour_geojson(terrain()["dem"], contour_interval())
                    if input.show_contours() else None)
        await session.send_custom_message("geo_map", {"type": "contours", "contours": contours})

    # ---- sidebar status ------------------------------------------------------------

    @render.ui
    def status_line():
        busy = []
        if gauges_task.status() == "running":
            busy.append(f"Loading gauges in {hd.US_STATES[input.state()]}…")
        if site_task.status() == "running":
            busy.append(f"Loading watershed of gauge {selected_site()}…")
        if data_task.status() == "running":
            busy.append("Downloading stream network (NHDPlus) and elevation (3DEP)…")
        if not busy:
            return None
        return ui.div(
            *[ui.div(ui.span(class_="spinner-border spinner-border-sm me-2"), b) for b in busy],
            class_="small text-primary mt-2",
        )

    @render.ui
    def site_summary():
        s = site()
        if s is None:
            return ui.p("Click a gauge on the map.", class_="text-muted small")
        i = s["info"]
        return ui.div(ui.tags.b(i["site_no"]), " ", i["name"],
                      class_="small alert alert-secondary py-1 px-2 mb-2")

    def tab_placeholder():
        if site_task.status() == "error":
            return ui.div(f"Could not load gauge {selected_site()}: {site_task.error.get()}",
                          class_="alert alert-danger m-3")
        st = data_task.status()
        if loaded():
            return None
        if st == "running" or site_task.status() == "running":
            return ui.div(ui.span(class_="spinner-border spinner-border-sm me-2"),
                          "Downloading the stream network and elevation data…",
                          class_="text-primary p-4")
        if st == "error":
            return ui.div(f"Download failed: {data_task.error.get()}",
                          class_="alert alert-danger m-3")
        return placeholder_message()

    # ---- tab 1: watershed card ---------------------------------------------------

    @render.ui
    def site_card():
        if site_task.status() == "running":
            return ui.div(ui.span(class_="spinner-border spinner-border-sm me-2"),
                          f"Loading gauge {selected_site()}…", class_="text-primary")
        if site_task.status() == "error":
            return ui.div(
                ui.p(ui.tags.b(f"Could not load gauge {selected_site()}: "),
                     str(site_task.error.get())),
                ui.p("Click the gauge again to retry, or choose another one.", class_="mb-0"),
                class_="alert alert-danger small",
            )
        s = site()
        if s is None:
            return ui.p("Click a gauge (blue dot) on the map to select it.", class_="text-muted")
        i = s["info"]
        usgs_url = f"https://waterdata.usgs.gov/monitoring-location/USGS-{i['site_no']}/"
        rows = [
            ("Gauge", ui.a(i["site_no"], href=usgs_url, target="_blank")),
            ("Name", i["name"]),
            ("Drainage area (USGS)", f"{fmt(i['area_km2'], 1)} km²"),
            ("Watershed polygon area", f"{fmt(s['shape']['area'], 1)} km²"),
        ]
        if loaded():
            m = summary()
            rows += [
                ("Elevation (min–mean–max)",
                 f"{m['zmin']:,.0f} – {m['zmean']:,.0f} – {m['zmax']:,.0f} m"),
                ("Relief H", f"{m['relief']:,.0f} m"),
                ("Mean terrain slope", f"{m['slope_mean']:.1f}°"),
                ("Highest stream order", str(m["max_order"])),
                ("Total channel length", f"{m['total_length']:,.1f} km"),
                ("Drainage density", f"{m['drainage_density']:.2f} km/km²"),
                ("Hypsometric integral", f"{m['hi']:.2f}"),
                ("Circularity ratio", f"{m['circularity']:.2f}"),
                ("Elongation ratio", f"{m['elongation']:.2f}"),
                ("Elevation grid", f"{m['dem_source']}, {m['res']:.0f} m cells"),
            ]
        table = ui.tags.table(
            *[ui.tags.tr(ui.tags.th(k, class_="pe-3 fw-normal text-muted"), ui.tags.td(v))
              for k, v in rows],
            class_="table table-sm small",
        )
        downloads = ui.div(
            ui.download_button("dl_basin", "Watershed (GeoJSON)",
                               class_="btn-outline-primary btn-sm"),
            ui.download_button("dl_network", "Stream network (GeoJSON)",
                               class_="btn-outline-primary btn-sm") if loaded() else None,
            class_="d-flex flex-wrap gap-2",
        )
        warn = None
        a_usgs, a_poly = i["area_km2"], s["shape"]["area"]
        if np.isfinite(a_usgs) and abs(a_poly / a_usgs - 1) > 0.25:
            warn = ui.div(
                f"The watershed polygon ({a_poly:,.1f} km²) and the USGS drainage area "
                f"({a_usgs:,.1f} km²) differ by more than 25 %. Common in flat, urban or "
                "canal-drained areas: treat the results with care.",
                class_="alert alert-warning small py-2",
            )
        return ui.TagList(table, warn, downloads,
                          ui.p("Network: NHDPlus V2 (1:100,000). Boundary: USGS NLDI. "
                               "Elevation: USGS 3DEP (or AWS Terrain Tiles, built from 3DEP, "
                               "when the 3DEP service is slow).", class_="small text-muted mt-2 mb-0"))

    @render.download_button(filename=lambda: f"usgs_{site()['info']['site_no']}_watershed.geojson")
    def dl_basin():
        yield json.dumps(site()["basin"])

    @render.download_button(filename=lambda: f"usgs_{dsite()['info']['site_no']}_streams.geojson")
    def dl_network():
        n, geoms = net(), data()["geoms"]
        feats = [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": geoms[r.comid]},
            "properties": {"comid": r.comid, "name": r.gnis_name, "strahler_order": r.order,
                           "length_km": r.lengthkm, "slope": r.slope,
                           "dist_to_outlet_km": round((r.d_down + r.d_up) / 2, 3),
                           "drainage_area_km2": r.totdasqkm},
        } for r in n.itertuples() if r.comid in geoms]
        yield json.dumps({"type": "FeatureCollection", "features": feats})

    # ---- tab 2: stream order ----------------------------------------------------

    @render.ui
    def order_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        r = horton()["ratios"]
        m = summary()
        return ui.TagList(
            ui.layout_columns(
                ui.value_box("Bifurcation ratio R_B", f"{r['RB']:.2f}", "N(ω) / N(ω+1)"),
                ui.value_box("Length ratio R_L", f"{r['RL']:.2f}", "L(ω+1) / L(ω)"),
                ui.value_box("Area ratio R_A", f"{r['RA']:.2f}", "A(ω+1) / A(ω)"),
                ui.value_box("Drainage density", f"{m['drainage_density']:.2f} km/km²",
                             f"{m['total_length']:,.0f} km of channels"),
                fill=False,
            ),
            ui.layout_columns(
                ui.card(ui.card_header("Network coloured by Strahler order"),
                        ui.output_plot("order_map", height="440px"), full_screen=True),
                ui.card(ui.card_header("Horton's laws"),
                        ui.output_plot("horton_plot", height="440px"), full_screen=True),
                col_widths=(5, 7),
            ),
            ui.card(
                ui.card_header("Streams by order"),
                ui.output_table("order_table"),
                concept(
                    ui.tags.b("Strahler order: "),
                    "every source stream is order 1; where two streams of order ω meet, the "
                    "stream below is order ω + 1; where streams of different order meet, "
                    "the higher order continues. ",
                    ui.tags.b("Horton's laws: "),
                    "the number of streams falls, and their mean length and drainage area "
                    "grow, roughly geometrically with order, so they plot as straight lines "
                    "on a log scale. The ratios are 10^(slope) of those lines. Natural "
                    "networks usually have R_B between 3 and 5. The outlet stream is cut "
                    "at the gauge, so its length is left out of R_L.",
                ),
            ),
        )

    @render.plot
    def order_map():
        n, geoms, s = net(), data()["geoms"], dsite()
        max_order = int(n["order"].max())
        fig, ax = plt.subplots()
        draw_basin(ax, s["basin"], color="#999", lw=1)
        for o in range(1, max_order + 1):
            sub = n[n["order"] == o]
            ax.add_collection(LineCollection(network_segments(sub, geoms),
                                             colors=order_color(o, max_order),
                                             linewidths=order_width(o) * 0.8, label=f"{o}"))
        i = s["info"]
        ax.plot(i["lon"], i["lat"], "o", color="#e67e22", mec="k", ms=8, label="outlet")
        ax.autoscale()
        lonlat_aspect(ax, i["lat"])
        ax.legend(title="order", fontsize=8, loc="best")
        ax.tick_params(labelsize=7)
        ax.grid(False)
        return fig

    @render.plot
    def horton_plot():
        h = horton()
        t, r = h["table"], h["ratios"]
        fig, axes = plt.subplots(2, 2)
        specs = [
            (axes[0, 0], "N", "Number of streams N", r["RB"], "R_B", True, False),
            (axes[0, 1], "L", "Mean stream length L (km)", r["RL"], "R_L", False, True),
            (axes[1, 0], "A", "Mean drainage area A (km²)", r["RA"], "R_A", False, False),
            (axes[1, 1], "S", "Mean channel slope S (m/m)", r["RS"], "R_S", True, False),
        ]
        top = t["order"].max()
        for ax, col, title, ratio, name, decreasing, skip_top in specs:
            ok = t[col] > 0
            ax.semilogy(t.loc[ok, "order"], t.loc[ok, col], "o", color="#1f77b4", ms=7)
            if np.isfinite(ratio):
                fit_t = t[ok & (t["order"] < top)] if skip_top and len(t) > 2 else t[ok]
                b = np.polyfit(fit_t["order"], np.log10(fit_t[col]), 1)
                xs = np.array([t["order"].min(), top])
                ax.semilogy(xs, 10 ** np.polyval(b, xs), "--", color="#d62728")
                ax.set_title(f"{title}\n{name} = {ratio:.2f}", fontsize=9)
            else:
                ax.set_title(title, fontsize=9)
            if skip_top and len(t) > 2:
                ax.semilogy(top, t.loc[t["order"] == top, col], "o", mfc="white",
                            color="#1f77b4", ms=7)
            ax.set_xticks(t["order"])
            ax.set_xlabel("Strahler order ω", fontsize=8)
            ax.tick_params(labelsize=8)
        return fig

    @render.table
    def order_table():
        t = horton()["table"]
        return pd.DataFrame({
            "Order ω": t["order"],
            "Number of streams N": t["N"],
            "Mean length L (km)": t["L"].round(2),
            "Total length (km)": t["L_total"].round(1),
            "Mean drainage area A (km²)": t["A"].round(2),
            "Mean channel slope S (m/m)": t["S"].round(4),
        })

    # ---- tab 3: relief & slope ------------------------------------------------------

    @render.ui
    def relief_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        m = summary()
        ms = stem()
        return ui.TagList(
            ui.layout_columns(
                ui.value_box("Relief H", f"{m['relief']:,.0f} m",
                             f"{m['zmin']:,.0f} to {m['zmax']:,.0f} m"),
                ui.value_box("Mean terrain slope", f"{m['slope_mean']:.1f}°",
                             f"{math.tan(math.radians(m['slope_mean'])) * 100:.0f} %"),
                ui.value_box("Relief ratio H / L_b", f"{m['relief_ratio']:.3f}",
                             f"basin length L_b = {m['length']:.1f} km"),
                ui.value_box("Main stem", f"{ms['length']:.1f} km", ms["name"] or "main channel"),
                fill=False,
            ),
            ui.layout_columns(
                ui.card(ui.card_header("Elevation, contours and streams"),
                        ui.output_plot("terrain_plot", height="460px"), full_screen=True),
                ui.card(ui.card_header("Terrain slope"),
                        ui.output_plot("slope_map", height="460px"), full_screen=True),
                col_widths=(6, 6),
            ),
            ui.layout_columns(
                ui.card(ui.card_header("Distribution of terrain slope"),
                        ui.output_plot("slope_hist", height="300px"), full_screen=True),
                ui.card(ui.card_header("Longitudinal profile of the main stem"),
                        ui.output_plot("profile_plot", height="300px"), full_screen=True),
                col_widths=(6, 6),
            ),
            concept(
                ui.tags.b("Slope "), "is the steepest gradient of the land surface, from the "
                "elevation differences between neighbouring cells of the elevation grid "
                f"(here {m['res']:.0f} m cells; coarser grids give gentler slopes). ",
                ui.tags.b("Contour lines "), "join points of equal elevation: closely spaced "
                "contours mean steep ground, and contours bend upstream (form a V pointing "
                "uphill) where they cross a valley. ",
                ui.tags.b("The longitudinal profile "), "of most rivers is concave up: steep "
                "in the headwaters, gentle near the outlet.",
            ),
        )

    @render.plot
    def terrain_plot():
        from matplotlib.colors import LightSource

        t, s, n, geoms = terrain(), dsite(), net(), data()["geoms"]
        dem = t["dem"]
        z = np.where(np.isfinite(dem["z"]), dem["z"], np.nanmin(dem["z"]))
        ext = [dem["lon"][0], dem["lon"][-1], dem["lat"][-1], dem["lat"][0]]
        ls = LightSource(azdeg=315, altdeg=45)
        rgb = ls.shade(z, cmap=colormaps["terrain"], blend_mode="soft",
                       vert_exag=1, dx=dem["dx_m"], dy=dem["dy_m"],
                       vmin=t["hyp"]["zmin"] - 0.15 * (t["hyp"]["zmax"] - t["hyp"]["zmin"]),
                       vmax=t["hyp"]["zmax"])
        fig, ax = plt.subplots()
        ax.imshow(rgb, extent=ext, origin="upper")
        interval = contour_interval()
        levels = np.arange(math.ceil(np.nanmin(z) / interval) * interval, np.nanmax(z), interval)
        cs = ax.contour(dem["lon"], dem["lat"], z, levels=levels, colors="#5a3a1a",
                        linewidths=0.5, alpha=0.7)
        major = [lv for lv in levels if round(lv / interval) % 5 == 0]
        if major:
            ax.clabel(cs, major, fontsize=6, fmt="%d")
        drawn = n[n["comid"].isin(geoms.keys())]
        ax.add_collection(LineCollection(network_segments(drawn, geoms), colors="#1f5fbf",
                                         linewidths=[0.6 + 0.4 * o for o in drawn["order"]]))
        draw_basin(ax, s["basin"])
        ax.plot(s["info"]["lon"], s["info"]["lat"], "o", color="#e67e22", mec="k", ms=7)
        lonlat_aspect(ax, s["info"]["lat"])
        ax.set_title(f"Contour interval {interval:g} m", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(False)
        return fig

    @render.plot
    def slope_map():
        t, s = terrain(), dsite()
        dem = t["dem"]
        sl = np.where(t["mask"], t["slope"], np.nan)
        ext = [dem["lon"][0], dem["lon"][-1], dem["lat"][-1], dem["lat"][0]]
        fig, ax = plt.subplots()
        im = ax.imshow(sl, extent=ext, origin="upper", cmap="YlOrRd",
                       vmin=0, vmax=np.nanpercentile(sl, 99))
        fig.colorbar(im, ax=ax, label="slope (°)", shrink=0.8)
        draw_basin(ax, s["basin"], color="k", lw=1)
        lonlat_aspect(ax, s["info"]["lat"])
        ax.tick_params(labelsize=7)
        ax.grid(False)
        return fig

    @render.plot
    def slope_hist():
        t = terrain()
        sl = t["slope"][t["mask"]]
        sl = sl[np.isfinite(sl)]
        fig, ax = plt.subplots()
        ax.hist(sl, bins=40, color="#e6550d", alpha=0.8, weights=np.full(len(sl), 100 / len(sl)))
        ax.axvline(sl.mean(), color="k", ls="--", lw=1, label=f"mean {sl.mean():.1f}°")
        ax.axvline(np.median(sl), color="k", ls=":", lw=1, label=f"median {np.median(sl):.1f}°")
        ax.set_xlabel("terrain slope (°)")
        ax.set_ylabel("% of watershed area")
        ax.legend(fontsize=8)
        return fig

    @render.plot
    def profile_plot():
        ms = stem()
        fig, ax = plt.subplots()
        ax.plot(ms["x"], ms["z"], color="#1f5fbf", lw=2)
        ax.fill_between(ms["x"], ms["z"], ms["z"].min(), color="#1f5fbf", alpha=0.1)
        overall = (ms["z"][-1] - ms["z"][0]) / (ms["x"][-1] - ms["x"][0]) / 1000
        ax.plot(ms["x"][[0, -1]], ms["z"][[0, -1]], "--", color="gray", lw=1,
                label=f"straight line: mean slope {overall * 100:.2f} %")
        ax.set_xlabel("distance upstream from the outlet (km)")
        ax.set_ylabel("channel elevation (m)")
        ax.set_title(ms["name"] or "main stem", fontsize=9)
        ax.legend(fontsize=8)
        return fig

    # ---- tab 4: hypsometry ------------------------------------------------------------

    @render.ui
    def hypso_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        hyp = terrain()["hyp"]
        return ui.TagList(
            ui.layout_columns(
                ui.value_box("Hypsometric integral HI", f"{hyp['hi']:.2f}",
                             "(mean − min) / (max − min)"),
                ui.value_box("Mean elevation", f"{hyp['zmean']:,.0f} m",
                             f"range {hyp['zmin']:,.0f}–{hyp['zmax']:,.0f} m"),
                fill=False,
            ),
            ui.layout_columns(
                ui.card(ui.card_header("Hypsometric curve"),
                        ui.output_plot("hypso_plot", height="420px"), full_screen=True),
                ui.card(ui.card_header("Area in each elevation band"),
                        ui.output_plot("elev_hist", height="420px"), full_screen=True),
                col_widths=(6, 6),
            ),
            concept(
                ui.tags.b("The hypsometric curve "), "shows how the watershed area is "
                "distributed with height: for each relative height h/H (0 at the outlet, 1 at "
                "the highest point) it gives the fraction a/A of the watershed that lies above "
                "it. The area under the curve is the ",
                ui.tags.b("hypsometric integral"), ". Strahler (1952) linked its shape to "
                "landscape development: convex curves with a high HI (> 0.6) suggest a young, "
                "little-eroded landscape; S-shaped curves (HI ≈ 0.4–0.6) a mature one; concave "
                "curves with a low HI (< 0.4) an old, deeply eroded one. Lithology and "
                "tectonics also shape the curve.",
            ),
        )

    @render.plot
    def hypso_plot():
        hyp = terrain()["hyp"]
        fig, ax = plt.subplots()
        ax.fill_between(hyp["rel_area"], hyp["rel_height"], color="#2ca02c", alpha=0.2,
                        label=f"area under curve = HI = {hyp['hi']:.2f}")
        ax.plot(hyp["rel_area"], hyp["rel_height"], color="#2ca02c", lw=2.5, label="this watershed")
        a = np.linspace(0, 1, 100)
        for hi_ref, style, name in [(0.7, ":", "convex"), (0.5, "-.", "straight"),
                                    (0.3, "--", "concave")]:
            # reference curves h = (1 - a)^k, whose area (HI) is 1 / (k + 1)
            k = 1 / hi_ref - 1
            ax.plot(a, (1 - a) ** k, style, color="gray", lw=1,
                    label=f"reference, HI = {hi_ref} ({name})")
        ax.set_xlabel("relative area a / A")
        ax.set_ylabel("relative height h / H")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="upper right")
        return fig

    @render.plot
    def elev_hist():
        t = terrain()
        z = t["dem"]["z"][t["mask"]]
        z = z[np.isfinite(z)]
        fig, ax = plt.subplots()
        ax.hist(z, bins=40, orientation="horizontal", color="#8c6d31", alpha=0.8,
                weights=np.full(len(z), 100 / len(z)))
        ax.axhline(z.mean(), color="k", ls="--", lw=1, label=f"mean {z.mean():,.0f} m")
        ax.set_xlabel("% of watershed area")
        ax.set_ylabel("elevation (m)")
        ax.legend(fontsize=8)
        return fig

    # ---- tab 5: width function --------------------------------------------------------

    @render.ui
    def width_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        wf = width()
        peak = wf["x"][int(np.argmax(wf["W"]))]
        mean_d = np.sum(wf["x"] * wf["W"]) / np.sum(wf["W"])
        return ui.TagList(
            ui.layout_columns(
                ui.value_box("Longest flow path", f"{net()['d_up'].max():.1f} km",
                             "network distance to the farthest source"),
                ui.value_box("Peak of W(x)", f"{wf['W'].max():.0f} channels",
                             f"at {peak:.1f} km from the outlet"),
                ui.value_box("Mean flow distance", f"{mean_d:.1f} km",
                             "centroid of the width function"),
                fill=False,
            ),
            ui.layout_columns(
                ui.card(ui.card_header("Width function W(x)"),
                        ui.output_plot("width_plot", height="420px"), full_screen=True),
                ui.card(ui.card_header("Network coloured by distance to the outlet"),
                        ui.output_plot("distance_map", height="420px"), full_screen=True),
                col_widths=(6, 6),
            ),
            concept(
                ui.tags.b("The width function "), "W(x) counts how many channels lie at a "
                "flow distance x from the outlet (measured along the network). If water "
                "travelled through every channel at the same speed v, rain falling at the "
                "same moment everywhere would reach the outlet with the shape of W(x) "
                "stretched in time, t = x / v: the width function is a first sketch of the ",
                ui.tags.b("instantaneous unit hydrograph"), ". A watershed whose channels are "
                "concentrated near the outlet responds quickly with a sharp peak; one with "
                "two clusters of channels can give a double-peaked hydrograph.",
            ),
        )

    @render.plot
    def width_plot():
        wf = width()
        fig, ax = plt.subplots()
        ax.stairs(wf["W"], wf["edges"], fill=True, color="#440154", alpha=0.25)
        ax.stairs(wf["W"], wf["edges"], color="#440154", lw=1.5)
        ax.set_xlabel("flow distance to the outlet x (km)")
        ax.set_ylabel("number of channels W(x)")
        ax.set_xlim(0, wf["edges"][-1])
        ax.set_ylim(0, None)
        return fig

    @render.plot
    def distance_map():
        n, geoms, s = net(), data()["geoms"], dsite()
        dmax = n["d_up"].max()
        fig, ax = plt.subplots()
        draw_basin(ax, s["basin"], color="#999", lw=1)
        segs = network_segments(n, geoms)
        mid = ((n["d_down"] + n["d_up"]) / 2)[n["comid"].isin(geoms.keys())]
        lc = LineCollection(segs, cmap=DIST_CMAP, norm=colors.Normalize(0, dmax),
                            linewidths=[1 + 0.5 * o for o in n["order"][n["comid"].isin(geoms.keys())]])
        lc.set_array(mid.to_numpy())
        ax.add_collection(lc)
        fig.colorbar(lc, ax=ax, label="distance to the outlet (km)", shrink=0.8)
        i = s["info"]
        ax.plot(i["lon"], i["lat"], "o", color="#e67e22", mec="k", ms=8)
        ax.autoscale()
        lonlat_aspect(ax, i["lat"])
        ax.tick_params(labelsize=7)
        ax.grid(False)
        return fig

    # ---- tab 6: concentration time ----------------------------------------------------

    @reactive.calc
    def tc_inputs():
        m, ms = summary(), stem()
        L = ms["length"]
        S = max((ms["z"][-1] - ms["z"][0]) / (L * 1000), 1e-4)
        return {"A": m["area"], "L": L, "S": S, "Hm": max(m["zmean"] - m["zmin"], 1.0),
                "z0": ms["z"][0], "z1": ms["z"][-1], "name": ms["name"]}

    @reactive.calc
    def tc():
        p = tc_inputs()
        c_free = input.free_c() if input.free_c() is not None else 0.0
        a_free = input.free_a() if input.free_a() is not None else 0.0
        return gm.concentration_times(p["A"], p["L"], p["S"], p["Hm"], input.cn(),
                                      input.runoff_c(), c_free, a_free)

    def fmt_tc(h):
        if not np.isfinite(h):
            return "–"
        return f"{h * 60:.0f} min" if h < 1 else f"{h:.1f} h"

    @render.ui
    def tc_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        p, df = tc_inputs(), tc()
        emp = df[df["key"] != "free"]["tc_h"].dropna()
        free = df.loc[df["key"] == "free", "tc_h"].iloc[0]
        lo, hi = emp.min(), emp.max()
        return ui.TagList(
            ui.layout_columns(
                ui.value_box("Median of the equations", fmt_tc(emp.median()),
                             f"{len(emp)} empirical equations"),
                ui.value_box("Spread", f"{fmt_tc(lo)} – {fmt_tc(hi)}",
                             f"the largest is {hi / lo:.1f} × the smallest"),
                ui.value_box("Your equation", fmt_tc(free),
                             f"Tc = {input.free_c()} · A^{input.free_a()}"),
                fill=False,
            ),
            ui.div(
                ui.tags.b("Inputs: "),
                f"area A = {p['A']:,.1f} km² · main channel length L = {p['L']:.1f} km "
                f"({p['name'] or 'main stem'}) · channel slope S = ({p['z1']:,.0f} − "
                f"{p['z0']:,.0f} m) / L = {p['S']:.4f} m/m · mean elevation above the outlet "
                f"Hm = {p['Hm']:,.0f} m · CN = {input.cn()} · C = {input.runoff_c():.2f}",
                class_="small text-muted mb-2",
            ),
            ui.card(ui.card_header("Time of concentration by equation"),
                    ui.output_plot("tc_plot", height="440px"), full_screen=True),
            ui.card(ui.card_header("Equations (Tc in hours; A in km², L in km, S in m/m, "
                                   "Hm in m)"),
                    ui.output_data_frame("tc_table")),
            concept(
                ui.tags.b("The time of concentration "), "Tc is the time water needs to "
                "travel from the hydraulically most distant point of the watershed to the "
                "outlet. It sets how long a storm must last for the whole watershed to "
                "contribute to runoff at the outlet, and it is the storm duration used in the "
                "rational method. All these equations are ",
                ui.tags.b("empirical"), ": each was fitted to a particular set of watersheds "
                "(see “Developed for”), and they disagree, sometimes by a factor of 5 or more. "
                "Equations that use only L and S ignore the size and shape of the watershed; "
                "those with CN or C make Tc longer for rougher, more permeable land. "
                "Try changing CN or C, and compare a small and a large watershed.",
            ),
        )

    @render.plot
    def tc_plot():
        df = tc().dropna(subset=["tc_h"]).sort_values("tc_h")
        emp = df[df["key"] != "free"]["tc_h"]
        fig, ax = plt.subplots()
        y = np.arange(len(df))
        ax.barh(y, df["tc_h"], color=[TC_COLORS[g] for g in df["group"]], alpha=0.85)
        for yi, v in zip(y, df["tc_h"]):
            ax.text(v, yi, f" {v:.1f} h", va="center", fontsize=8)
        ax.axvline(emp.median(), color="k", ls="--", lw=1)
        ax.text(emp.median(), len(df) - 0.4, " median", fontsize=8, va="bottom")
        ax.set_yticks(y, df["name"], fontsize=8)
        ax.set_xlabel("time of concentration Tc (hours)")
        ax.set_xlim(0, df["tc_h"].max() * 1.18)
        ax.set_ylim(-0.6, len(df) + 0.2)
        ax.grid(axis="y", visible=False)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, alpha=0.85, label=gm.TC_GROUPS[g])
                           for g, c in TC_COLORS.items() if g in set(df["group"])],
                  title="uses", fontsize=7, title_fontsize=8, loc="lower right")
        return fig

    @render.data_frame
    def tc_table():
        df = tc()
        return render.DataGrid(pd.DataFrame({
            "Equation": df["name"],
            "Tc (h)": df["tc_h"].round(2),
            "Tc (min)": (df["tc_h"] * 60).round(0),
            "Formula, Tc in hours": df["formula"],
            "Developed for": df["origin"],
        }), width="100%", height=None)


app = App(app_ui, server)
