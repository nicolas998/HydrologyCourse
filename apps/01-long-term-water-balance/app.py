"""
App 1 - Long-term water balance of a USGS watershed.

1. Pick a USGS stream gauge on the map; its watershed boundary is drawn and
   can be downloaded as GeoJSON.
2. Streamflow (USGS NWIS) and rainfall + meteorology (NASA POWER) are
   downloaded for the gauge.
3. Choose a potential ET method and an actual ET method (Budyko or min-max).
4. Compare the long-term balance Q = A (P - E) with the observed mean flow.

Runs entirely in the browser with shinylive; also runs with `shiny run app.py`.
"""

import asyncio
import datetime as dt
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shiny import App, reactive, render, req, ui

import et_methods as et
import hydro_data as hd

HERE = Path(__file__).parent
LAST_YEAR = dt.date.today().year - 1  # last complete calendar year
DEFAULT_STATE = "FL"
DEFAULT_SITE = "02249500"  # Crane Creek at Melbourne, FL (course notebook example)
MIN_COVERAGE = 0.9  # fraction of valid days needed to show a year in annual plots

plt.rcParams.update({
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.autolayout": True,
})
PET_SHORT = {"penman": "Penman", "hargreaves": "Hargreaves", "blaney": "Blaney",
             "priestley": "Priestley", "turc": "Turc"}
PET_COLORS = dict(zip(et.PET_METHODS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]))


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def step(n, title):
    return ui.tags.h6(ui.tags.span(str(n), class_="step-badge"), title, class_="step-title")


sidebar = ui.sidebar(
    step(1, "Choose a gauge"),
    ui.input_select("state", "State", choices=hd.US_STATES, selected=DEFAULT_STATE),
    ui.input_slider(
        "min_years", "Min. years of daily flow since 1981", 0, 40, 20, step=5, ticks=False
    ),
    ui.layout_columns(
        ui.input_text("site_text", None, placeholder="…or type a gauge no."),
        ui.input_action_button("site_go", "Go", class_="btn-outline-primary"),
        col_widths=(8, 4),
        gap="0.5rem",
    ),
    ui.output_ui("site_summary"),
    step(2, "Period and data"),
    ui.input_slider("years", "Years", hd.POWER_FIRST_YEAR, LAST_YEAR,
                    (2000, LAST_YEAR), sep="", ticks=False),
    ui.input_radio_buttons(
        "met_loc", "Take rainfall and meteorology at",
        {"centroid": "Watershed centroid", "gauge": "Gauge location"},
    ),
    ui.input_action_button("load", "Reload data for these years", class_="btn-primary"),
    ui.p("Data load automatically when you pick a gauge. Reload after changing the "
         "years or the location.", class_="small text-muted mb-0"),
    ui.output_ui("status_line"),
    step(3, "Evapotranspiration"),
    ui.input_radio_buttons("pet_method", "Potential ET (PET)", et.PET_METHODS),
    ui.input_radio_buttons("aet_method", "Actual ET (E)", et.AET_METHODS),
    width=320,
    open="always",
)

tab_map = ui.nav_panel(
    "Gauge & watershed",
    ui.layout_columns(
        ui.card(
            ui.div(id="gauge_map", style="height: 600px;"),
            full_screen=True,
            class_="p-0",
        ),
        ui.card(
            ui.card_header("Selected gauge"),
            ui.output_ui("site_card"),
        ),
        col_widths=(8, 4),
    ),
    ui.include_js(HERE / "map.js"),
    value="map",
)

tab_data = ui.nav_panel("Streamflow & climate", ui.output_ui("data_tab"), value="data")
tab_et = ui.nav_panel("Evapotranspiration", ui.output_ui("et_tab"), value="et")
tab_wb = ui.nav_panel("Water balance", ui.output_ui("wb_tab"), value="wb")

app_ui = ui.page_sidebar(
    sidebar,
    ui.navset_card_underline(tab_map, tab_data, tab_et, tab_wb, id="tabs"),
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
            .eq { font-family: Georgia, serif; font-size: 1.1rem; }
            .leaflet-container { font: inherit; }
        """),
    ),
    title="Long-term water balance: Q = A (P − E)",
    fillable=False,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def need_data_message():
    return ui.div(
        ui.p("No data loaded yet."),
        ui.p("Click a gauge on the map (or type its number in the sidebar); "
             "its streamflow and climate data download automatically."),
        class_="text-muted p-4",
    )


def default_period(begin, end):
    """Years to load by default: up to the last 25 complete years of the record."""
    first = max(hd.POWER_FIRST_YEAR, begin.year + (0 if begin.dayofyear == 1 else 1))
    last = min(LAST_YEAR, end.year if (end.month, end.day) == (12, 31) else end.year - 1)
    if first > last:  # short record: keep the partial years
        first, last = max(hd.POWER_FIRST_YEAR, begin.year), min(LAST_YEAR, end.year)
    return max(first, last - 24), last


def annual_totals(daily, cols):
    """Annual sums (mm/yr) of daily columns, keeping years with enough valid days."""
    valid = daily[cols].notna().all(axis=1)
    g = daily[valid].groupby(daily[valid].index.year)
    n = g.size()
    days_in_year = pd.Series([pd.Timestamp(y, 12, 31).dayofyear for y in n.index], index=n.index)
    keep = n / days_in_year >= MIN_COVERAGE
    return g[cols].sum()[keep]


def fmt(x, nd=0):
    return "—" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

def server(input, output, session):
    selected_site = reactive.value(DEFAULT_SITE)
    site = reactive.value(None)  # dict: info, record period, basin, area, centroid
    fit_gauges = {"next": False}  # zoom to a state's gauges only when the user changes state

    # Slow downloads run as extended tasks: the UI stays responsive and shows
    # each piece (gauges, watershed, time series) as soon as it arrives.

    @reactive.extended_task
    async def gauges_task(state_cd):
        return await hd.fetch_state_gauges(state_cd)

    @reactive.extended_task
    async def site_task(site_no):
        info, catalog = await asyncio.gather(
            hd.fetch_site_info(site_no), hd.fetch_gauge_catalog(sites=site_no)
        )
        if catalog.empty:
            raise hd.DataError(f"gauge {site_no} has no daily streamflow record.")
        basin, basin_err, basin_area, centroid = None, None, float("nan"), None
        try:
            basin = await hd.fetch_basin(site_no)
            basin_area, centroid = hd.basin_area_and_centroid(basin)
        except Exception as e:
            basin_err = str(e)
        rec = catalog.iloc[0]
        area = info["area_km2"] if np.isfinite(info["area_km2"]) else basin_area
        return {
            "info": info, "begin": rec["begin"], "end": rec["end"], "years": rec["years"],
            "basin": basin, "basin_error": basin_err, "basin_area": basin_area,
            "centroid": centroid, "area": area,
        }

    @reactive.extended_task
    async def data_task(site_no, point, where, y0, y1):
        start, end = f"{y0}-01-01", f"{y1}-12-31"
        flow, met = await asyncio.gather(
            hd.fetch_streamflow(site_no, start, end),
            hd.fetch_nasa_power(point[0], point[1], start, end),
        )
        daily = met.join(flow, how="left")
        daily = daily.join(et.compute_all_pet(daily).add_prefix("pet_"))
        return {"daily": daily, "years": (y0, y1), "point": point, "where": where,
                "site_no": site_no}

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
    notify_errors(site_task, "the gauge")
    notify_errors(data_task, "the time series")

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
        min_years = input.min_years()
        if not g.empty:
            # years of daily record that overlap NASA POWER (1981 onwards)
            start = g["begin"].clip(lower=pd.Timestamp(f"{hd.POWER_FIRST_YEAR}-01-01"))
            span = ((g["end"] - start).dt.days / 365.25).clip(lower=0)
            g = g[np.minimum(span, g["years"]) >= min_years]
        await session.send_custom_message("hydro_map", {
            "type": "gauges",
            "fit": fit_gauges["next"],
            "gauges": [
                {
                    "site_no": r.site_no, "name": r.name, "lat": r.lat, "lon": r.lon,
                    "begin": r.begin.strftime("%Y"), "end": r.end.strftime("%Y"),
                    "years": r.years,
                }
                for r in g.itertuples()
            ],
        })
        fit_gauges["next"] = False

    # ---- gauge selection ----------------------------------------------------

    @reactive.effect
    @reactive.event(input.map_gauge_click)
    def _pick_from_map():
        select(input.map_gauge_click())

    @reactive.effect
    @reactive.event(input.site_go)
    def _pick_from_text():
        s = input.site_text().strip().removeprefix("USGS-")
        if not s.isdigit() or not 8 <= len(s) <= 15:
            ui.notification_show("A USGS gauge number has 8 to 15 digits, e.g. 02249500.",
                                 type="warning")
            return
        select(s)

    def select(site_no):
        """Select a gauge; picking the current one again retries a failed load."""
        with reactive.isolate():
            same = site_no == selected_site()
        if not same:
            selected_site.set(site_no)
        elif site_task.status() in ("error", "cancelled"):
            data_task.cancel()
            restart(site_task, site_no)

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
        site.set(s)
        await session.send_custom_message("hydro_map", {
            "type": "selection",
            "basin": s["basin"],
            "centroid": list(s["centroid"]) if s["centroid"] else None,
            "gauge": {k: s["info"][k] for k in ("site_no", "name", "lat", "lon")},
        })
        y0, y1 = default_period(s["begin"], s["end"])
        ui.update_slider("years", value=(y0, y1))
        start_download(s, y0, y1)

    # ---- data download --------------------------------------------------------

    def start_download(s, y0, y1):
        info = s["info"]
        with reactive.isolate():
            use_centroid = input.met_loc() == "centroid"
        if use_centroid and s["centroid"]:
            point, where = s["centroid"], "watershed centroid"
        else:
            point, where = (info["lat"], info["lon"]), "gauge location"
        restart(data_task, info["site_no"], point, where, y0, y1)

    @reactive.effect
    @reactive.event(input.load)
    def _load_button():
        s = site()
        if s is None:
            ui.notification_show("Choose a gauge first.", type="warning")
            return
        y0, y1 = input.years()
        start_download(s, y0, y1)

    @render.ui
    def status_line():
        busy = []
        if gauges_task.status() == "running":
            busy.append(f"Loading gauges in {hd.US_STATES[input.state()]}…")
        if site_task.status() == "running":
            busy.append(f"Loading gauge {selected_site()} and its watershed…")
        if data_task.status() == "running":
            busy.append("Downloading streamflow (USGS) and climate (NASA POWER)…")
        if not busy:
            return None
        return ui.div(
            *[ui.div(ui.span(class_="spinner-border spinner-border-sm me-2"), b) for b in busy],
            class_="small text-primary mt-2",
        )

    def data():
        """The loaded data set, or None while nothing is loaded."""
        return data_task.value.get() if data_task.status() == "success" else None

    def tab_placeholder():
        """Message for the result tabs while data is not available, else None."""
        st = data_task.status()
        if st == "success":
            return None
        if st == "running":
            return ui.div(ui.span(class_="spinner-border spinner-border-sm me-2"),
                          "Downloading streamflow and climate data…", class_="text-primary p-4")
        if st == "error":
            return ui.div(f"Download failed: {data_task.error.get()}",
                          class_="alert alert-danger m-3")
        return need_data_message()

    # ---- derived quantities -------------------------------------------------

    @reactive.calc
    def daily():
        return data_task.result()["daily"]

    @reactive.calc
    def balance_all():
        """Long-term balance for every PET x actual-ET combination."""
        d, area = daily(), site()["area"]
        req(np.isfinite(area))
        rows = []
        for pet_key, pet_name in et.PET_METHODS.items():
            for aet_key, aet_name in et.AET_METHODS.items():
                b = et.long_term_balance(d["precip"], d[f"pet_{pet_key}"], d["flow"],
                                         area, aet_key)
                rows.append({"pet": pet_key, "aet": aet_key, "PET method": pet_name,
                             "Actual ET": aet_name.split(":")[0], **b})
        return pd.DataFrame(rows)

    @reactive.calc
    def balance():
        b = balance_all()
        row = b[(b["pet"] == input.pet_method()) & (b["aet"] == input.aet_method())]
        return row.iloc[0]

    # ---- sidebar and map card -------------------------------------------------

    @render.ui
    def site_summary():
        s = site()
        if s is None:
            return ui.p("Click a gauge on the map.", class_="text-muted small")
        i = s["info"]
        return ui.div(
            ui.tags.b(i["site_no"]), " ", i["name"],
            class_="small alert alert-secondary py-1 px-2 mb-2",
        )

    @render.ui
    def site_card():
        s = site()
        if site_task.status() == "running":
            return ui.div(ui.span(class_="spinner-border spinner-border-sm me-2"),
                          f"Loading gauge {selected_site()}…", class_="text-primary")
        if site_task.status() == "error":
            return ui.div(
                ui.p(ui.tags.b(f"Could not load gauge {selected_site()}."),
                     f" {site_task.error.get()}"),
                ui.p("Click the gauge again or choose another one.", class_="mb-0"),
                class_="alert alert-danger small",
            )
        if s is None:
            return ui.p("Click a gauge (blue dot) on the map to select it.", class_="text-muted")
        i = s["info"]
        usgs_url = f"https://waterdata.usgs.gov/monitoring-location/USGS-{i['site_no']}/"
        rows = [
            ("Gauge", ui.a(i["site_no"], href=usgs_url, target="_blank")),
            ("Name", i["name"]),
            ("Location", f"{i['lat']:.4f}, {i['lon']:.4f}"),
            ("Daily flow record", f"{s['begin']:%Y-%m-%d} to {s['end']:%Y-%m-%d} "
                                  f"({s['years']:.0f} yr of data)"),
            ("Drainage area (USGS)", f"{fmt(i['area_km2'], 1)} km²"),
            ("Watershed polygon area", f"{fmt(s['basin_area'], 1)} km²"),
        ]
        if s["centroid"]:
            rows.append(("Watershed centroid", f"{s['centroid'][0]:.4f}, {s['centroid'][1]:.4f}"))
        table = ui.tags.table(
            *[ui.tags.tr(ui.tags.th(k, class_="pe-3 fw-normal text-muted"), ui.tags.td(v))
              for k, v in rows],
            class_="table table-sm small",
        )
        if s["basin"]:
            basin_part = ui.TagList(
                ui.download_button("dl_basin", "Download watershed (GeoJSON)",
                                   class_="btn-outline-primary btn-sm w-100"),
                ui.p("Boundary from the USGS NLDI basin service (NHDPlus), WGS84. "
                     "Opens in QGIS, ArcGIS or geojson.io.", class_="small text-muted mt-2"),
            )
        else:
            basin_part = ui.div(
                f"No watershed boundary available: {s['basin_error']}",
                class_="alert alert-warning small",
            )
        warn = None
        a_usgs, a_poly = i["area_km2"], s["basin_area"]
        if np.isfinite(a_usgs) and np.isfinite(a_poly) and abs(a_poly / a_usgs - 1) > 0.25:
            warn = ui.div(
                f"The watershed polygon ({a_poly:,.1f} km²) and the USGS drainage area "
                f"({a_usgs:,.1f} km²) differ by more than 25 %. Common in flat, urban or "
                "canal-drained areas. The water balance uses the USGS area.",
                class_="alert alert-warning small py-2",
            )
        return ui.TagList(table, warn, basin_part)

    @render.download_button(filename=lambda: f"usgs_{site()['info']['site_no']}_watershed.geojson")
    def dl_basin():
        yield json.dumps(site()["basin"])

    # ---- tab 2: streamflow & climate -------------------------------------------

    @render.ui
    def data_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        d = data()
        y0, y1 = d["years"]
        lat, lon = d["point"]
        return ui.TagList(
            ui.layout_columns(
                ui.card(
                    ui.card_header(
                        "Daily streamflow (USGS NWIS)",
                        ui.input_switch("log_q", "Log scale", value=False),
                        class_="d-flex justify-content-between align-items-center",
                    ),
                    ui.output_plot("flow_plot", height="300px"),
                    full_screen=True,
                ),
                ui.card(
                    ui.card_header("Long-term means"),
                    ui.output_table("summary_table"),
                    ui.download_button("dl_daily", "Download daily data (CSV)",
                                       class_="btn-outline-primary btn-sm"),
                ),
                col_widths=(8, 4),
            ),
            ui.card(
                ui.card_header(f"Monthly rainfall (NASA POWER at the {d['where']}, "
                               f"{lat:.3f}, {lon:.3f})"),
                ui.output_plot("precip_plot", height="260px"),
                full_screen=True,
            ),
            ui.card(
                ui.card_header("Meteorological variables (monthly means of daily values)"),
                ui.output_plot("met_plot", height="480px"),
                ui.p(f"{y0}–{y1}. NASA POWER is a ~0.5° gridded product, so one point "
                     "stands for the whole watershed.", class_="small text-muted"),
                full_screen=True,
            ),
        )

    @render.plot
    def flow_plot():
        d = daily()
        fig, ax = plt.subplots()
        ax.plot(d.index, d["flow"], lw=0.6, color="#1f77b4")
        ax.axhline(d["flow"].mean(), color="k", ls="--", lw=1,
                   label=f"mean = {d['flow'].mean():.2f} m³/s")
        ax.set_ylabel("Q (m³/s)")
        if input.log_q():
            ax.set_yscale("log")
        ax.legend(loc="upper right")
        return fig

    @render.plot
    def precip_plot():
        d = daily()
        m = d["precip"].resample("MS").sum(min_count=25)
        fig, ax = plt.subplots()
        ax.bar(m.index, m.values, width=25, color="#2a7ab0")
        ax.set_ylabel("P (mm/month)")
        annual = annual_totals(d, ["precip"])["precip"]
        ax.set_title(f"Mean annual precipitation: {annual.mean():,.0f} mm/yr "
                     f"({len(annual)} complete years)", fontsize=10, loc="left")
        return fig

    @render.plot
    def met_plot():
        d = daily().resample("MS").mean()
        fig, axes = plt.subplots(2, 3)
        ax = axes[0, 0]
        ax.plot(d.index, d["tmax"], color="#d62728", lw=1, label="max")
        ax.plot(d.index, d["tmin"], color="#1f77b4", lw=1, label="min")
        ax.set_title("Temperature (°C)", fontsize=10)
        ax.legend(fontsize=8)
        for ax, col, color in [
            (axes[0, 1], "rh", "#17becf"),
            (axes[0, 2], "wind", "#7f7f7f"),
            (axes[1, 0], "rs", "#ff7f0e"),
            (axes[1, 1], "ps", "#8c564b"),
        ]:
            ax.plot(d.index, d[col], color=color, lw=1)
            ax.set_title(hd.MET_LABELS[col], fontsize=10)
        ax = axes[1, 2]
        clim = daily().groupby(daily().index.month)[["precip", "tmax", "tmin"]].mean()
        ax.bar(clim.index, clim["precip"] * 30.4, color="#2a7ab0", alpha=0.7)
        ax.set_title("Mean year: P (mm/month), T (°C)", fontsize=10)
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
        ax2 = ax.twinx()
        ax2.plot(clim.index, (clim["tmax"] + clim["tmin"]) / 2, color="#d62728", marker="o", ms=3)
        ax2.grid(False)
        for a in axes.flat[:5]:
            a.tick_params(axis="x", labelsize=8)
            a.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=5))
            a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        return fig

    @render.table
    def summary_table():
        d = daily()
        area = site()["area"]
        valid = d[["precip", "flow"]].notna().all(axis=1)
        q = d.loc[valid, "flow"].mean()
        rows = [
            ("Drainage area A", f"{fmt(area, 1)} km²"),
            ("Mean precipitation P", f"{fmt(d.loc[valid, 'precip'].mean() * 365.25)} mm/yr"),
            ("Mean streamflow Q", f"{fmt(q, 2)} m³/s"),
            ("Q as runoff depth", f"{fmt(q * et.DAYS_PER_YEAR * 86.4 / area)} mm/yr"),
            ("Mean temperature", f"{fmt(((d['tmax'] + d['tmin']) / 2).mean(), 1)} °C"),
            ("Days with flow data", f"{valid.sum():,} of {len(d):,}"),
        ]
        return pd.DataFrame(rows, columns=["Quantity", "Value"])

    @render.download_button(filename=lambda: f"usgs_{data()['site_no']}_daily.csv")
    def dl_daily():
        # plain-ASCII headers so the file opens cleanly in Excel
        d = daily().rename(columns={
            "precip": "P (mm/day)", "tmax": "Tmax (degC)", "tmin": "Tmin (degC)",
            "rh": "RH (%)", "wind": "Wind 2m (m/s)", "rs": "Solar radiation (MJ/m2/day)",
            "ps": "Pressure (kPa)",
            "flow": "Streamflow (m3/s)",
            **{f"pet_{k}": f"PET {v} (mm/day)" for k, v in et.PET_METHODS.items()},
        })
        yield d.to_csv(index_label="date", float_format="%.4f")

    # ---- tab 3: evapotranspiration ------------------------------------------------

    @render.ui
    def et_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        return ui.TagList(
            ui.layout_columns(
                ui.card(
                    ui.card_header("Mean monthly PET: all methods (selected in bold)"),
                    ui.output_plot("pet_cycle_plot", height="320px"),
                    full_screen=True,
                ),
                ui.card(
                    ui.card_header("Budyko diagram"),
                    ui.output_plot("budyko_plot", height="320px"),
                    full_screen=True,
                ),
                col_widths=(6, 6),
            ),
            ui.card(
                ui.card_header("Annual totals"),
                ui.output_plot("annual_plot", height="300px"),
                ui.output_ui("aet_note"),
                full_screen=True,
            ),
        )

    @render.plot
    def pet_cycle_plot():
        d = daily()
        clim = d.groupby(d.index.month).mean() * 30.4
        fig, ax = plt.subplots()
        ax.bar(clim.index, clim["precip"], color="#2a7ab0", alpha=0.25, label="Precipitation")
        for key, name in et.PET_METHODS.items():
            sel = key == input.pet_method()
            ax.plot(clim.index, clim[f"pet_{key}"], color=PET_COLORS[key], marker="o",
                    ms=4 if sel else 2, lw=2.8 if sel else 1, alpha=1 if sel else 0.6,
                    label=name)
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
        ax.set_ylabel("mm/month")
        ax.legend(fontsize=8, ncol=2)
        return fig

    @render.plot
    def budyko_plot():
        b = balance_all()
        sel = balance()
        phi = np.linspace(0.01, max(5, b["aridity"].max() * 1.15), 400)
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], color="gray", lw=1, ls=":")
        ax.plot([1, phi[-1]], [1, 1], color="gray", lw=1, ls=":")
        ax.text(0.5, 0.6, "energy limit\nE = PET", fontsize=8, color="gray", rotation=40,
                ha="center")
        ax.text(phi[-1] * 0.8, 1.03, "water limit E = P", fontsize=8, color="gray", ha="center")
        ax.plot(phi, et.budyko_ratio(phi), color="k", lw=1.5, label="Budyko curve")

        obs = b[b["aet"] == "budyko"]
        for r in obs.itertuples():
            is_sel = r.pet == input.pet_method()
            ax.scatter(r.aridity, r.evap_ratio_obs, color=PET_COLORS[r.pet],
                       s=90 if is_sel else 30, edgecolor="k" if is_sel else "none", zorder=3,
                       label=f"Observed ({et.PET_METHODS[r.pet]})" if is_sel else None)
        ax.scatter(sel["aridity"], sel["evap_ratio_mod"], marker="*", s=200, color="gold",
                   edgecolor="k", zorder=4, label=f"Model ({et.AET_METHODS[sel['aet']].split(':')[0]})")
        ax.set_xlabel("Aridity index  PET / P")
        ax.set_ylabel("Evaporative index  E / P")
        ax.set_ylim(0, 1.15)
        ax.set_xlim(0, phi[-1])
        ax.legend(fontsize=8, loc="lower right")
        return fig

    @render.plot
    def annual_plot():
        d = daily().copy()
        pet_col = f"pet_{input.pet_method()}"
        d["minmax"] = et.minmax_daily(d[pet_col], d["precip"])
        d["q_mm"] = d["flow"] / (site()["area"] * et.KM2_MM_PER_YR_TO_CMS) / et.DAYS_PER_YEAR
        a = annual_totals(d, ["precip", pet_col, "minmax", "q_mm"])
        req(not a.empty)
        if input.aet_method() == "budyko":
            a["E"] = a["precip"] * et.budyko_ratio(a[pet_col] / a["precip"])
            e_label = "E Budyko (applied to each year)"
        else:
            a["E"] = a["minmax"]
            e_label = "E min-max"
        fig, ax = plt.subplots()
        ax.plot(a.index, a["precip"], marker="o", color="#2a7ab0", label="P")
        ax.plot(a.index, a[pet_col], marker="s", color=PET_COLORS[input.pet_method()],
                label=f"PET {et.PET_METHODS[input.pet_method()]}")
        ax.plot(a.index, a["E"], marker="^", color="#2ca02c", label=e_label)
        ax.plot(a.index, a["q_mm"], marker="d", color="#555", label="Q observed")
        ax.plot(a.index, a["precip"] - a["E"], ls="--", color="#555", label="P − E")
        ax.set_ylabel("mm/yr")
        ax.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  frameon=False)
        ax.xaxis.get_major_locator().set_params(integer=True)
        return fig

    @render.ui
    def aet_note():
        if input.aet_method() == "budyko":
            txt = ("Budyko (1974): E/P = [φ·tanh(1/φ)·(1 − e^−φ)]^½ with φ = PET/P. "
                   "It describes long-term behaviour, so the water balance uses the "
                   "long-term means of P and PET.")
        else:
            txt = ("Min-max: each day E = min(PET, P), i.e. the day's evaporation is limited "
                   "by the smaller of demand and supply. Soil storage is ignored, so on dry "
                   "days E = 0.")
        return ui.p(txt, class_="small text-muted")

    # ---- tab 4: water balance -------------------------------------------------------

    @render.ui
    def wb_tab():
        if (msg := tab_placeholder()) is not None:
            return msg
        if not np.isfinite(site()["area"]):
            return ui.div("The drainage area of this gauge is unknown, so Q = A(P − E) "
                          "cannot be computed.", class_="alert alert-warning m-3")
        return ui.TagList(
            ui.layout_columns(
                ui.value_box("Observed mean Q", ui.output_text("vb_obs"),
                             "from USGS daily flows", theme="primary"),
                ui.value_box("Modelled Q = A (P − E)", ui.output_text("vb_mod"),
                             ui.output_text("vb_mod_sub"), theme="secondary"),
                ui.value_box("Error", ui.output_text("vb_err"), "(model − observed) / observed",
                             theme="light"),
                fill=False,
            ),
            ui.card(ui.output_ui("wb_equation")),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Every PET and actual-ET combination"),
                    ui.output_data_frame("wb_table"),
                    ui.p("Error = (Q model − Q observed) / Q observed. "
                         "Your current choice is highlighted.", class_="small text-muted mb-0"),
                ),
                ui.card(
                    ui.card_header("Modelled vs observed mean flow"),
                    ui.output_plot("wb_plot", height="320px"),
                    full_screen=True,
                ),
                col_widths=(7, 5),
            ),
        )

    @render.text
    def vb_obs():
        return f"{balance()['Q_obs']:,.2f} m³/s"

    @render.text
    def vb_mod():
        return f"{balance()['Q_mod']:,.2f} m³/s"

    @render.text
    def vb_mod_sub():
        return (f"{et.PET_METHODS[input.pet_method()]} + "
                f"{et.AET_METHODS[input.aet_method()].split(':')[0]}")

    @render.text
    def vb_err():
        return f"{balance()['error_pct']:+.1f} %"

    @render.ui
    def wb_equation():
        b = balance()
        area = site()["area"]
        return ui.div(
            ui.p(
                "Q = A (P − E) = ",
                f"{area:,.1f} km² × ({b['P']:,.0f} − {b['E']:,.0f}) mm/yr = ",
                f"{area:,.1f} km² × {b['P_minus_E']:,.0f} mm/yr = ",
                ui.tags.b(f"{b['Q_mod']:,.2f} m³/s"),
                class_="eq mb-1",
            ),
            ui.p(
                f"Long-term means over {b['n_days']:,} days with complete data: "
                f"P = {b['P']:,.0f} mm/yr, PET = {b['PET']:,.0f} mm/yr "
                f"(aridity PET/P = {b['aridity']:.2f}), E = {b['E']:,.0f} mm/yr. "
                f"Observed: Q = {b['Q_obs']:,.2f} m³/s = {b['Q_obs_mm']:,.0f} mm/yr, "
                f"so the observed E = P − Q = {b['P'] - b['Q_obs_mm']:,.0f} mm/yr. "
                "Conversion: 1 km² × 1 mm/yr = 1/31,557.6 m³/s.",
                class_="small text-muted mb-0",
            ),
        )

    @render.data_frame
    def wb_table():
        b = balance_all()
        t = pd.DataFrame({
            "PET": b["pet"].map(PET_SHORT),
            "Actual ET": b["Actual ET"].str.replace(" curve", ""),
            "PET (mm/yr)": b["PET"].round(0),
            "E (mm/yr)": b["E"].round(0),
            "Q model (m³/s)": b["Q_mod"].round(2),
            "Error (%)": b["error_pct"].round(1),
        })
        sel = b.index[(b["pet"] == input.pet_method()) & (b["aet"] == input.aet_method())]
        return render.DataGrid(
            t,
            width="100%",
            styles=[{"rows": list(sel), "style": {"font-weight": "bold",
                                                  "background-color": "#fff3cd"}}],
        )

    @render.plot
    def wb_plot():
        b = balance_all()
        keys = list(et.PET_METHODS)
        x = np.arange(len(keys))
        fig, ax = plt.subplots()
        for i, (aet_key, color) in enumerate([("budyko", "#4a90d9"), ("minmax", "#f5a623")]):
            vals = [b[(b.pet == k) & (b.aet == aet_key)]["Q_mod"].iloc[0] for k in keys]
            bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=color,
                          label=et.AET_METHODS[aet_key].split(":")[0])
            for k, bar in zip(keys, bars):
                if k == input.pet_method() and aet_key == input.aet_method():
                    bar.set_edgecolor("k")
                    bar.set_linewidth(2)
        ax.axhline(b["Q_obs"].iloc[0], color="k", ls="--", lw=1.2, label="Observed")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x, [PET_SHORT[k] for k in keys], fontsize=8)
        ax.set_ylabel("Mean Q (m³/s)")
        ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  frameon=False)
        return fig


app = App(app_ui, server)
