# Hydrology Course: interactive apps

## ▶ Open the apps: **https://nicolas998.github.io/HydrologyCourse/**

The apps run in your web browser. You don't need to install anything. Just click a link.

| # | App | What you do |
|---|-----|-------------|
| 1 | **[Long-term water balance](https://nicolas998.github.io/HydrologyCourse/01-long-term-water-balance/)** | Pick a USGS gauge on a map, get its watershed (downloadable GeoJSON), streamflow, rainfall and meteorology; choose a PET method and Budyko or min-max actual ET; compare Q = A (P − E) with the observed mean flow. |
| 2 | **[Watershed geomorphology](https://nicolas998.github.io/HydrologyCourse/02-watershed-geomorphology/)** | Pick a USGS gauge (watersheds up to 5,000 km²), load its stream network and terrain, and explore Strahler order and Horton's laws, slope and relief, the hypsometric curve and the width function. |

The first time you open an app it takes a few seconds to start, because the browser downloads Python. After that it opens faster.

---

## For instructors and developers

The apps are written with [Shiny for Python](https://shiny.posit.co/py/) and run in
the browser through [shinylive](https://shiny.posit.co/py/docs/shinylive.html)
(Python compiled to WebAssembly). The site is just static files on GitHub Pages,
so there is no server to run.

## Repository layout

```
apps/
  01-long-term-water-balance/
    app.py          Shiny app (UI + server)
    hydro_data.py   USGS NWIS, NLDI and NASA POWER downloads (async; work in the browser)
    et_methods.py   PET methods, Budyko, min-max, Q = A (P - E)
    map.js          Leaflet map; talks to Python through Shiny messages
  02-watershed-geomorphology/
    app.py          Shiny app (UI + server)
    hydro_data.py   USGS NWIS, NLDI, NHDPlus (GeoServer) and 3DEP elevation downloads
    geomorph.py     Strahler/Horton, slope, hypsometry, width function, contours
    map.js          Leaflet map with stream-network and contour layers
scripts/build_site.py   exports every app into _site/ and writes the landing page
.github/workflows/deploy.yml   builds and publishes _site/ to GitHub Pages
```

## Run an app locally

Use the Python environment in `C:\Users\nicol\Projects\Playground\venv`
(already set as this workspace's interpreter in VS Code), or any environment with
`pip install -r requirements-dev.txt`:

```
shiny run --reload apps/01-long-term-water-balance/app.py
```

## Build and preview the static site

```
python scripts/build_site.py
python -m http.server -d _site 8008
```

Then open http://localhost:8008. The first visit downloads the Python runtime
and packages (a few tens of MB), so it takes a few seconds; later visits are cached.

## Publish on GitHub Pages

1. Create a GitHub repository and push this folder to its `main` branch.
2. In the repository: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. Every push to `main` rebuilds the site at https://nicolas998.github.io/HydrologyCourse/
   (watch progress in the **Actions** tab).

## Adding the next app

Create `apps/02-<short-name>/app.py`. The landing page takes each app's title
from the first line of the `app.py` docstring (text after ` - `) and its
description from the next paragraph. Keep these constraints in mind, because
the code runs in the browser:

- **Packages:** only pure-Python wheels or packages that Pyodide ships
  (numpy, pandas, scipy, matplotlib, ...). Packages such as `requests`,
  `geopandas`, `rasterio` or `pynhd` do not work.
- **Web requests:** use the async `fetch_text` helper in `hydro_data.py`. The
  remote service must send CORS headers (`Access-Control-Allow-Origin`). USGS
  NWIS, NLDI and NASA POWER do.
- **Shared code:** shinylive bundles only the files inside the app's own folder,
  so copy shared modules into each app.

## Data sources

- **Gauges and streamflow:** USGS NWIS site and daily-values services
  (`waterservices.usgs.gov`). USGS is moving these to the new Water Data APIs
  (`api.waterdata.usgs.gov`); if the legacy endpoints are retired, update
  `hydro_data.py`.
- **Watershed boundary:** USGS NLDI basin service (NHDPlus V2), WGS84.
- **Stream network (app 2):** NHDPlus V2 flowlines upstream of the gauge (NLDI
  navigation) with their value-added attributes (Strahler order, length, slope,
  elevations, topology) from the USGS GeoServer `wmadata:nhdflowline_network` layer.
- **Elevation (app 2):** USGS 3DEP dynamic elevation service; if it is slow
  (more than 20 s) the app uses AWS Terrain Tiles, which in the US are built from 3DEP.
- **Rainfall and meteorology:** NASA POWER daily point data (MERRA-2 and
  satellite based, about 0.5°), taken at the watershed centroid or at the gauge.
  For large watersheds a single point is a coarse estimate of basin rainfall.
