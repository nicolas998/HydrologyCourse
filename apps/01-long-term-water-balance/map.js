// Leaflet map driven from Python with session.send_custom_message("hydro_map", msg).
// Clicking a gauge sets the Shiny input `map_gauge_click` to its site number.
(function () {
  let map, gaugeLayer, basinLayer, selectedLayer;

  function ensureMap() {
    if (map) return map;
    const el = document.getElementById("gauge_map");
    if (!el || typeof L === "undefined") return null;

    map = L.map(el, { preferCanvas: true }).setView([39, -97], 4);

    const topo = L.tileLayer(
      "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 16, attribution: "USGS The National Map" }
    );
    const osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
    });
    const imagery = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 19, attribution: "Esri World Imagery" }
    );
    topo.addTo(map);

    basinLayer = L.featureGroup().addTo(map);
    gaugeLayer = L.featureGroup().addTo(map);
    selectedLayer = L.featureGroup().addTo(map);

    L.control
      .layers(
        { "USGS topo": topo, OpenStreetMap: osm, Imagery: imagery },
        { Gauges: gaugeLayer, Watershed: basinLayer },
        { collapsed: true }
      )
      .addTo(map);
    L.control.scale({ imperial: false }).addTo(map);

    // Leaflet must re-measure when its tab becomes visible or the card resizes
    new ResizeObserver(() => map.invalidateSize()).observe(el);
    document.addEventListener("shown.bs.tab", () => map.invalidateSize());
    return map;
  }

  function showGauges(msg) {
    gaugeLayer.clearLayers();
    for (const g of msg.gauges) {
      L.circleMarker([g.lat, g.lon], {
        radius: 5,
        weight: 1,
        color: "#1d4e89",
        fillColor: "#4a90d9",
        fillOpacity: 0.85,
      })
        .bindTooltip(
          `<b>${g.site_no}</b> ${g.name}<br>daily flow ${g.begin}–${g.end} (${g.years} yr)`
        )
        .on("click", () =>
          Shiny.setInputValue("map_gauge_click", g.site_no, { priority: "event" })
        )
        .addTo(gaugeLayer);
    }
    if (msg.fit && msg.gauges.length) {
      map.fitBounds(gaugeLayer.getBounds(), { padding: [20, 20] });
    }
  }

  function showSelection(msg) {
    basinLayer.clearLayers();
    selectedLayer.clearLayers();
    if (msg.basin) {
      L.geoJSON(msg.basin, {
        style: { color: "#c0392b", weight: 2, fillColor: "#e74c3c", fillOpacity: 0.15 },
      }).addTo(basinLayer);
    }
    if (msg.centroid) {
      L.circleMarker(msg.centroid, {
        radius: 5, color: "#2c3e50", weight: 2, fillColor: "#f1c40f", fillOpacity: 1,
      })
        .bindTooltip("Basin centroid")
        .addTo(selectedLayer);
    }
    if (msg.gauge) {
      L.circleMarker([msg.gauge.lat, msg.gauge.lon], {
        radius: 8, color: "#000", weight: 2, fillColor: "#e67e22", fillOpacity: 1,
      })
        .bindTooltip(`<b>${msg.gauge.site_no}</b> ${msg.gauge.name}`, { permanent: false })
        .addTo(selectedLayer);
    }
    const target = msg.basin ? basinLayer : selectedLayer;
    if (target.getLayers().length) {
      map.fitBounds(target.getBounds(), { padding: [30, 30], maxZoom: 12 });
    }
  }

  Shiny.addCustomMessageHandler("hydro_map", function (msg) {
    if (!ensureMap()) return;
    if (msg.type === "gauges") showGauges(msg);
    else if (msg.type === "selection") showSelection(msg);
  });

  document.addEventListener("DOMContentLoaded", ensureMap);
  ensureMap();
})();
