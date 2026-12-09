// Leaflet map driven from Python with session.send_custom_message("geo_map", msg).
// Clicking a gauge sets the Shiny input `map_gauge_click` to its site number.
(function () {
  let map, gaugeLayer, basinLayer, networkLayer, contourLayer, selectedLayer, legend;

  function ensureMap() {
    if (map) return map;
    const el = document.getElementById("gauge_map");
    if (!el || typeof L === "undefined") return null;

    map = L.map(el, { preferCanvas: true }).setView([39, -97], 4);

    const topo = L.tileLayer(
      "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 16, attribution: "USGS The National Map" }
    );
    const relief = L.tileLayer(
      "https://basemap.nationalmap.gov/arcgis/rest/services/USGSShadedReliefOnly/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 16, attribution: "USGS The National Map: shaded relief" }
    );
    const openTopo = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
      maxZoom: 17,
      attribution:
        "&copy; OpenStreetMap contributors, SRTM | style &copy; OpenTopoMap (CC-BY-SA)",
    });
    const imagery = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 19, attribution: "Esri World Imagery" }
    );
    relief.addTo(map);

    basinLayer = L.featureGroup().addTo(map);
    contourLayer = L.featureGroup().addTo(map);
    networkLayer = L.featureGroup().addTo(map);
    gaugeLayer = L.featureGroup().addTo(map);
    selectedLayer = L.featureGroup().addTo(map);

    L.control
      .layers(
        {
          "Shaded relief (USGS)": relief,
          "Topographic, with contours (USGS)": topo,
          "OpenTopoMap": openTopo,
          Imagery: imagery,
        },
        {
          Gauges: gaugeLayer,
          Watershed: basinLayer,
          "Stream network": networkLayer,
          "Contour lines (3DEP)": contourLayer,
        },
        { collapsed: true }
      )
      .addTo(map);
    L.control.scale({ imperial: false }).addTo(map);

    legend = L.control({ position: "bottomright" });
    legend.onAdd = () => {
      const div = L.DomUtil.create("div", "map-legend");
      div.style.display = "none";
      return div;
    };
    legend.addTo(map);

    new ResizeObserver(() => map.invalidateSize()).observe(el);
    document.addEventListener("shown.bs.tab", () => map.invalidateSize());
    return map;
  }

  function showGauges(msg) {
    gaugeLayer.clearLayers();
    for (const g of msg.gauges) {
      L.circleMarker([g.lat, g.lon], {
        radius: 5, weight: 1, color: "#1d4e89", fillColor: "#4a90d9", fillOpacity: 0.85,
      })
        .bindTooltip(`<b>${g.site_no}</b> ${g.name}<br>drainage area ${g.area} km²`)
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
    networkLayer.clearLayers();
    contourLayer.clearLayers();
    selectedLayer.clearLayers();
    legend.getContainer().style.display = "none";
    if (msg.basin) {
      L.geoJSON(msg.basin, {
        style: { color: "#c0392b", weight: 2.5, fillColor: "#e74c3c", fillOpacity: 0.08 },
      }).addTo(basinLayer);
    }
    if (msg.gauge) {
      L.circleMarker([msg.gauge.lat, msg.gauge.lon], {
        radius: 8, color: "#000", weight: 2, fillColor: "#e67e22", fillOpacity: 1,
      })
        .bindTooltip(`<b>${msg.gauge.site_no}</b> ${msg.gauge.name} (outlet)`)
        .addTo(selectedLayer);
    }
    const target = msg.basin ? basinLayer : selectedLayer;
    if (target.getLayers().length) {
      map.fitBounds(target.getBounds(), { padding: [30, 30], maxZoom: 13 });
    }
  }

  function showNetwork(msg) {
    networkLayer.clearLayers();
    L.geoJSON(msg.network, {
      style: (f) => ({ color: f.properties.color, weight: f.properties.weight, opacity: 1 }),
      onEachFeature: (f, layer) => layer.bindTooltip(f.properties.label, { sticky: true }),
    }).addTo(networkLayer);
    const div = legend.getContainer();
    div.innerHTML = msg.legend;
    div.style.display = "block";
  }

  function showContours(msg) {
    contourLayer.clearLayers();
    if (!msg.contours) return;
    L.geoJSON(msg.contours, {
      style: (f) => ({
        color: "#7a4b1e",
        weight: f.properties.major ? 1.4 : 0.7,
        opacity: f.properties.major ? 0.9 : 0.6,
      }),
      onEachFeature: (f, layer) =>
        layer.bindTooltip(`${f.properties.elev} m`, { sticky: true }),
    }).addTo(contourLayer);
  }

  Shiny.addCustomMessageHandler("geo_map", function (msg) {
    if (!ensureMap()) return;
    if (msg.type === "gauges") showGauges(msg);
    else if (msg.type === "selection") showSelection(msg);
    else if (msg.type === "network") showNetwork(msg);
    else if (msg.type === "contours") showContours(msg);
  });

  document.addEventListener("DOMContentLoaded", ensureMap);
  ensureMap();
})();
