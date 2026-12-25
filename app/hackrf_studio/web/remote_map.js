// Remote map: aircraft, ships, drones... from the app's trackers. No map tiles (no internet
// requests): positions are drawn over range rings around home. Labels are escaped (they come off the air).
'use strict';
(function () {
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const map = L.map('map', { zoomControl: true, attributionControl: false, preferCanvas: true }).setView([20, 0], 2);
  const KINDS = {
    aircraft: { color: '#ffd54f', id: ['icao', 'id'], label: ['callsign', 'icao', 'id'] },
    ships: { color: '#4fc3f7', id: ['mmsi', 'id'], label: ['name', 'shipname', 'mmsi', 'id'] },
    drones: { color: '#ff7043', id: ['id', 'serial'], label: ['id', 'serial', 'name'] },
    aprs: { color: '#66bb6a', id: ['call', 'id', 'name'], label: ['call', 'name', 'id'] },
    mesh: { color: '#ab47bc', id: ['id', 'node', 'name'], label: ['name', 'short', 'id', 'node'] },
  };
  const layers = {}, markers = {};
  let fitted = false, home = null, rings = null;
  const pick = (o, keys) => { for (const k of keys) if (o[k] != null && o[k] !== '') return o[k]; return null; };
  const num = (x) => typeof x === 'number' && isFinite(x);

  function update(data) {
    const counts = [];
    const all = [];
    if (data.home && num(data.home.lat) && num(data.home.lon)) setHome(data.home.lat, data.home.lon);
    for (const kind of Object.keys(data)) {
      const list = data[kind];
      if (!Array.isArray(list)) continue;
      const k = KINDS[kind] || { color: '#bbb', id: ['id', 'name'], label: ['name', 'id'] };
      const layer = layers[kind] || (layers[kind] = L.layerGroup().addTo(map));
      const seen = new Set();
      let onMap = 0;
      list.forEach((o, i) => {
        if (!o || typeof o !== 'object') return;
        let lat = o.lat, lon = o.lon;
        if (!num(lat) && num(o.op_lat)) { lat = o.op_lat; lon = o.op_lon; }
        if (!num(lat) || !num(lon)) return;
        onMap++;
        const id = kind + ':' + String(pick(o, k.id) ?? i);
        seen.add(id);
        const label = esc(pick(o, k.label) ?? '');
        let m = markers[id];
        if (!m) {
          m = markers[id] = L.circleMarker([lat, lon], { radius: 6, color: '#111', weight: 2, fillColor: k.color, fillOpacity: 0.95 })
            .addTo(layer).bindTooltip(label, { permanent: true, direction: 'right', offset: [8, 0], className: 'lbl' });
          m._kind = kind;
          m._trail = null;
        }
        m.setLatLng([lat, lon]);
        m.setTooltipContent(label);
        if (Array.isArray(o.trail) && o.trail.length > 1) {
          const pts = o.trail.filter((p) => Array.isArray(p) && num(p[0]) && num(p[1])).map((p) => [p[0], p[1]]);
          if (!m._trail) m._trail = L.polyline(pts, { color: k.color, weight: 2, opacity: 0.6 }).addTo(layer);
          else m._trail.setLatLngs(pts);
        }
        all.push([lat, lon]);
      });
      for (const id of Object.keys(markers)) {
        if (markers[id]._kind === kind && !seen.has(id)) {
          layer.removeLayer(markers[id]);
          if (markers[id]._trail) layer.removeLayer(markers[id]._trail);
          delete markers[id];
        }
      }
      if (list.length) counts.push(list.length + ' ' + kind + ' (' + onMap + ' on map)');
    }
    document.getElementById('counts').textContent = counts.length ? counts.join(' \u00b7 ') : 'Nothing tracked yet';
    if (!fitted) {
      if (all.length) { map.fitBounds(L.latLngBounds(all.concat(home ? [home] : [])).pad(0.2), { maxZoom: 11 }); fitted = true; }
      else if (home) { map.setView(home, 9); fitted = true; }
    }
  }
  function setHome(lat, lon) {
    if (home && home[0] === lat && home[1] === lon) return;
    home = [lat, lon];
    if (rings) map.removeLayer(rings);
    rings = L.layerGroup().addTo(map);
    L.circleMarker(home, { radius: 5, color: '#fff', weight: 2, fillColor: '#29b6f6', fillOpacity: 1 }).addTo(rings).bindTooltip('Home');
    for (const km of [10, 25, 50, 100, 200]) {
      L.circle(home, { radius: km * 1000, color: '#3a3f4a', weight: 1, fill: false, interactive: false }).addTo(rings);
    }
  }
  async function poll() {
    if (document.hidden) { setTimeout(poll, 2000); return; }      // no polling from a background tab
    try {
      const r = await fetch('/api/trackers', { credentials: 'same-origin', cache: 'no-store' });
      if (r.status === 401) { location.href = '/'; return; }
      if (r.ok) update(await r.json());
    } catch (e) { }
    setTimeout(poll, 2000);
  }
  poll();
})();
