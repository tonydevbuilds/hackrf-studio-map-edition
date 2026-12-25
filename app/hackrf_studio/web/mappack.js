// Map packs: extra layers for one area (pipes, power lines, zoning, radio sites...), drawn on one canvas under the
// planes, ships and drones. A pack is data only (see mappacks.py); pack.json says how each layer looks:
//   group  [title, [layer, ...]]
//   layer  {id, n: name, c: colour, cd: colour on dark maps, cls: [class, ...], note, pk: kind of area file,
//           lo: zoom from which the area files replace the overview, co: company shown first, by: popup title}
//   class  {l: label, z: from this zoom, t: write a line's name, or a point's extra text, from this zoom} and one of: line {w, d: dash, tie, cs: casing}, area {f: opacity, s: outline},
//          point {p: ci|ring|sq|tri|dia|plus|star, r: radius, cone}
// Shapes are [class, name, detail, geometry, extra] with coordinates in 1/100000 degree, each step from the one before.
'use strict';
(() => {
  const packs = {};
  const DARK = { water: '#0c2734', land: '#1d2224', out: '#13171a', edge: '#8b9694', lake: '#123646', river: '#1f556b',
                 halo: '#15191b', ink: '#edf1f0', soft: '#a3aeac', panel: '#15191b', name: '#8fc6dc', house: '#e6cfa8',
                 wall: '#2d3437', walledge: '#434c50', road: '#3a4347', roadedge: '#5c676c', roadfar: '#4a5357' };
  const LIGHT = { water: '#b9dcea', land: '#ffffff', out: '#e9e8e3', edge: '#6c7573', lake: '#b9dcea', river: '#8cc3da',
                  halo: '#ffffff', ink: '#14191b', soft: '#56605f', panel: '#ffffff', name: '#1d6f8f', house: '#5a3d14',
                  wall: '#e4e1da', walledge: '#c6c1b6', road: '#ffffff', roadedge: '#b3b9bb', roadfar: '#c3c8ca' };
  let dark = true, css = DARK;
  const FONT = '"Segoe UI",Roboto,Arial,sans-serif';

  const el = (tag, props, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };

  // ---- geometry: web-mercator world units, 0..256
  const mx = lon => (lon + 180) / 360 * 256;
  const my = lat => { const s = Math.sin(Math.max(-85, Math.min(85, lat)) * Math.PI / 180); return 128 - 128 * Math.log((1 + s) / (1 - s)) / (2 * Math.PI); };
  const part = a => {
    const n = a.length >> 1, p = new Float64Array(n * 2), b = [1e9, 1e9, -1e9, -1e9];
    for (let i = 0, x = 0, y = 0; i < n; i++) {
      x += a[i * 2]; y += a[i * 2 + 1];
      const u = mx(x / 1e5), v = my(y / 1e5);
      p[i * 2] = u; p[i * 2 + 1] = v;
      if (u < b[0]) b[0] = u; if (v < b[1]) b[1] = v; if (u > b[2]) b[2] = u; if (v > b[3]) b[3] = v;
    }
    p.b = b;
    return p;
  };
  const uni = (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])];
  const shapes = j => j.map(([c, n, d, g, r]) => {
    if (typeof g[0] === 'number') return { c, n, d, r, x: mx(g[0] / 1e5), y: my(g[1] / 1e5) };
    g = g.map(part);
    return { c, n, d, g, b: g.map(p => p.b).reduce(uni) };
  });
  const houses = j => { let x = 0, y = 0; return j.map(r => { const a = r.slice(); x = a[0] += x; y = a[1] += y; return part(a); }); };
  const doors = j => j.map(([s, n, a]) => { const p = part(a); return { s, n, p, b: p.b }; });
  const inside = (f, x, y) => {
    if (x < f.b[0] || x > f.b[2] || y < f.b[1] || y > f.b[3]) return false;
    let r = false;
    for (const p of f.g)
      for (let n = p.length, i = 0, j = n - 2; i < n; j = i, i += 2)
        if (p[i + 1] > y !== p[j + 1] > y && x < (p[j] - p[i]) * (y - p[i + 1]) / (p[j + 1] - p[i + 1]) + p[i]) r = !r;
    return r;
  };
  const middle = f => {
    const x = (f.b[0] + f.b[2]) / 2, y = (f.b[1] + f.b[3]) / 2;
    if (inside(f, x, y)) return [x, y];
    for (let i = 1; i < 20; i++) for (const k of [1, -1]) {
      const q = y + k * i * (f.b[3] - f.b[1]) / 40;
      for (let j = 1; j < 20; j++) { const u = f.b[0] + j * (f.b[2] - f.b[0]) / 20; if (inside(f, u, q)) return [u, q]; }
    }
    return [x, y];
  };

  // ---- files: XMLHttpRequest, because fetch() can't open file: addresses
  const read = url => new Promise((ok, bad) => {
    const q = new XMLHttpRequest();
    q.open('GET', url);
    q.onload = () => { try { ok(JSON.parse(q.responseText)); } catch (e) { bad(e); } };
    q.onerror = bad;
    q.send();
  });

  // ---- drawing helpers
  const lift = h => { const n = parseInt(h.slice(1), 16), f = v => Math.round(v + (255 - v) * .34); return `rgb(${f(n >> 16)},${f(n >> 8 & 255)},${f(n & 255)})`; };
  const colour = (l, k) => k && k.c ? (dark ? lift(k.c) : k.c) : dark ? l.cd || lift(l.c) : l.c;
  const themed = v => css[v.replace('--', '')];
  const shape = (g, s, x, y, r) => {
    g.beginPath();
    if (s === 'ci' || s === 'ring') g.arc(x, y, r, 0, 7);
    else if (s === 'sq') g.rect(x - r * .9, y - r * .9, r * 1.8, r * 1.8);
    else if (s === 'tri') { g.moveTo(x, y - r * 1.15); g.lineTo(x + r * 1.1, y + r * .85); g.lineTo(x - r * 1.1, y + r * .85); g.closePath(); }
    else if (s === 'dia') { g.moveTo(x, y - r * 1.2); g.lineTo(x + r * 1.2, y); g.lineTo(x, y + r * 1.2); g.lineTo(x - r * 1.2, y); g.closePath(); }
    else if (s === 'plus') { const a = r * .38; g.rect(x - a, y - r, a * 2, r * 2); g.rect(x - r, y - a, r - a, a * 2); g.rect(x + a, y - a, r - a, a * 2); }
    else for (let i = 0; i < 10; i++) {
      const q = i % 2 ? r * .45 : r, t = i * Math.PI / 5;
      g[i ? 'lineTo' : 'moveTo'](x + q * Math.sin(t), y - q * Math.cos(t));
      if (i === 9) g.closePath();
    }
  };
  const dot = (g, k, x, y, r, c) => {
    shape(g, k, x, y, r);
    if (k === 'ring') { g.fillStyle = css.halo; g.fill(); g.strokeStyle = c; g.lineWidth = Math.max(1, r * .45); g.stroke(); return; }
    g.fillStyle = c;
    if (r > 2) { g.strokeStyle = css.halo; g.lineWidth = k === 'plus' ? 2.4 : 1.6; g.stroke(); }
    g.fill();
  };
  // Ends with lineTo, not closePath, which is very slow on a path with thousands of shapes.
  const trace = (g, p, V, close) => {
    const { s, ox, oy } = V, n = p.length;
    let X = p[0] * s - ox, Y = p[1] * s - oy;
    g.moveTo(X, Y);
    for (let i = 2; i < n; i += 2) {
      const x = p[i] * s - ox, y = p[i + 1] * s - oy;
      if (i < n - 2 && Math.abs(x - X) + Math.abs(y - Y) < 1.1) continue;
      g.lineTo(x, y); X = x; Y = y;
    }
    if (close) g.lineTo(p[0] * s - ox, p[1] * s - oy);
  };

  class Pack {
    constructor(url, info, saved) {
      this.url = url; this.info = info;
      this.layers = info.groups.flatMap(g => g[1]);
      this.by = Object.fromEntries(this.layers.map(l => [l.id, l]));
      this.data = {}; this.files = {}; this.index = null; this.pending = 0; this.msg = '';
      for (const [kind] of info.packs || []) this.files[kind] = new Map();
      this.on = new Set(((saved && saved.on) || info.on || []).filter(i => this.by[i]));
      this.plain = !!(saved && saved.plain);
      this.co = {};
      for (const l of this.layers) if (l.co) this.co[l.id] = (saved && saved.co && saved.co[l.id]) || l.co;
      this.hide = Object.assign({}, saved && saved.hide);
      for (const l of this.layers) { l.all = l.cls; this.trim(l); }
      this.panel();
      this.start();
    }

    // A part that is switched off is blanked out of the layer's classes, and all the drawing skips blanks.
    trim(l) { l.cls = l.all.map((k, i) => ((this.hide[l.id] || []).includes(i) ? null : k)); }
    part(l, i, on) {
      this.hide[l.id] = (this.hide[l.id] || []).filter(j => j !== i).concat(on ? [] : [i]);
      if (!this.hide[l.id].length) delete this.hide[l.id];
      this.trim(l); redraw(); report();
    }

    // ---- loading
    start() {
      for (const i of this.on) this.load(i);
      if (this.plain) this.load('base');
      this.areas();
    }
    load(id) {
      if (id === 'labels') return this.load('places');
      if (this.by[id] && this.by[id].pack) return this.areas();
      const need = this.data[id];
      if (need) return need;
      this.pending++; this.say();
      const p = this.data[id] = read(`${this.url}data/${id}.json`).then(j => {
        this.data[id].v = id === 'places' ? j : shapes(j);
      }).catch(() => {
        delete this.data[id];
        const l = this.by[id];
        this.msg = `Could not load ${l ? l.n : 'the background'}.`;
        if (l) { this.on.delete(id); this.changed(); } else this.plain = false;
      }).finally(() => { this.pending--; this.list(); redraw(); });
      return p;
    }
    async areas() {
      const z = map.getZoom(), want = (this.info.packs || []).filter(k => z >= k[1] && this.on.has(k[2]));
      if (!want.length) return;
      this.index = this.index || read(`${this.url}data/packs.json`).catch(() => { this.index = null; return {}; });
      const index = await this.index, b = map.getBounds().pad(.15);
      for (const [kind] of want)
        for (const [f, x0, y0, x1, y1] of index[kind] || [])
          if (!this.files[kind].has(f) && x0 < b.getEast() && x1 > b.getWest() && y0 < b.getNorth() && y1 > b.getSouth()) this.area(kind, f);
    }
    area(kind, f) {
      this.files[kind].set(f, null);
      this.pending++; this.say();
      read(`${this.url}data/${f}.json`)
        .then(j => this.files[kind].set(f, kind === 'bl' ? houses(j) : kind === 'ad' ? doors(j) : shapes(j)))
        .catch(() => this.files[kind].delete(f))
        .finally(() => { this.pending--; this.say(); redraw(); });
    }
    *areaFiles(kind) { if (this.files[kind]) for (const F of this.files[kind].values()) if (F) yield F; }
    has(id) { return this.on.has(id) && this.data[id] && this.data[id].v; }
    detailed(l, z) { return l.lo && z >= l.lo && !this.areaFiles(l.pk).next().done; }
    chosen(l, d) {                                   // only the picked company's areas
      if (!l.co) return d;
      d.by = d.by || d.reduce((o, f) => { if (f.g) (o[f.n] = o[f.n] || []).push(f); return o; }, {});
      return d.by[this.co[l.id]] || [];
    }

    // ---- painting
    paint(g, V) {
      const { z } = V, active = this.info.order.filter(i => this.has(i));
      if (this.plain && this.data.base && this.data.base.v) this.background(g, V, this.data.base.v);
      for (const i of active) {
        const l = this.by[i];
        if (this.detailed(l, z)) for (const F of this.areaFiles(l.pk)) this.fill(g, V, l, F);
        else this.fill(g, V, l, this.chosen(l, this.data[i].v));
      }
      if (this.on.has('streets') && z >= 12.5) this.streets(g, V);
      for (const i of active) { this.lines(g, V, this.by[i], this.data[i].v); for (const F of this.areaFiles(this.by[i].pk)) this.lines(g, V, this.by[i], F); }
      for (const i of active) { this.points(g, V, this.by[i], this.data[i].v); for (const F of this.areaFiles(this.by[i].pk)) this.points(g, V, this.by[i], F); }
      this.names(g, V);
    }
    background(g, V, base) {
      g.fillStyle = css.water; g.fillRect(0, 0, V.W, V.H);
      for (const [c, name] of [[0, 'out'], [1, 'land']]) {
        g.beginPath();
        for (const f of base) if (f.c === c && V.sees(f.b)) for (const p of f.g) trace(g, p, V, true);
        g.fillStyle = css[name]; g.fill('evenodd');
        g.strokeStyle = css.edge; g.globalAlpha = c ? 1 : .35; g.lineWidth = c ? 1.3 : .7; g.stroke(); g.globalAlpha = 1;
      }
    }
    fill(g, V, l, d) {
      l.cls.forEach((k, c) => {
        if (!k || k.f == null || V.z < (k.z || 0)) return;
        const min = k.fill ? 1.2 / V.s : 0, col = colour(l, k);
        g.beginPath();
        for (const f of d) if (f.g && f.c === c && V.sees(f.b) && f.b[2] - f.b[0] > min) for (const p of f.g) if (V.sees(p.b)) trace(g, p, V, true);
        if (k.f) { g.globalAlpha = k.f; g.fillStyle = k.fill ? themed(k.fill) : col; g.fill('evenodd'); g.globalAlpha = 1; }
        if (k.s || !k.fill) {
          g.strokeStyle = col;
          g.lineWidth = (k.s || .8) * (l.id === 'counties' ? (V.z > 11 ? 2.2 : V.z > 8.5 ? 1.6 : 1) : 1);
          g.setLineDash(l.id === 'towns' ? [4, 3] : []); g.stroke(); g.setLineDash([]);
        }
      });
    }
    lines(g, V, l, d) {
      const { z } = V, grow = Math.min(1.7, Math.max(.62, (z - 4) / 5.2));
      for (let i = l.cls.length - 1; i >= 0; i--) {
        const k = l.cls[i];
        if (!k || !k.w || z < (k.z || 0)) continue;
        const w = k.w * grow;
        g.beginPath();
        for (const f of d) if (f.g && f.c === i && V.sees(f.b)) for (const p of f.g) if (V.sees(p.b)) trace(g, p, V);
        if (k.cs && z > 7) { g.strokeStyle = css.halo; g.lineWidth = w + 2; g.stroke(); }
        g.strokeStyle = k.col ? themed(k.col) : colour(l, k);
        g.lineWidth = w * (k.z >= 10 && k.z < 12 ? (z < 12.5 ? .6 : z < 14 ? .8 : 1.25) : 1);
        g.setLineDash(k.d || []); g.stroke();
        if (k.tie && z >= 8.5) { g.lineCap = 'butt'; g.lineWidth = w * 3; g.setLineDash([1.2, z < 11 ? 7 : 11]); g.stroke(); g.lineCap = 'round'; }
        g.setLineDash([]);
      }
    }
    points(g, V, l, d) {
      const { z, s, ox, oy, v } = V, grow = z < 7.5 ? .62 : z < 9 ? .8 : z < 11 ? 1 : 1.25, q = 10 / s;
      const sees = f => f.x > v[0] - q && f.x < v[2] + q && f.y > v[1] - q && f.y < v[3] + q;
      for (let i = l.cls.length - 1; i >= 0; i--) {
        const k = l.cls[i];
        if (!k || !k.p || z < (k.z || 0)) continue;
        const c = colour(l, k), r = Math.max(1.3, k.r * grow);
        if (k.cone && z >= 13) {                     // the way a camera faces
          g.fillStyle = '#ffb000'; g.globalAlpha = .5;
          for (const f of d) if (!f.g && f.c === i && typeof f.r === 'number' && sees(f)) {
            const x = f.x * s - ox, y = f.y * s - oy, t = (f.r - 90) * Math.PI / 180;
            g.beginPath(); g.moveTo(x, y); g.arc(x, y, z < 15 ? 22 : 36, t - .38, t + .38); g.closePath(); g.fill();
          }
          g.globalAlpha = 1;
        }
        for (const f of d) if (!f.g && f.c === i && sees(f)) dot(g, k.p, f.x * s - ox, f.y * s - oy, r, c);
      }
    }
    streets(g, V) {
      const { z } = V;
      if (z >= 14.75) {
        g.beginPath();
        for (const P of this.areaFiles('bl')) for (const p of P) if (V.sees(p.b)) trace(g, p, V, true);
        g.fillStyle = css.wall; g.fill(); g.strokeStyle = css.walledge; g.lineWidth = .7; g.stroke();
      }
      const w = z < 13.5 ? 1 : z < 14.5 ? 2.6 : z < 15.5 ? 5 : z < 16.5 ? 8 : 12;
      for (const pass of z < 14 ? [1] : [0, 1]) for (const c of [1, 0, 2]) {
        const k = c === 1 ? w * .6 : c ? w * 1.45 : w;
        g.beginPath();
        for (const F of this.areaFiles('st')) for (const f of F) if (f.c === c && V.sees(f.b)) for (const p of f.g) if (V.sees(p.b)) trace(g, p, V);
        g.lineWidth = pass ? k : k + 1.6; g.strokeStyle = z < 14 ? css.roadfar : pass ? css.road : css.roadedge; g.stroke();
      }
    }
    names(g, V) {
      const { z, s, ox, oy, W, H } = V, used = [];
      const free = (x, y, w, h) => {
        const b = [x - w / 2 - 3, y - h / 2 - 2, x + w / 2 + 3, y + h / 2 + 2];
        if (used.some(o => b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3])) return false;
        used.push(b); return true;
      };
      g.textAlign = 'center'; g.textBaseline = 'middle';
      const put = (t, x, y, weight, size, c) => {
        if (x < -40 || y < -10 || x > W + 40 || y > H + 10) return;
        g.font = `${weight} ${size}px ${FONT}`;
        if (!free(x, y, g.measureText(t).width, size)) return;
        g.lineWidth = 3.4; g.strokeStyle = css.halo; g.strokeText(t, x, y); g.fillStyle = c; g.fillText(t, x, y);
      };
      if (this.on.has('labels') && this.data.places && this.data.places.v) {
        const P = this.data.places.v, cap = z < 6.5 ? 1 : z < 7 ? 6 : z < 7.75 ? 14 : z < 8.5 ? 34 : z < 9.5 ? 110 : z < 10.5 ? 320 : z < 11.5 ? 900 : 9999;
        for (const [, n, pop, q] of P.slice(0, cap))
          put(n, mx(q[0] / 1e5) * s - ox, my(q[1] / 1e5) * s - oy - 9, pop > 6e4 ? 700 : 600, pop > 2e5 ? 17 : pop > 5e4 ? 15 : 13, css.ink);
      }
      if (this.has('highways') && z >= 7.5) this.shields(g, V, free);
      for (const i of this.info.order) if (this.has(i)) this.by[i].cls.forEach((k, c) => {   // a repeater's frequency, a depth line's depth
        if (!k || !k.t || z < k.t) return;
        const col = colour(this.by[i], k);
        for (const f of this.data[i].v) {
          if (f.c !== c) continue;
          if (!f.g) { if (typeof f.r === 'string') put(f.r, f.x * s - ox, f.y * s - oy - 14, 700, 13, col); continue; }
          if (V.sees(f.b)) for (const p of f.g) if (V.sees(p.b) && (p.b[2] - p.b[0] + p.b[3] - p.b[1]) * s > 90) {
            const m = (p.length >> 2) * 2;
            put(f.n, p[m] * s - ox, p[m + 1] * s - oy, 600, 11, col);
          }
        }
      });
      if (this.on.has('streets') && z >= 14.25) this.streetNames(g, V, used);
      if (this.on.has('addr') && z >= 16.75) {
        const size = z < 17.5 ? 11 : z < 18.5 ? 13 : 15;
        for (const F of this.areaFiles('ad')) for (const h of F) if (V.sees(h.b)) h.n.forEach((n, i) => {
          const x = h.p[i * 2] * s - ox, y = h.p[i * 2 + 1] * s - oy;
          if (x > 0 && y > 0 && x < W && y < H) put(String(n), x, y, 600, size, css.house);
        });
      }
      if (this.has('counties') && z >= 7.5 && z < 11) {
        const seen = new Set(), size = f => (f.b[2] - f.b[0]) * (f.b[3] - f.b[1]);
        for (const f of [...this.data.counties.v].sort((a, b) => size(b) - size(a))) {
          if (seen.has(f.n)) continue;
          seen.add(f.n);
          if (!V.sees(f.b)) continue;
          f.m = f.m || middle(f);
          put(f.n + (z > 8.5 ? ' County' : ''), f.m[0] * s - ox, f.m[1] * s - oy, 600, 13, css.soft);
        }
      }
      if (this.has('water') && z >= 9)
        for (const d of this.detailed(this.by.water, z) ? this.areaFiles(this.by.water.pk) : [this.data.water.v]) for (const f of d) if (!f.c && this.by.water.cls[0] && f.n && V.sees(f.b) && (f.b[2] - f.b[0]) * s > 70) {
          f.m = f.m || middle(f);
          put(f.n, f.m[0] * s - ox, f.m[1] * s - oy, 'italic 600', 13, css.name);
        }
    }
    shields(g, V, free) {                            // highway numbers
      const { z, s, ox, oy, W, H } = V, seen = [];
      g.font = `700 12px ${FONT}`;
      for (const f of this.data.highways.v) {
        if (f.c > 2 || !this.by.highways.cls[f.c] || !/^(I-|US |WI |[A-Z]{2} )\d/.test(f.n) || z < (f.c ? (f.c > 1 ? 9.5 : 8.5) : 7.5) || !V.sees(f.b)) continue;
        const t = f.n.split(' / ')[0], big = t[0] === 'I';
        for (const p of f.g) {
          if (!V.sees(p.b) || (p.b[2] - p.b[0] + p.b[3] - p.b[1]) * s < 60) continue;
          const m = (p.length >> 2) * 2, x = p[m] * s - ox, y = p[m + 1] * s - oy;
          if (x < 0 || y < 0 || x > W || y > H || seen.some(o => o[0] === t && Math.hypot(o[1] - x, o[2] - y) < 330)) continue;
          const w = g.measureText(t).width + 10;
          if (!free(x, y, w, 17)) continue;
          seen.push([t, x, y]);
          g.beginPath(); g.roundRect(x - w / 2, y - 9, w, 18, 4); g.fillStyle = big ? '#1f4e9c' : css.panel; g.fill();
          g.lineWidth = 1.2; g.strokeStyle = big ? '#fff' : css.soft; g.stroke();
          g.fillStyle = big ? '#fff' : css.ink; g.fillText(t, x, y + 1);
        }
      }
    }
    streetNames(g, V, used) {
      const { z, s, ox, oy, W, H } = V, done = [];
      const hit = b => used.some(o => b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3]);
      g.font = `600 ${z < 16 ? 12 : 14}px ${FONT}`;
      for (const F of this.areaFiles('st')) for (const f of F) {
        if (!f.n || !V.sees(f.b)) continue;
        const tw = g.measureText(f.n).width;
        for (const p of f.g) {
          if (!V.sees(p.b)) continue;
          let best = null;
          for (let i = 2; i < p.length; i += 2) {    // the longest straight piece on screen
            const ax = p[i - 2] * s - ox, ay = p[i - 1] * s - oy, bx = p[i] * s - ox, by = p[i + 1] * s - oy, len = Math.hypot(bx - ax, by - ay);
            if (len < tw * .8 + 6) continue;
            const near = Math.max(0, Math.min(1, ((W / 2 - ax) * (bx - ax) + (H / 2 - ay) * (by - ay)) / (len * len)));
            const pad = (tw / 2 + 4) / len, q = Math.max(pad, Math.min(1 - pad, near)), t = q > 0 && q < 1 ? q : .5;
            const x = ax + (bx - ax) * t, y = ay + (by - ay) * t;
            if (x < 20 || y < 10 || x > W - 20 || y > H - 10) continue;
            if (!best || len > best.len) best = { len, x, y, a: Math.atan2(by - ay, bx - ax) };
          }
          if (!best || done.some(d => d[0] === f.n && Math.hypot(d[1] - best.x, d[2] - best.y) < 420)) continue;
          let { x, y, a } = best;
          if (a > Math.PI / 2) a -= Math.PI; else if (a < -Math.PI / 2) a += Math.PI;
          const n = Math.max(1, Math.ceil(tw / 14)), boxes = [];
          for (let i = 0; i <= n; i++) { const u = (i / n - .5) * tw, X = x + u * Math.cos(a), Y = y + u * Math.sin(a); boxes.push([X - 7, Y - 7, X + 7, Y + 7]); }
          if (boxes.some(hit)) continue;
          used.push(...boxes); done.push([f.n, x, y]);
          g.save(); g.translate(x, y); g.rotate(a);
          g.lineWidth = 3.2; g.strokeStyle = css.halo; g.strokeText(f.n, 0, 1); g.fillStyle = css.ink; g.fillText(f.n, 0, 1);
          g.restore();
        }
      }
    }

    // ---- what is at a point: [{rank, colour, title, text}]
    at(latlng) {
      const z = map.getZoom(), s = 2 ** z, p = map.project(latlng), x = p.x / s, y = p.y / s, reach = 11, out = [];
      const away = f => {                            // pixels
        if (!f.g) return Math.hypot(f.x - x, f.y - y) * s;
        const m = reach / s;
        let d = 1e9;
        const far = b => x < b[0] - m || x > b[2] + m || y < b[1] - m || y > b[3] + m;
        if (far(f.b)) return d;
        for (const q of f.g) if (!far(q.b)) for (let i = 2; i < q.length; i += 2) {
          const ax = q[i - 2], ay = q[i - 1], bx = q[i] - ax, by = q[i + 1] - ay;
          const t = Math.max(0, Math.min(1, ((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by || 1)));
          d = Math.min(d, Math.hypot(ax + t * bx - x, ay + t * by - y));
        }
        return d * s;
      };
      for (const i of this.info.order) {
        const l = this.by[i];
        if (!l || !this.has(i) || i === 'counties' || i === 'towns') continue;
        if (l.co) {
          const here = new Map();
          for (const f of this.data[i].v) if (f.g && inside(f, x, y)) here.set(f.n, [...new Set([...(here.get(f.n) || []), f.c])].sort());
          const text = [...here].sort((a, b) => (b[0] === this.co[i]) - (a[0] === this.co[i]) || (a[0] < b[0] ? -1 : 1))
            .map(([n, c]) => `${n}: ${c.map(j => l.all[j].l.toLowerCase()).join(', ')}`).join(' · ');
          if (text) out.push({ rank: 95, colour: colour(l), title: l.by || l.n, text });
        }
        const over = this.data[i].v, fine = this.detailed(l, z), sets = [over, ...(!l.lo || fine ? this.areaFiles(l.pk) : [])];
        for (const d of sets) for (const f of d) {
          const k = l.cls[f.c];
          if (!k || z < (k.z || 0) || (l.co && f.g) || (fine && d === over && k.f != null)) continue;
          if (k.f != null) {
            if ((f.n || l.lo) && inside(f, x, y)) out.push({ rank: 90, colour: colour(l, k), title: f.n || k.l, text: [f.n ? k.l : '', f.d].filter(Boolean).join(' · ') });
          } else {
            const far = away(f);
            if (far < reach) out.push({ rank: far + (f.g ? 14 : 0), colour: colour(l, k), title: f.n || k.l, text: [f.n && f.n !== k.l ? k.l : '', f.d].filter(Boolean).join(' · ') });
          }
        }
      }
      return out;
    }

    // ---- panel
    panel() {
      this.box = el('div', { className: 'mp' });
      L.DomEvent.disableClickPropagation(this.box); L.DomEvent.disableScrollPropagation(this.box);
      this.open = false;
      const C = L.Control.extend({ options: { position: 'topleft' }, onAdd: () => this.box });
      this.control = new C().addTo(map);
      this.list();
    }
    say() { const s = this.box.querySelector('.say'); if (s) s.textContent = this.pending ? 'Loading…' : this.msg; }
    set(ids) { this.msg = ''; this.on.clear(); for (const i of ids) this.on.add(i); for (const i of ids) this.load(i); this.changed(); }
    changed() { this.areas(); this.list(); redraw(); report(); }
    toggle(id, on) {
      this.msg = '';
      if (on) { this.on.add(id); this.load(id); } else this.on.delete(id);
      this.changed();
    }
    list() {
      const top = this.scroller ? this.scroller.scrollTop : 0, body = el('div', { className: 'body', hidden: !this.open });
      const row = (name, on, change, col) => {
        const i = el('input', { type: 'checkbox', className: 'sw', checked: on, onchange: () => change(i.checked) });
        return el('label', {}, i, el('i', { style: `background:${col || 'none'}` }), name);
      };
      body.append(el('div', { className: 'all' },
        el('button', { textContent: 'All on', onclick: () => this.set(this.layers.map(l => l.id)) }),
        el('button', { textContent: 'All off', onclick: () => this.set([]) }),
        el('button', { textContent: 'Reset', onclick: () => {
          for (const l of this.layers) if (l.co) this.co[l.id] = l.co;
          this.hide = {}; this.layers.forEach(l => this.trim(l));
          this.plain = false; this.set(this.info.on || []);
        } })));
      body.append(row('Plain background (works offline)', this.plain, v => { this.plain = v; if (v) this.load('base'); this.changed(); }));
      body.append(el('h4', { textContent: 'Live from your radio' }));
      for (const [name, layer] of Object.entries(liveLayers))
        body.append(row(name, map.hasLayer(layer), v => (v ? map.addLayer(layer) : map.removeLayer(layer))));
      for (const [title, layers] of this.info.groups) {
        body.append(el('h4', { textContent: title }));
        for (const l of layers) {
          body.append(row(l.n, this.on.has(l.id), v => this.toggle(l.id, v), colour(l)));
          if (this.on.has(l.id)) body.append(this.key(l));
        }
      }
      if (this.info.credit) body.append(el('p', { textContent: this.info.credit }));
      this.box.replaceChildren(
        el('button', { className: 'head', textContent: `🗺 ${this.info.name} layers`, title: 'Show or hide the list of layers',
                       onclick: () => { this.open = !this.open; this.list(); } }),
        el('div', { className: 'say' }), body);
      this.scroller = body; body.scrollTop = top;
      this.say();
    }
    key(l) {
      const d = el('div', { className: 'key' });
      if (l.co && this.has(l.id)) {
        const n = new Map(), seen = new Set();
        for (const f of this.data[l.id].v) if (f.g) {
          if (!n.has(f.n)) n.set(f.n, 0);
          if (!seen.has(f.n + f.c)) { seen.add(f.n + f.c); n.set(f.n, n.get(f.n) + (+String(f.d).replace(/,/g, '') || 0)); }
        }
        const q = el('select', { title: 'Company to show', onchange: () => { this.co[l.id] = q.value; redraw(); report(); } });
        for (const [name] of [...n].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)))
          q.append(el('option', { value: name, textContent: name, selected: name === this.co[l.id] }));
        d.append(q);
      }
      if (l.all.filter(Boolean).length > 1) l.all.forEach((k, i) => {
        if (!k) return;
        const box = el('input', { type: 'checkbox', className: 'sw', checked: !!l.cls[i], onchange: () => this.part(l, i, box.checked) });
        d.append(el('label', {}, box, el('i', { style: `background:${k.fill ? themed(k.fill) : k.col ? themed(k.col) : colour(l, k)}` }), k.l + (k.z > 8 ? ' (zoom in)' : '')));
      });
      if (l.note) d.append(el('p', { textContent: l.note }));
      return d;
    }
    state() { return { on: [...this.on], co: this.co, plain: this.plain, hide: this.hide }; }
  }

  // ---- one canvas for all packs, under the planes and ships
  map.createPane('mappack').style.zIndex = 350;
  map.getPane('mappack').style.pointerEvents = 'none';
  const Canvas = L.Renderer.extend({
    options: { padding: .4, pane: 'mappack' },
    _initContainer() { this._container = document.createElement('canvas'); },
    _update() {
      if (this._map._animatingZoom && this._bounds) return;
      L.Renderer.prototype._update.call(this);
      const b = this._bounds, size = b.getSize(), c = this._container, r = Math.min(2, devicePixelRatio || 1);
      L.DomUtil.setPosition(c, b.min);
      c.width = size.x * r; c.height = size.y * r; c.style.width = size.x + 'px'; c.style.height = size.y + 'px';
      const g = c.getContext('2d'), z = map.getZoom(), s = 2 ** z, o = map.getPixelOrigin(), ox = o.x + b.min.x, oy = o.y + b.min.y;
      const v = [ox / s, oy / s, (ox + size.x) / s, (oy + size.y) / s];
      g.scale(r, r); g.lineCap = g.lineJoin = 'round';
      const V = { z, s, ox, oy, W: size.x, H: size.y, v, sees: q => q[2] >= v[0] && q[0] <= v[2] && q[3] >= v[1] && q[1] <= v[3] };
      for (const p of Object.values(packs)) p.paint(g, V);
      const plain = Object.values(packs).some(p => p.plain);
      map.getContainer().style.background = plain ? css.out : '';        // the same shade past the edge while zooming
    },
  });
  const canvas = new Canvas().addTo(map);
  let frame = 0;
  const redraw = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(() => canvas._update()); };
  const states = () => Object.fromEntries(Object.entries(packs).map(([k, p]) => [k, p.state()]));
  // The app watches the page's title to remember which layers are on.
  const report = () => { document.title = 'mappacks:' + JSON.stringify(states()); };

  // A long drag: draw again before the edge of the canvas comes into view, not only when the mouse is let go.
  map.on('move', () => {
    if (!canvas._bounds || map._animatingZoom || !Object.keys(packs).length) return;
    const size = map.getSize(), tl = map.containerPointToLayerPoint([0, 0]), b = canvas._bounds, room = size.x * .08;
    if (tl.x - room < b.min.x || tl.y - room < b.min.y || tl.x + size.x + room > b.max.x || tl.y + size.y + room > b.max.y) canvas._update();
  });
  map.on('moveend', () => { for (const p of Object.values(packs)) p.areas(); });
  map.on('baselayerchange', e => {
    dark = e.name === 'Dark' || e.name === 'Satellite'; css = dark ? DARK : LIGHT;
    for (const p of Object.values(packs)) p.list();
    redraw();
  });
  map.on('layeradd layerremove', e => {                // the map's own layer menu can switch the live layers too
    if (Object.values(liveLayers).includes(e.layer)) for (const p of Object.values(packs)) p.list();
  });
  map.on('click', e => {
    const seen = new Set(), hits = Object.values(packs).flatMap(p => p.at(e.latlng)).sort((a, b) => a.rank - b.rank)
      .filter(h => !seen.has(h.title + h.text) && seen.add(h.title + h.text));
    if (!hits.length) return;
    const box = el('div', { className: 'mphits' });      // text only: names in a pack are never treated as HTML
    for (const h of hits.slice(0, 8)) box.append(el('div', {}, el('i', { style: `background:${h.colour}` }), el('b', { textContent: h.title }), el('br'), h.text));
    if (hits.length > 8) box.append(el('div', { textContent: `and ${hits.length - 8} more here. Zoom in to separate them.` }));
    L.popup({ maxWidth: 320 }).setLatLng(e.latlng).setContent(box).openOn(map);
  });

  window.mapPackAdd = (url, info, saved) => { window.mapPackRemove(info.id); packs[info.id] = new Pack(url, info, saved); redraw(); };
  window.mapPackRemove = id => { if (packs[id]) { packs[id].control.remove(); delete packs[id]; canvas._update(); } };
  window.mapPackShow = id => { if (packs[id]) map.fitBounds(packs[id].info.bounds); };
  window.mapPackState = states;
  window.mapPackBusy = () => Object.values(packs).reduce((n, p) => n + p.pending, 0);
})();
