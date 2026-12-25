// HackRF Studio remote page. Every string from the server goes into the page with textContent.
'use strict';
(function () {
  const $ = (id) => document.getElementById(id);
  let ws = null, control = false, modes = [], state = {}, presets = [], recvNames = '';
  let reconnectTimer = null, pingTimer = null, loggedIn = false;
  let lastLocal = {};                // control name -> time of the user's last change (don't fight the slider)

  // ------------------------------------------------------------ helpers
  function show(id, on) { $(id).classList.toggle('hidden', !on); }
  let toastTimer = null;
  function toast(text) {
    const t = $('toast');
    t.textContent = text;
    show('toast', true);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => show('toast', false), 2500);
  }
  function fmtMHz(hz) {
    if (typeof hz !== 'number' || !isFinite(hz)) return '---';
    const s = (hz / 1e6).toFixed(6);
    return s.slice(0, -3) + '\u2009' + s.slice(-3);
  }
  function fmtBw(hz) {
    if (typeof hz !== 'number' || !isFinite(hz)) return '';
    return hz >= 1e6 ? (hz / 1e6) + ' MHz' : hz >= 1e3 ? (hz / 1e3) + ' kHz' : hz + ' Hz';
  }
  function send(obj) {
    if (ws && ws.readyState === 1) { ws.send(JSON.stringify(obj)); return true; }
    return false;
  }
  function cmd(obj) {
    if (!control) { toast('View only: control is turned off on the PC'); return; }
    if (!send(obj)) toast('Not connected');
  }

  // ------------------------------------------------------------ login
  async function checkSession() {
    // scanned the setup QR: http://pc:port/#pair=CODE logs in once without typing the PIN
    const m = /[#&]pair=([A-Za-z0-9_-]+)/.exec(location.hash || '');
    if (m) {
      history.replaceState(null, '', location.pathname + location.search);
      try {
        const r = await fetch('/api/pair', {
          method: 'POST', credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pair: m[1] }),
        });
        const j = await r.json().catch(() => ({}));
        if (r.ok && j.ok) { enter(j.control); return; }
        showLogin('That QR code was already used or has expired: type the PIN, or scan the new code on the PC.');
        return;
      } catch (e) { /* fall through to the normal check */ }
    }
    try {
      const r = await fetch('/api/session', { credentials: 'same-origin', cache: 'no-store' });
      if (r.ok) { const j = await r.json(); enter(j.control); return; }
    } catch (e) { /* offline */ }
    showLogin('');
  }
  function showLogin(msg) {
    loggedIn = false;
    if (ws) { try { ws.close(); } catch (e) { } ws = null; }
    stopAudio();
    show('main', false); show('login', true);
    $('loginMsg').textContent = msg || '';
    $('pin').value = '';
    setTimeout(() => $('pin').focus(), 50);
  }
  $('loginForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const pin = $('pin').value.trim();
    if (!pin) return;
    $('loginBtn').disabled = true;
    try {
      const r = await fetch('/api/login', {
        method: 'POST', credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pin }),
      });
      const j = await r.json().catch(() => ({}));
      if (r.ok && j.ok) { enter(j.control); }
      else if (r.status === 429) { $('loginMsg').textContent = 'Too many tries. Wait ' + Math.ceil(j.retry || 30) + ' s.'; }
      else { $('loginMsg').textContent = 'Wrong PIN'; $('pin').value = ''; }
    } catch (e) {
      $('loginMsg').textContent = "Can't reach the PC: is HackRF Studio running, with remote access on?";
    } finally {
      $('loginBtn').disabled = false;
    }
  });
  $('logoutBtn').addEventListener('click', async () => {
    try { await fetch('/api/logout', { method: 'POST', credentials: 'same-origin' }); } catch (e) { }
    showLogin('Logged out');
  });

  function enter(ctl) {
    loggedIn = true;
    setControl(!!ctl);
    show('login', false); show('main', true);
    resize();
    connect();
    loadPresets();
  }
  function setControl(on) {
    control = on;
    document.body.classList.toggle('viewonly', !on);
    show('viewOnly', !on);
  }

  // ------------------------------------------------------------ websocket
  function connect() {
    clearTimeout(reconnectTimer);
    if (!loggedIn || (ws && ws.readyState <= 1)) return;
    const sock = new WebSocket('ws://' + location.host + '/ws');
    ws = sock;
    sock.binaryType = 'arraybuffer';
    sock.onopen = () => {
      $('conn').classList.add('up');
      if (audioOn) send({ cmd: 'audio', on: true });
      clearInterval(pingTimer);
      pingTimer = setInterval(() => send({ cmd: 'ping', t: Date.now() }), 15000);
    };
    sock.onclose = (ev) => {
      if (ws === sock) ws = null;
      $('conn').classList.remove('up');
      clearInterval(pingTimer);
      if (ev.code === 4001) { showLogin(ev.reason === 'PIN changed' ? 'The PIN was changed. Log in again.' : 'Session expired. Log in again.'); return; }
      if (loggedIn) {
        // a refused upgrade (401) looks like a plain close: re-check the session before retrying
        reconnectTimer = setTimeout(async () => {
          try {
            const r = await fetch('/api/session', { credentials: 'same-origin', cache: 'no-store' });
            if (r.status === 401) { showLogin('Session expired. Log in again.'); return; }
          } catch (e) { }
          connect();
        }, 2000);
      }
    };
    sock.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
        onJson(m);
      } else {
        const buf = ev.data, dv = new DataView(buf);
        if (buf.byteLength < 8) return;
        const t = dv.getUint8(0);
        if (t === 1) onSpectrum(dv, buf);
        else if (t === 2) onAudio(dv, buf);
      }
    };
  }
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') return;
    if (loggedIn && !ws) connect();
    // phones suspend (iOS: "interrupt") audio while the page is in the background
    if (audioOn && actx && actx.state !== 'running') { actx.resume().catch(() => { }); nextT = 0; }
  });

  function onJson(m) {
    if (m.type === 'hello') {
      setControl(!!m.control);
      if (Array.isArray(m.modes)) { modes = m.modes.filter((x) => typeof x === 'string'); buildModes(); }
      if (typeof m.clients === 'number') $('clients').textContent = m.clients + ' connected';
    } else if (m.type === 'state' && m.state && typeof m.state === 'object') {
      state = m.state;
      if (Array.isArray(state.modes) && state.modes.join() !== modes.join()) {
        modes = state.modes.filter((x) => typeof x === 'string'); buildModes();
      }
      renderState();
    } else if (m.type === 'error' && typeof m.msg === 'string') {
      toast(m.msg);
    } else if (m.type === 'bye') {
      showLogin(typeof m.reason === 'string' ? m.reason : '');
    }
  }

  // ------------------------------------------------------------ state
  function recent(name) { return Date.now() - (lastLocal[name] || 0) < 1500; }
  function renderState() {
    $('freq').textContent = fmtMHz(state.freq);
    $('modeLbl').textContent = state.mode || '';
    $('bwLbl').textContent = fmtBw(state.bw);
    const run = !!state.running;
    $('runLbl').textContent = run ? 'Running' : 'Stopped';
    $('runLbl').className = 'chip ' + (run ? 'ok' : 'warn');
    $('radioBtn').textContent = run ? 'Stop radio' : 'Start radio';
    $('radioBtn').classList.toggle('on', run);
    $('status').textContent = typeof state.status === 'string' ? state.status : '';
    if (typeof state.lna === 'number' && !recent('lna')) { $('lna').value = state.lna; }
    if (typeof state.vga === 'number' && !recent('vga')) { $('vga').value = state.vga; }
    if (typeof state.amp === 'boolean' && !recent('amp')) { $('amp').checked = state.amp; }
    $('lnaOut').textContent = $('lna').value;
    $('vgaOut').textContent = $('vga').value;
    for (const b of $('modes').children) b.classList.toggle('sel', b.dataset.mode === state.mode);
    renderReceivers();
    renderExtras();
  }
  const seen = {};
  function lines(id, list, make) {            // rebuild a list only when it changed
    const a = Array.isArray(list) ? list.filter((x) => typeof x === 'string') : [];
    const key = JSON.stringify(a);
    if (seen[id] === key) return a;
    seen[id] = key;
    $(id).replaceChildren(...a.map(make));
    return a;
  }
  function renderExtras() {
    $('mystery').textContent = typeof state.mystery === 'string' ? state.mystery : '';
    show('macroSec', lines('macros', state.macros, (name, i) => {
      const b = document.createElement('button');
      b.className = 'ctl';
      b.textContent = name;
      b.addEventListener('click', () => cmd({ cmd: 'macro', index: i, name: name }));
      return b;
    }).length > 0);
    const n = state.night && typeof state.night === 'object' ? state.night : {};
    $('nightBtn').textContent = n.on ? 'Stop and show the summary' : 'Start';
    $('nightBtn').classList.toggle('on', !!n.on);
    $('nightText').textContent = (n.on ? 'Running until ' + n.until + '. ' : '') + (typeof n.text === 'string' ? n.text : '');
    const box = $('log'), atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 5;
    show('logSec', lines('log', state.log, (text) => {
      const d = document.createElement('div');
      d.className = 'sub';
      d.textContent = text;
      return d;
    }).length > 0);
    if (atEnd) box.scrollTop = box.scrollHeight;
  }
  $('snapBtn').addEventListener('click', () => cmd({ cmd: 'snap' }));
  $('mysteryBtn').addEventListener('click', () => cmd({ cmd: 'mystery' }));
  $('nightBtn').addEventListener('click', () => cmd({ cmd: 'night', on: !(state.night && state.night.on) }));
  function buildModes() {
    const box = $('modes');
    box.textContent = '';
    for (const m of modes) {
      const b = document.createElement('button');
      b.className = 'ctl';
      b.textContent = m;
      b.dataset.mode = m;
      b.addEventListener('click', () => cmd({ cmd: 'mode', mode: m }));
      box.appendChild(b);
    }
    renderState();
  }
  function renderReceivers() {
    const rec = state.receivers && typeof state.receivers === 'object' ? state.receivers : {};
    const labels = state.receiver_labels && typeof state.receiver_labels === 'object' ? state.receiver_labels : {};
    const names = Object.keys(rec);
    show('recvSec', names.length > 0);
    const key = names.join('\n');
    const box = $('receivers');
    if (key !== recvNames) {
      recvNames = key;
      box.textContent = '';
      for (const n of names) {
        const row = document.createElement('div');
        row.className = 'recv';
        const lbl = document.createElement('span');
        lbl.className = 'name';
        lbl.textContent = typeof labels[n] === 'string' ? labels[n] : n;
        const b = document.createElement('button');
        b.className = 'ctl';
        b.dataset.name = n;
        b.addEventListener('click', () => cmd({ cmd: 'receiver', name: n, on: !rec_on(n) }));
        row.append(lbl, b);
        box.appendChild(row);
      }
    }
    for (const b of box.querySelectorAll('button')) {
      const on = rec_on(b.dataset.name);
      b.textContent = on ? 'Stop' : 'Start';
      b.classList.toggle('on', on);
    }
  }
  function rec_on(n) { return !!(state.receivers && state.receivers[n]); }

  // ------------------------------------------------------------ controls
  for (const b of document.querySelectorAll('[data-step]')) {
    b.addEventListener('click', () => {
      if (typeof state.freq !== 'number') return;
      const step = +$('step').value, dir = +b.dataset.step;
      const f = Math.round(state.freq / step) * step + dir * step;
      cmd({ cmd: 'tune', freq: f });
    });
  }
  $('freqForm').addEventListener('submit', (ev) => {
    ev.preventDefault();
    const v = parseFloat($('freqIn').value.replace(',', '.'));
    if (!isFinite(v)) { toast('Type a frequency in MHz'); return; }
    cmd({ cmd: 'tune', freq: Math.round(v * 1e6) });
    $('freqIn').blur();
  });
  $('radioBtn').addEventListener('click', () => cmd({ cmd: 'radio', on: !state.running }));
  let gainTimer = null;
  function gainChanged(name) {
    lastLocal[name] = Date.now();
    $('lnaOut').textContent = $('lna').value;
    $('vgaOut').textContent = $('vga').value;
    clearTimeout(gainTimer);
    gainTimer = setTimeout(() => {
      const g = { cmd: 'gain' };
      if (name === 'amp') g.amp = $('amp').checked; else g[name] = +$(name).value;
      cmd(g);
    }, 120);
  }
  $('lna').addEventListener('input', () => gainChanged('lna'));
  $('vga').addEventListener('input', () => gainChanged('vga'));
  $('amp').addEventListener('change', () => gainChanged('amp'));

  // ------------------------------------------------------------ presets
  async function loadPresets() {
    try {
      const r = await fetch('/api/presets', { credentials: 'same-origin', cache: 'no-store' });
      if (r.ok) { const j = await r.json(); presets = Array.isArray(j) ? j : []; renderPresets(); }
    } catch (e) { }
  }
  function renderPresets() {
    const q = $('search').value.trim().toLowerCase();
    const box = $('presets');
    box.textContent = '';
    let shown = 0;
    for (const p of presets) {
      const name = String(p.name || ''), group = String(p.group || ''), mode = String(p.mode || '');
      const mhz = (p.freq / 1e6).toFixed(4);
      if (q && !(name.toLowerCase().includes(q) || group.toLowerCase().includes(q) || mhz.includes(q)
        || mode.toLowerCase() === q)) continue;
      if (++shown > 200) break;
      const row = document.createElement('div');
      row.className = 'item';
      const left = document.createElement('div');
      left.className = 'name';
      const n = document.createElement('div');
      n.textContent = name || mhz + ' MHz';
      const s = document.createElement('div');
      s.className = 'sub';
      s.textContent = group;
      left.append(n, s);
      const f = document.createElement('div');
      f.className = 'f';
      f.textContent = mhz + '\n' + mode;
      f.style.whiteSpace = 'pre';
      row.append(left, f);
      row.addEventListener('click', () => {
        const c = { cmd: 'preset', freq: p.freq, name: name };
        if (modes.includes(mode)) c.mode = mode;
        cmd(c);
      });
      box.appendChild(row);
    }
    if (!shown) {
      const e = document.createElement('div');
      e.className = 'hint';
      e.textContent = presets.length ? 'No match' : 'No presets';
      box.appendChild(e);
    }
  }
  $('search').addEventListener('input', renderPresets);

  // ------------------------------------------------------------ spectrum + waterfall
  const specC = $('spec'), wfC = $('wf');
  const specX = specC.getContext('2d'), wfX = wfC.getContext('2d');
  const wfOff = document.createElement('canvas');
  const wfOffX = wfOff.getContext('2d');
  const WF_ROWS = 300;
  let spec = null, lo = -110, hi = -30, haveRange = false, drawPending = false;
  window.__remoteFrames = 0;          // for tests
  const LUT = (() => {
    const stops = [[0, 0, 0, 20], [0.2, 20, 30, 120], [0.4, 0, 140, 200], [0.6, 60, 200, 80],
                   [0.8, 250, 220, 40], [1, 255, 60, 30]];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const x = i / 255;
      let k = 0;
      while (k < stops.length - 2 && x > stops[k + 1][0]) k++;
      const a = stops[k], b = stops[k + 1], t = (x - a[0]) / (b[0] - a[0]);
      for (let c = 0; c < 3; c++) lut[i * 3 + c] = a[c + 1] + (b[c + 1] - a[c + 1]) * t;
    }
    return lut;
  })();
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    for (const c of [specC, wfC]) {
      const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
      if (w && h && (c.width !== w || c.height !== h)) { c.width = w; c.height = h; }
    }
    requestDraw();
  }
  window.addEventListener('resize', resize);

  function onSpectrum(dv, buf) {
    const n = dv.getUint16(2, true), center = dv.getFloat64(4, true), fs = dv.getFloat64(12, true);
    const off = dv.getFloat32(20, true), step = dv.getFloat32(24, true);
    if (buf.byteLength < 28 + n || n === 0) return;
    const q = new Uint8Array(buf, 28, n);
    const db = new Float32Array(n);
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < n; i++) { const v = off + q[i] * step; db[i] = v; if (v < mn) mn = v; if (v > mx) mx = v; }
    // auto range: noise floor ~ 20th percentile, top = max, smoothed
    const sorted = Array.from(db).sort((a, b) => a - b);
    const floor = sorted[Math.floor(n * 0.2)];
    const tLo = floor - 8, tHi = Math.max(mx + 5, tLo + 40);
    if (!haveRange) { lo = tLo; hi = tHi; haveRange = true; }
    else { lo += (tLo - lo) * 0.05; hi += (tHi - hi) * 0.05; }
    spec = { n, center, fs, db };
    // waterfall row
    if (wfOff.width !== n) { wfOff.width = n; wfOff.height = WF_ROWS; wfOffX.fillStyle = '#000'; wfOffX.fillRect(0, 0, n, WF_ROWS); }
    wfOffX.drawImage(wfOff, 0, 0, n, WF_ROWS - 1, 0, 1, n, WF_ROWS - 1);
    const row = wfOffX.createImageData(n, 1), d = row.data, span = hi - lo;
    for (let i = 0; i < n; i++) {
      const k = Math.max(0, Math.min(255, Math.round((db[i] - lo) / span * 255))) * 3;
      d[i * 4] = LUT[k]; d[i * 4 + 1] = LUT[k + 1]; d[i * 4 + 2] = LUT[k + 2]; d[i * 4 + 3] = 255;
    }
    wfOffX.putImageData(row, 0, 0);
    window.__remoteFrames++;
    requestDraw();
  }
  function requestDraw() {
    if (drawPending) return;
    drawPending = true;
    requestAnimationFrame(draw);
  }
  function draw() {
    drawPending = false;
    const W = specC.width, H = specC.height;
    specX.fillStyle = '#05070a';
    specX.fillRect(0, 0, W, H);
    if (!spec) return;
    const dpr = W / (specC.clientWidth || W);
    const span = hi - lo, y = (v) => H - (v - lo) / span * H;
    // grid
    specX.strokeStyle = '#1d2430'; specX.lineWidth = 1; specX.fillStyle = '#6b7380';
    specX.font = (11 * dpr) + 'px sans-serif';
    for (let v = Math.ceil(lo / 10) * 10; v < hi; v += 10) {
      const yy = Math.round(y(v)) + 0.5;
      specX.beginPath(); specX.moveTo(0, yy); specX.lineTo(W, yy); specX.stroke();
      specX.fillText(v + ' dB', 3 * dpr, yy - 2 * dpr);
    }
    const f0 = spec.center - spec.fs / 2, xf = (f) => (f - f0) / spec.fs * W;
    const tick = niceStep(spec.fs / 5);
    for (let f = Math.ceil(f0 / tick) * tick; f < f0 + spec.fs; f += tick) {
      const xx = Math.round(xf(f)) + 0.5;
      specX.beginPath(); specX.moveTo(xx, 0); specX.lineTo(xx, H); specX.stroke();
      specX.fillText((f / 1e6).toFixed(tick < 1e5 ? 3 : tick < 1e6 ? 2 : 1), xx + 2 * dpr, H - 3 * dpr);
    }
    // passband + tuned line
    if (typeof state.freq === 'number') {
      const bw = typeof state.bw === 'number' ? state.bw : 0;
      let a = state.freq - bw / 2, b = state.freq + bw / 2;
      if (state.mode === 'USB') { a = state.freq; b = state.freq + bw; }
      if (state.mode === 'LSB') { a = state.freq - bw; b = state.freq; }
      specX.fillStyle = 'rgba(79,195,247,0.15)';
      specX.fillRect(xf(a), 0, Math.max(1, xf(b) - xf(a)), H);
      specX.strokeStyle = '#ef5350';
      const xx = Math.round(xf(state.freq)) + 0.5;
      specX.beginPath(); specX.moveTo(xx, 0); specX.lineTo(xx, H); specX.stroke();
    }
    // trace
    const n = spec.n, db = spec.db;
    specX.beginPath();
    for (let i = 0; i < n; i++) {
      const xx = (i + 0.5) / n * W, yy = y(db[i]);
      if (i) specX.lineTo(xx, yy); else specX.moveTo(xx, yy);
    }
    specX.strokeStyle = '#ffd54f'; specX.lineWidth = Math.max(1, dpr);
    specX.stroke();
    specX.lineTo(W, H); specX.lineTo(0, H); specX.closePath();
    specX.fillStyle = 'rgba(255,213,79,0.12)';
    specX.fill();
    // waterfall
    wfX.imageSmoothingEnabled = true;
    wfX.drawImage(wfOff, 0, 0, wfOff.width, wfOff.height, 0, 0, wfC.width, wfC.height);
    if (typeof state.freq === 'number') {
      const xx = Math.round(xf(state.freq) / W * wfC.width) + 0.5;
      wfX.strokeStyle = 'rgba(239,83,80,0.6)';
      wfX.beginPath(); wfX.moveTo(xx, 0); wfX.lineTo(xx, wfC.height); wfX.stroke();
    }
  }
  function niceStep(x) {
    const p = Math.pow(10, Math.floor(Math.log10(x))), m = x / p;
    return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
  }
  // tap to tune (snapped to the selected step)
  $('plots').addEventListener('click', (ev) => {
    if (!spec) return;
    const r = specC.getBoundingClientRect();
    const f = spec.center - spec.fs / 2 + (ev.clientX - r.left) / r.width * spec.fs;
    const step = +$('step').value;
    cmd({ cmd: 'tune', freq: Math.round(f / step) * step });
  });

  // ------------------------------------------------------------ audio
  let actx = null, gainNode = null, audioOn = false, nextT = 0, rsPos = 0, rsPrev = 0;
  $('audioBtn').addEventListener('click', () => { if (audioOn) stopAudio(); else startAudio(); });
  $('vol').addEventListener('input', () => { if (gainNode) gainNode.gain.value = +$('vol').value; });
  function startAudio() {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) { toast("This browser can't play audio"); return; }
    if (!actx) {
      actx = new AC();
      gainNode = actx.createGain();
      gainNode.gain.value = +$('vol').value;
      gainNode.connect(actx.destination);
    }
    actx.resume();
    // iOS unlock: play one silent sample inside the tap
    const b = actx.createBuffer(1, 1, actx.sampleRate), s = actx.createBufferSource();
    s.buffer = b; s.connect(actx.destination); s.start(0);
    audioOn = true; nextT = 0; rsPos = 0; rsPrev = 0;
    send({ cmd: 'audio', on: true });
    $('audioBtn').textContent = '\u25A0 Stop listening';
    $('audioBtn').classList.add('on');
  }
  function stopAudio() {
    if (!audioOn) return;
    audioOn = false;
    send({ cmd: 'audio', on: false });
    if (actx) actx.suspend();
    $('audioBtn').textContent = '\u25B6 Listen';
    $('audioBtn').classList.remove('on');
  }
  function onAudio(dv, buf) {
    if (!audioOn || !actx) return;
    const rate = dv.getUint32(4, true);
    const n = (buf.byteLength - 8) >> 1;
    if (!rate || !n) return;
    const pcm = new Int16Array(buf.slice(8, 8 + n * 2));
    const src = new Float32Array(n + 1);
    src[0] = rsPrev;
    for (let i = 0; i < n; i++) src[i + 1] = pcm[i] / 32768;
    const ratio = rate / actx.sampleRate;
    const out = new Float32Array(Math.ceil((n - rsPos) / ratio) + 2);
    let p = rsPos, k = 0;
    while (p < n && k < out.length) {
      const i = Math.floor(p), fr = p - i;
      out[k++] = src[i] * (1 - fr) + src[i + 1] * fr;
      p += ratio;
    }
    rsPos = p - n; rsPrev = src[n];
    if (!k) return;
    const ab = actx.createBuffer(1, k, actx.sampleRate);
    ab.getChannelData(0).set(out.subarray(0, k));
    const now = actx.currentTime;
    if (nextT < now + 0.03) nextT = now + 0.2;          // underrun: re-buffer 200 ms
    if (nextT > now + 1.0) return;                      // too far behind real time: drop
    const s = actx.createBufferSource();
    s.buffer = ab; s.connect(gainNode); s.start(nextT);
    nextT += k / actx.sampleRate;
  }

  checkSession();
})();
