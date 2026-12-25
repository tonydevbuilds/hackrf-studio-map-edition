"""The 3D waterfall, drawn on the graphics card (GPU edition).

The landscape is a fixed grid of points on the card. Each new spectrum goes into one row of a
height texture used as a ring buffer, so only that row is sent per update (a few kilobytes).
The vertex shader lifts the grid to those heights and works out the surface normals; the
fragment shader colours it from the waterfall palette, lights it and fades older rows into
the background. That way a 2048 x 600 landscape (about 2.4 million triangles) stays smooth
on a mid-range card while the processor only pools the spectrum.

Without a working OpenGL 2.1 context the shaders can't run: `GpuWaterfallItem.failed` is
set and the scope falls back to the simpler drawings in scopes.py.
"""
from __future__ import annotations

import ctypes
import math
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

try:
    import pyqtgraph.opengl as gl
    from OpenGL import GL
    from pyqtgraph.opengl.GLGraphicsItem import GLGraphicsItem
    HAVE_GL = True
except Exception:  # noqa: BLE001 - no PyOpenGL or no OpenGL driver
    gl = GL = None
    GLGraphicsItem = object
    HAVE_GL = False

DETAIL = [("Normal (512 points)", 512), ("High (1024)", 1024), ("Very high (2048)", 2048), ("Light (256)", 256)]
STYLES = [("Lit surface", "lit"), ("Glow (no shading)", "flat"), ("Wireframe", "wire"), ("Lit surface + grid", "litgrid")]
VIEWS = {"Front": (32, -90, 3.4), "Low": (14, -90, 3.0), "Side": (24, -35, 3.5), "Top": (89, -90, 3.6)}

VERT = """
#version 120
attribute vec2 a_ij;                 // column index, rows back from the newest (0 = front)
uniform mat4 u_mvp;
uniform sampler2D u_height;          // rows x cols ring of heights, newest at u_head
uniform float u_head, u_rows, u_cols, u_hscale;
varying float v_h;
varying float v_age;
varying vec3 v_n;
varying vec2 v_ij;

float H(float i, float k) {
    k = clamp(k, 0.0, u_rows - 1.0);
    i = clamp(i, 0.0, u_cols - 1.0);
    return texture2D(u_height, vec2((i + 0.5) / u_cols, (u_head - k + 0.5) / u_rows)).r;
}

void main() {
    float i = a_ij.x, k = a_ij.y;
    float h = H(i, k);
    float x = i / (u_cols - 1.0) * 2.0 - 1.0;
    float y = k / (u_rows - 1.0) * 2.0 - 1.0;
    float dx = 2.0 / (u_cols - 1.0), dy = 2.0 / (u_rows - 1.0);
    float hx = (H(i + 1.0, k) - H(i - 1.0, k)) * u_hscale / (2.0 * dx);
    float hy = (H(i, k + 1.0) - H(i, k - 1.0)) * u_hscale / (2.0 * dy);
    v_n = normalize(vec3(-hx, -hy, 1.0));
    v_h = h;
    v_age = k / (u_rows - 1.0);
    v_ij = a_ij;
    gl_Position = u_mvp * vec4(x, y, h * u_hscale, 1.0);
}
"""

FRAG = """
#version 120
uniform sampler2D u_lut;             // 256 x 1 palette
uniform vec3 u_bg;
uniform float u_fog, u_light, u_grid, u_wire;
uniform vec3 u_ldir;
varying float v_h;
varying float v_age;
varying vec3 v_n;
varying vec2 v_ij;

void main() {
    vec3 c = texture2D(u_lut, vec2(clamp(v_h, 0.0, 1.0) * 0.996 + 0.002, 0.5)).rgb;
    if (u_wire > 0.5) {
        gl_FragColor = vec4(mix(c, u_bg, pow(v_age, 1.4) * u_fog), 1.0);
        return;
    }
    float lam = max(dot(normalize(v_n), normalize(u_ldir)), 0.0);
    vec3 n = normalize(v_n);
    float spec = pow(max(dot(reflect(-normalize(u_ldir), n), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
    vec3 lit = c * (0.38 + 0.75 * lam) + vec3(0.35) * spec * v_h;
    c = mix(c * (0.75 + 0.5 * v_h), lit, u_light);
    if (u_grid > 0.5) {                                  // faint frequency/time grid lines
        vec2 g = abs(fract(v_ij / vec2(64.0, 25.0) + 0.5) - 0.5) / fwidth(v_ij / vec2(64.0, 25.0));
        float line = 1.0 - min(min(g.x, g.y), 1.0);
        c = mix(c, vec3(1.0), 0.18 * line);
    }
    if (v_age < 0.004) c = mix(c, vec3(1.0), 0.45);     // the newest row glows
    gl_FragColor = vec4(mix(c, u_bg, pow(v_age, 1.6) * u_fog), 1.0);
}
"""


def _gray_lut():
    return (np.linspace(0, 255, 256)[:, None] * [1, 1, 1]).astype(np.uint8)


class GpuWaterfallItem(GLGraphicsItem):
    """The landscape. Feed it rows of 0..1 heights with push(); everything else is on the card."""

    def __init__(self, cols: int = 1024, rows: int = 300):
        super().__init__()
        self.setGLOptions("opaque")
        self.cols, self.rows = int(cols), int(rows)
        self.hscale = 0.55
        self.style = "lit"
        self.fog = 0.85
        self.bg = (0.0, 0.0, 0.0)
        self.failed = ""                 # why the shaders couldn't run ("" = fine)
        self._lut = _gray_lut()
        self._lut_dirty = True
        self._ring = np.zeros((self.rows, self.cols), np.uint8)
        self._head = 0
        self._pending: list[int] = []    # ring rows to send
        self._all_dirty = True
        self._ctx = None                 # the GL context our objects belong to
        self._prog = self._vbo = self._ibo = self._tex_h = self._tex_lut = None
        self._nidx = self._nwire = 0
        self._mesh_dirty = True
        self.frames = 0                  # painted frames (tests, the fps readout)

    # ---- data in -------------------------------------------------------------------------
    def resize_grid(self, cols: int, rows: int):
        cols, rows = int(cols), int(rows)
        if (cols, rows) == (self.cols, self.rows):
            return
        old = self.history()
        self.cols, self.rows = cols, rows
        self._ring = np.zeros((rows, cols), np.uint8)
        self._head = 0
        self._mesh_dirty = self._all_dirty = True
        for r in old[-rows:]:            # keep what's on screen, resampled
            self.push(np.interp(np.linspace(0, 1, cols), np.linspace(0, 1, r.size), r))
        self.update()

    def clear(self):
        self._ring[:] = 0
        self._all_dirty = True
        self.update()

    def push(self, row):
        """One spectrum, as heights 0..1 (any length: it's resampled to the grid width)."""
        r = np.asarray(row, np.float32)
        if r.size != self.cols:
            r = np.interp(np.linspace(0, 1, self.cols), np.linspace(0, 1, max(2, r.size)),
                          r if r.size > 1 else np.repeat(r, 2))
        self._head = (self._head + 1) % self.rows
        self._ring[self._head] = (np.clip(r, 0, 1) * 255 + 0.5).astype(np.uint8)
        if not self._all_dirty:
            self._pending.append(self._head)
            if len(self._pending) > self.rows // 4:
                self._all_dirty, self._pending = True, []
        self.update()

    def history(self) -> list[np.ndarray]:
        """The rows on screen, oldest first, as 0..1 floats."""
        idx = [(self._head - k) % self.rows for k in range(self.rows - 1, -1, -1)]
        return [self._ring[i].astype(np.float32) / 255 for i in idx]

    def set_lut(self, lut):
        if lut is None:
            return
        a = np.asarray(lut)[:, :3].astype(np.uint8)
        if a.shape[0] != 256:
            a = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, a.shape[0]), a[:, c])
                          for c in range(3)], axis=1).astype(np.uint8)
        self._lut = np.ascontiguousarray(a)
        self._lut_dirty = True
        self.update()

    # ---- the card ------------------------------------------------------------------------
    def _compile(self):
        def shader(kind, src):
            s = GL.glCreateShader(kind)
            GL.glShaderSource(s, src)
            GL.glCompileShader(s)
            if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
                raise RuntimeError(GL.glGetShaderInfoLog(s).decode(errors="replace"))
            return s
        p = GL.glCreateProgram()
        GL.glAttachShader(p, shader(GL.GL_VERTEX_SHADER, VERT))
        GL.glAttachShader(p, shader(GL.GL_FRAGMENT_SHADER, FRAG))
        GL.glBindAttribLocation(p, 0, "a_ij")
        GL.glLinkProgram(p)
        if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
            raise RuntimeError(GL.glGetProgramInfoLog(p).decode(errors="replace"))
        return p

    def _texture(self):
        t = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, t)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        return t

    def _build_mesh(self):
        c, r = self.cols, self.rows
        ii, kk = np.meshgrid(np.arange(c, dtype=np.float32), np.arange(r, dtype=np.float32))
        verts = np.ascontiguousarray(np.stack([ii.ravel(), kk.ravel()], axis=1))
        base = (np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]).ravel().astype(np.uint32)
        tri = np.stack([base, base + 1, base + c, base + 1, base + c + 1, base + c], axis=1).ravel()
        step_i, step_k = max(1, c // 128), max(1, r // 60)            # wireframe: a readable mesh
        wi = (np.arange(0, r, step_k)[:, None] * c + np.arange(c - 1)[None, :]).ravel().astype(np.uint32)
        wk = (np.arange(r - 1)[:, None] * c + np.arange(0, c, step_i)[None, :]).ravel().astype(np.uint32)
        wire = np.concatenate([np.stack([wi, wi + 1], axis=1).ravel(), np.stack([wk, wk + c], axis=1).ravel()])
        idx = np.ascontiguousarray(np.concatenate([tri, wire]))
        if self._vbo is None:
            self._vbo, self._ibo = GL.glGenBuffers(2)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ibo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        self._nidx, self._nwire = int(tri.size), int(wire.size)
        self._mesh_dirty = False
        self._all_dirty = True

    def _setup(self):
        ctx = QtGui.QOpenGLContext.currentContext()
        if ctx is self._ctx and self._prog is not None:
            return True
        self._ctx = ctx
        self._prog = self._compile()
        self._tex_h, self._tex_lut = self._texture(), self._texture()
        self._vbo = None
        self._mesh_dirty = self._lut_dirty = self._all_dirty = True
        return True

    def _upload(self):
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        if self._mesh_dirty:
            self._build_mesh()
        if self._all_dirty:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_h)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_LUMINANCE, self.cols, self.rows, 0,
                            GL.GL_LUMINANCE, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(self._ring))
            self._all_dirty, self._pending = False, []
        elif self._pending:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_h)
            for row in self._pending:                         # only the new rows go to the card
                GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, row, self.cols, 1, GL.GL_LUMINANCE,
                                   GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(self._ring[row]))
            self._pending = []
        if self._lut_dirty:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_lut)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, 256, 1, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE,
                            self._lut.reshape(1, 256, 3))
            self._lut_dirty = False
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)          # Qt's text drawing expects the default

    def paint(self):
        if self.failed:
            return
        try:
            self.setupGLState()
            self._setup()
            self._upload()
            p = self._prog
            GL.glUseProgram(p)
            mvp = np.array(self.mvpMatrix().data(), dtype=np.float32)
            u = lambda name: GL.glGetUniformLocation(p, name)   # noqa: E731
            GL.glUniformMatrix4fv(u("u_mvp"), 1, False, mvp)
            GL.glUniform1f(u("u_head"), float(self._head))
            GL.glUniform1f(u("u_rows"), float(self.rows))
            GL.glUniform1f(u("u_cols"), float(self.cols))
            GL.glUniform1f(u("u_hscale"), float(self.hscale))
            GL.glUniform3f(u("u_bg"), *self.bg)
            GL.glUniform1f(u("u_fog"), float(self.fog))
            GL.glUniform1f(u("u_light"), 1.0 if self.style in ("lit", "litgrid") else 0.0)
            GL.glUniform1f(u("u_grid"), 1.0 if self.style == "litgrid" else 0.0)
            wire = self.style == "wire"
            GL.glUniform1f(u("u_wire"), 1.0 if wire else 0.0)
            GL.glUniform3f(u("u_ldir"), -0.4, -0.7, 0.9)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_h)
            GL.glUniform1i(u("u_height"), 0)
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_lut)
            GL.glUniform1i(u("u_lut"), 1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, False, 0, None)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ibo)
            if wire:
                GL.glDrawElements(GL.GL_LINES, self._nwire, GL.GL_UNSIGNED_INT,
                                  ctypes.c_void_p(self._nidx * 4))
            else:
                GL.glDrawElements(GL.GL_TRIANGLES, self._nidx, GL.GL_UNSIGNED_INT, None)
            GL.glDisableVertexAttribArray(0)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glUseProgram(0)
            self.frames += 1
        except Exception as e:  # noqa: BLE001 - old driver / no shaders: tell the scope to fall back
            self.failed = f"{type(e).__name__}: {e}"[:300]


class Waterfall3DView(QtWidgets.QWidget):
    """The 3D waterfall with its controls: detail, depth, height, style, fog, orbit, views,
    frequency labels and a pop-out window. Raises RuntimeError if OpenGL can't be used."""

    failed = QtCore.Signal(str)

    def __init__(self, settings=None, parent=None, compact: bool = True):
        super().__init__(parent)
        if not HAVE_GL:
            raise RuntimeError("PyOpenGL is not installed")
        self.settings = settings
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        v.addLayout(bar)
        self.glw = gl.GLViewWidget()
        self.glw.setMinimumHeight(140)
        v.addWidget(self.glw, 1)
        self.item = GpuWaterfallItem(self._get("detail", 1024, int), self._get("depth", 300, int))
        self.item.hscale = self._get("height", 55, int) / 100
        self.item.style = self._get("style", "lit", str)
        self.item.fog = 0.85 if self._get("fog", True, bool) else 0.0
        self.glw.addItem(self.item)
        self._labels: list = []
        self._span = None

        def combo(items, key, cur, tip):
            c = QtWidgets.QComboBox()
            for name, val in items:
                c.addItem(name, val)
            i = c.findData(cur)
            c.setCurrentIndex(max(0, i))
            c.setToolTip(tip)
            c.currentIndexChanged.connect(lambda _i: self._changed(key, c.currentData()))
            return c
        self.detail = combo(DETAIL, "detail", self.item.cols,
                            "How many points across. The graphics card draws every one of them.")
        self.style = combo(STYLES, "style", self.item.style, "How the landscape is drawn")
        self.depth = QtWidgets.QSpinBox()
        self.depth.setRange(30, 1000)
        self.depth.setSingleStep(50)
        self.depth.setSuffix(" rows")
        self.depth.setValue(self.item.rows)
        self.depth.setToolTip("How many spectra deep the landscape is (how far back in time you see)")
        self.depth.valueChanged.connect(lambda x: self._changed("depth", x))
        self.height_sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.height_sl.setRange(5, 150)
        self.height_sl.setValue(int(self.item.hscale * 100))
        self.height_sl.setMaximumWidth(110)
        self.height_sl.setToolTip("Height of the peaks")
        self.height_sl.valueChanged.connect(lambda x: self._changed("height", x))
        self.fog_chk = QtWidgets.QCheckBox("Fade")
        self.fog_chk.setChecked(self.item.fog > 0)
        self.fog_chk.setToolTip("Fade older rows into the background")
        self.fog_chk.toggled.connect(lambda on: self._changed("fog", on))
        self.orbit_chk = QtWidgets.QCheckBox("Orbit")
        self.orbit_chk.setToolTip("Slowly fly around the landscape")
        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.addItems(list(VIEWS))
        self.view_combo.setToolTip("Camera position. Drag with the mouse to turn, wheel to zoom.")
        self.view_combo.activated.connect(lambda _i: self.set_view(self.view_combo.currentText()))
        self.big_btn = QtWidgets.QToolButton()
        self.big_btn.setText("⛶")
        self.big_btn.setToolTip("Open the 3D waterfall in its own big window")
        self.fps_lbl = QtWidgets.QLabel("")
        self.fps_lbl.setStyleSheet("color:#8a96a8;")
        for w in ((QtWidgets.QLabel("Detail"), self.detail, self.depth) if not compact else (self.detail, self.depth)):
            bar.addWidget(w)
        bar.addWidget(self.style)
        bar.addWidget(QtWidgets.QLabel("Height"))
        bar.addWidget(self.height_sl)
        for w in (self.fog_chk, self.orbit_chk, self.view_combo, self.fps_lbl):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.big_btn)
        self.set_view("Front")
        self._orbit = QtCore.QTimer(self)
        self._orbit.timeout.connect(self._step_orbit)
        self.orbit_chk.toggled.connect(lambda on: self._orbit.start(33) if on else self._orbit.stop())
        self._fps_t, self._fps_n = time.monotonic(), 0
        self._check = QtCore.QTimer(self)
        self._check.timeout.connect(self._tick)
        self._check.start(1000)

    # ---- settings ------------------------------------------------------------------------
    def _get(self, key, default, typ):
        if self.settings is None:
            return default
        try:
            return self.settings.value(f"wf3d/{key}", default, type=typ)
        except Exception:  # noqa: BLE001
            return default

    def _changed(self, key, val):
        if self.settings is not None:
            self.settings.setValue(f"wf3d/{key}", val)
        it = self.item
        if key == "detail":
            it.resize_grid(int(val), it.rows)
        elif key == "depth":
            it.resize_grid(it.cols, int(val))
        elif key == "height":
            it.hscale = int(val) / 100
        elif key == "style":
            it.style = str(val)
        elif key == "fog":
            it.fog = 0.85 if val else 0.0
        self._place_labels()
        it.update()

    # ---- camera --------------------------------------------------------------------------
    def set_view(self, name: str):
        el, az, dist = VIEWS.get(name, VIEWS["Front"])
        self.glw.setCameraPosition(pos=QtGui.QVector3D(0, 0.05, 0.2), distance=dist, elevation=el, azimuth=az)

    def _step_orbit(self):
        o = self.glw.opts
        az = o["azimuth"] + 0.25
        el = 24 + 10 * math.sin(time.monotonic() / 9)
        self.glw.setCameraPosition(azimuth=az, elevation=el)

    # ---- data ----------------------------------------------------------------------------
    def set_background(self, color):
        c = QtGui.QColor(color)
        self.glw.setBackgroundColor(c)
        self.item.bg = (c.redF(), c.greenF(), c.blueF())
        self.item.update()

    def set_lut(self, lut):
        self.item.set_lut(lut)

    def push(self, row01, span: tuple[float, float] | None = None):
        """One spectrum as 0..1 heights; span = (low Hz, high Hz) for the frequency labels."""
        self.item.push(row01)
        if span is not None and span != self._span:
            self._span = span
            self._place_labels()
        self._fps_n += 1

    def clear(self):
        self.item.clear()

    def _place_labels(self):
        for t in self._labels:
            self.glw.removeItem(t)
        self._labels = []
        if self._span is None or not hasattr(gl, "GLTextItem"):
            return
        lo, hi = self._span
        n = 5
        for k in range(n):
            f = lo + (hi - lo) * k / (n - 1)
            x = -1 + 2 * k / (n - 1)
            t = gl.GLTextItem(pos=(x - 0.06, -1.12, 0), text=f"{f / 1e6:.3f} MHz", color=(200, 210, 225, 255))
            self.glw.addItem(t)
            self._labels.append(t)

    def _tick(self):
        if self.item.failed:
            self._check.stop()
            self.failed.emit(self.item.failed)
            return
        now = time.monotonic()
        dt = now - self._fps_t
        frames = self.item.frames
        rate = (frames - getattr(self, "_last_frames", 0)) / max(1e-3, dt)
        self._last_frames, self._fps_t = frames, now
        tri = 2 * (self.item.cols - 1) * (self.item.rows - 1)
        self.fps_lbl.setText(f"{rate:.0f} fps · {tri / 1e6:.1f} M triangles" if frames else "")


class Waterfall3DWindow(QtWidgets.QWidget):
    """The big pop-out window: the same landscape, fed by the scope, with the full control bar."""

    def __init__(self, settings=None):
        super().__init__(None, QtCore.Qt.Window)
        self.setWindowTitle("3D waterfall")
        self.resize(1280, 760)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        self.view = Waterfall3DView(settings, self, compact=False)
        self.view.big_btn.setVisible(False)
        v.addWidget(self.view)
