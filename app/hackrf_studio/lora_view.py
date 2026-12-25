"""LoRa tab: Meshtastic public-channel chat, nodes and positions, and every other
LoRa frame heard on the chosen channels (LoRaWAN headers, raw frames).  Receive only.

The app owns the radio: it listens to startRequested(channels) (absolute
frequencies), tunes (decoders.lora.plan_tuning picks a centre and a sample rate),
feeds a decoders.lora.LoraReceiver, hands its frames to the shared MeshTracker
and calls refresh() about twice a second.
"""
from __future__ import annotations

import datetime as _dt
import time

from PySide6 import QtCore, QtGui, QtWidgets

from .decoders import lora
from .decoders import meshtastic as mesh

INTRO = ("<b>LoRa / Meshtastic</b> (US 902-928 MHz): hears Meshtastic radios and shows the "
         "<i>public</i> default channel's chat, the nodes with their names, hardware, battery and "
         "position, and every other LoRa packet on the channel (LoRaWAN sensors show their address "
         "and counter; their data stays encrypted). Receive only.")

HELP = ("<b>Antenna</b>: a 915 MHz antenna, or the telescopic one collapsed to about 8 cm (a quarter wave). "
        "<b>Be patient</b>: Meshtastic nodes announce themselves and their position every 15 minutes to a "
        "few hours, so the node list fills in slowly; chat appears when someone writes. Only the public "
        "default channel is readable. Private channels and direct messages stay encrypted unless you "
        "enter <i>your own</i> channel key.")

CUSTOM_BWS = [(125e3, "125 kHz"), (250e3, "250 kHz"), (500e3, "500 kHz")]
MAX_SPAN_HZ = 16e6       # roughly what lora.plan_tuning fits in 20 Msps (edges and DC spike kept clear)

MSG_COLS = ["Time", "From", "Message", "Channel", "SNR (dB)", "Hops"]
NODE_COLS = ["ID", "Name", "Short", "Hardware", "Role", "Last heard", "SNR (dB)", "Hops", "Position",
             "Altitude (m)", "Battery", "Voltage", "Packets", "Heard on"]
PKT_COLS = ["Time", "Channel", "From", "To", "Type", "Details", "Status", "SNR (dB)", "RSSI (dBFS)"]
MAX_PKT_ROWS = 3000


def _ts(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t)).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _ago(t, now: float) -> str:
    if t is None:
        return ""
    d = max(0, int(now - float(t)))
    if d < 60:
        rel = f"{d} s ago"
    elif d < 3600:
        rel = f"{d // 60} min ago"
    else:
        rel = f"{d // 3600} h {d % 3600 // 60} min ago"
    return f"{_ts(t)} ({rel})"


def _fmt(v, nd=1) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


class _NumItem(QtWidgets.QTableWidgetItem):
    """Sorts by the number in UserRole (empty cells last)."""

    def __lt__(self, other):
        a = self.data(QtCore.Qt.UserRole)
        b = other.data(QtCore.Qt.UserRole)
        if a is None:
            return False
        if b is None:
            return True
        try:
            return float(a) < float(b)
        except (TypeError, ValueError):
            return str(a) < str(b)


def _table(cols, sortable=True) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.setWordWrap(False)
    t.setSortingEnabled(sortable)
    return t


class LoraView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(list)       # [{"freq": Hz, "sf", "bw", "label", ["preset"]}]
    stopRequested = QtCore.Signal()
    showOnMap = QtCore.Signal(float, float)    # lat, lon

    def __init__(self, tracker: mesh.MeshTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_pkt_seq = 0
        self._last_msg_seq = 0
        self._last_nodes_t = 0.0
        self._stats: dict | None = None

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        # ---- left: what to listen to --------------------------------------------------
        left = QtWidgets.QWidget()
        left.setMaximumWidth(400)
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lv.addWidget(intro)

        g = QtWidgets.QGroupBox("Meshtastic presets (US default slots)")
        gv = QtWidgets.QVBoxLayout(g)
        saved = str(settings.value("lora_presets", mesh.DEFAULT_PRESET) or "")
        chosen = {s for s in saved.split(",") if s}
        self.preset_boxes: dict[str, QtWidgets.QCheckBox] = {}
        for name, p in mesh.PRESETS.items():
            f = mesh.preset_frequency(name)
            cb = QtWidgets.QCheckBox(f"{name}   {f / 1e6:.4f} MHz   SF{p['sf']} · {p['bw'] / 1e3:g} kHz")
            cb.setChecked(name in chosen)
            cb.setToolTip(f"Default frequency slot of the {name} preset (coding rate 4/{4 + p['cr']}). "
                          "Most US meshes use LongFast.")
            cb.toggled.connect(self._selection_changed)
            gv.addWidget(cb)
            self.preset_boxes[name] = cb
        lv.addWidget(g)

        g = QtWidgets.QGroupBox("Other LoRa channel")
        form = QtWidgets.QGridLayout(g)
        self.custom_on = QtWidgets.QCheckBox("Listen on")
        self.custom_on.setChecked(str(settings.value("lora_custom_on", "false")).lower() == "true")
        self.custom_mhz = QtWidgets.QDoubleSpinBox()
        self.custom_mhz.setRange(400.0, 1000.0)
        self.custom_mhz.setDecimals(4)
        self.custom_mhz.setSingleStep(0.1)
        self.custom_mhz.setSuffix(" MHz")
        self.custom_mhz.setValue(float(settings.value("lora_custom_mhz", 903.9) or 903.9))
        self.custom_sf = QtWidgets.QComboBox()
        for sf in range(7, 13):
            self.custom_sf.addItem(f"SF{sf}", sf)
        self.custom_sf.setCurrentIndex(max(0, self.custom_sf.findData(int(settings.value("lora_custom_sf", 7) or 7))))
        self.custom_bw = QtWidgets.QComboBox()
        for bw, label in CUSTOM_BWS:
            self.custom_bw.addItem(label, bw)
        i = self.custom_bw.findData(float(settings.value("lora_custom_bw", 125e3) or 125e3))
        self.custom_bw.setCurrentIndex(max(0, i))
        form.addWidget(self.custom_on, 0, 0)
        form.addWidget(self.custom_mhz, 0, 1)
        form.addWidget(self.custom_sf, 0, 2)
        form.addWidget(self.custom_bw, 0, 3)
        note = QtWidgets.QLabel("Any sync word is accepted: LoRaWAN (e.g. 903.9 MHz, SF7-SF10 at 125 kHz) and "
                                "private networks show as raw frames; Meshtastic is decoded wherever it is.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #9e9e9e")
        form.addWidget(note, 1, 0, 1, 4)
        for w, sig in ((self.custom_on, "toggled"), (self.custom_mhz, "valueChanged"),
                       (self.custom_sf, "currentIndexChanged"), (self.custom_bw, "currentIndexChanged")):
            getattr(w, sig).connect(self._selection_changed)
        lv.addWidget(g)

        self.span_lbl = QtWidgets.QLabel("")
        self.span_lbl.setWordWrap(True)
        lv.addWidget(self.span_lbl)

        g = QtWidgets.QGroupBox("Your channel key (optional)")
        kf = QtWidgets.QFormLayout(g)
        self.key_edit = QtWidgets.QLineEdit()
        self.key_edit.setPlaceholderText("base64, as the Meshtastic app shows it")
        self.key_edit.setEchoMode(QtWidgets.QLineEdit.PasswordEchoOnEdit)
        self.key_name = QtWidgets.QLineEdit()
        self.key_name.setPlaceholderText("channel name (optional)")
        self.key_remember = QtWidgets.QCheckBox("Remember on this PC")
        self.key_remember.setToolTip("Stores the key in the app's settings in plain text.")
        self.key_remember.setChecked(str(settings.value("lora_key_remember", "false")).lower() == "true")
        if self.key_remember.isChecked():
            self.key_edit.setText(str(settings.value("lora_key", "") or ""))
            self.key_name.setText(str(settings.value("lora_key_name", "") or ""))
        kf.addRow("Key", self.key_edit)
        kf.addRow("Channel", self.key_name)
        kf.addRow(self.key_remember)
        self.key_lbl = QtWidgets.QLabel("Only your own key is used, to read your own channel. "
                                        "Other private channels stay encrypted; nothing is guessed.")
        self.key_lbl.setWordWrap(True)
        self.key_lbl.setStyleSheet("color: #9e9e9e")
        kf.addRow(self.key_lbl)
        self.key_edit.editingFinished.connect(self._key_changed)
        self.key_name.editingFinished.connect(self._key_changed)
        self.key_remember.toggled.connect(self._key_changed)
        lv.addWidget(g)

        self.run_btn = QtWidgets.QPushButton("▶ Start LoRa receiver")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        lv.addWidget(self.run_btn)
        self.counts_lbl = QtWidgets.QLabel("Not listening")
        self.counts_lbl.setWordWrap(True)
        lv.addWidget(self.counts_lbl)
        help_lbl = QtWidgets.QLabel(HELP)
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color: #9e9e9e")
        lv.addWidget(help_lbl)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMaximumWidth(420)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        h.addWidget(scroll)

        # ---- right: messages, nodes, packets ------------------------------------------
        right = QtWidgets.QVBoxLayout()
        self.tabs = QtWidgets.QTabWidget()
        self.msg_table = _table(MSG_COLS, sortable=False)
        self.msg_table.setWordWrap(True)
        self.msg_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.msg_table.horizontalHeader().setStretchLastSection(False)
        self.tabs.addTab(self.msg_table, "💬 Messages")
        self.node_table = _table(NODE_COLS)
        self.node_table.cellDoubleClicked.connect(self._node_activated)
        self.node_table.setToolTip("Double-click a node with a position to show it on the map.")
        self.tabs.addTab(self.node_table, "📟 Nodes")
        self.pkt_table = _table(PKT_COLS, sortable=False)
        self.tabs.addTab(self.pkt_table, "📦 Packets")
        right.addWidget(self.tabs, 1)
        bar = QtWidgets.QHBoxLayout()
        map_btn = QtWidgets.QPushButton("🗺 Show on map")
        map_btn.setToolTip("Shows the selected node (or the newest position) on the map.")
        map_btn.clicked.connect(self._map_clicked)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        bar.addWidget(map_btn)
        bar.addWidget(clear)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)

        self._key_changed(quiet=True)
        self._selection_changed()

    # ---- selection -----------------------------------------------------------------
    def selected_channels(self) -> list[dict]:
        names = [n for n, cb in self.preset_boxes.items() if cb.isChecked()]
        chans = mesh.preset_channels(names)
        if self.custom_on.isChecked():
            mhz = self.custom_mhz.value()
            sf = int(self.custom_sf.currentData())
            bw = float(self.custom_bw.currentData())
            chans.append({"freq": round(mhz * 1e6, 1), "sf": sf, "bw": bw,
                          "label": f"LoRa {mhz:.4f} MHz SF{sf}/{bw / 1e3:g}k"})
        return chans

    def _selection_changed(self, *_):
        names = [n for n, cb in self.preset_boxes.items() if cb.isChecked()]
        self.settings.setValue("lora_presets", ",".join(names))
        self.settings.setValue("lora_custom_on", self.custom_on.isChecked())
        self.settings.setValue("lora_custom_mhz", self.custom_mhz.value())
        self.settings.setValue("lora_custom_sf", int(self.custom_sf.currentData()))
        self.settings.setValue("lora_custom_bw", float(self.custom_bw.currentData()))
        chans = self.selected_channels()
        if not chans:
            self.span_lbl.setText("<span style='color:#ffab91'>Pick at least one channel.</span>")
            self.run_btn.setEnabled(self.running)
            return
        lo = min(c["freq"] - c["bw"] / 2 for c in chans)
        hi = max(c["freq"] + c["bw"] / 2 for c in chans)
        span = hi - lo
        try:
            centre, fs, _ = lora.plan_tuning(chans)
        except ValueError:
            self.span_lbl.setText(f"<span style='color:#ffab91'>These channels spread over {span / 1e6:.1f} MHz; "
                                  f"the HackRF hears about {MAX_SPAN_HZ / 1e6:.0f} MHz at once. "
                                  "Pick channels closer together.</span>")
            self.run_btn.setEnabled(self.running)
            return
        n = len(chans)
        self.span_lbl.setText(f"{n} channel{'s' if n != 1 else ''}"
                              + (f" within {span / 1e6:.1f} MHz" if n > 1 else "")
                              + f": tuned to {centre / 1e6:.3f} MHz at {fs / 1e6:g} Msps"
                              + (" (more channels and higher rates cost more CPU)" if fs > 10e6 else ""))
        self.run_btn.setEnabled(True)

    def _key_changed(self, *_, quiet: bool = False):
        text = self.key_edit.text().strip()
        name = self.key_name.text().strip()
        remember = self.key_remember.isChecked()
        self.settings.setValue("lora_key_remember", remember)
        self.settings.setValue("lora_key", text if remember else "")
        self.settings.setValue("lora_key_name", name if remember else "")
        try:
            self.tracker.set_user_key(text or None, name or None)
            if text:
                self.key_lbl.setText("Your key is used for packets that don't decode with the public key."
                                     + (f" Channel: {name}." if name else ""))
                self.key_lbl.setStyleSheet("color: #a5d6a7")
            else:
                self.key_lbl.setText("Only your own key is used, to read your own channel. "
                                     "Other private channels stay encrypted; nothing is guessed.")
                self.key_lbl.setStyleSheet("color: #9e9e9e")
        except ValueError as e:
            self.tracker.set_user_key(None)
            if not quiet:
                self.key_lbl.setText(f"That key isn't valid: {e}.")
                self.key_lbl.setStyleSheet("color: #ffab91")

    # ---- run ----------------------------------------------------------------------
    def _toggled(self, on: bool):
        if on:
            chans = self.selected_channels()
            if not chans:
                self.set_running(False)
                return
            self.startRequested.emit(chans)
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop LoRa receiver" if on else "▶ Start LoRa receiver")
        self.run_btn.blockSignals(False)
        for cb in self.preset_boxes.values():
            cb.setEnabled(not on)
        for w in (self.custom_on, self.custom_mhz, self.custom_sf, self.custom_bw):
            w.setEnabled(not on)
        if not on:
            self._stats = None
            self._selection_changed()
        self._update_counts()

    # ---- map ------------------------------------------------------------------------
    def _node_activated(self, row: int, _col: int):
        it = self.node_table.item(row, 0)
        pos = it.data(QtCore.Qt.UserRole + 1) if it else None
        if pos:
            self.showOnMap.emit(float(pos[0]), float(pos[1]))

    def _map_clicked(self):
        row = self.node_table.currentRow()
        if row >= 0:
            it = self.node_table.item(row, 0)
            pos = it.data(QtCore.Qt.UserRole + 1) if it else None
            if pos:
                self.showOnMap.emit(float(pos[0]), float(pos[1]))
                return
        ps = sorted(self.tracker.positions(), key=lambda p: -p["last_heard"])
        if ps:
            self.showOnMap.emit(float(ps[0]["lat"]), float(ps[0]["lon"]))

    def _clear(self):
        self.tracker.clear()
        self.msg_table.setRowCount(0)
        self.node_table.setRowCount(0)
        self.pkt_table.setRowCount(0)
        self._version = -1
        self._last_pkt_seq = 0
        self._last_msg_seq = 0
        self._update_counts()

    # ---- refresh --------------------------------------------------------------------------
    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second."""
        if stats is not None:
            self._stats = stats
        now = time.time()
        version = self.tracker.version
        if version != self._version:
            snap = self.tracker.snapshot()
            self._version = version
            self._add_messages(snap["messages"])
            self._add_packets(snap["packets"])
            self._fill_nodes(snap["nodes"], now)
            self._last_nodes_t = now
        elif now - self._last_nodes_t > 10.0:
            self._fill_nodes(self.tracker.snapshot()["nodes"], now)     # refresh "x min ago"
            self._last_nodes_t = now
        self._update_counts()

    def _update_counts(self):
        with self.tracker.lock:
            c = dict(self.tracker.counts)
            nodes = len(self.tracker.nodes)
            with_pos = sum(1 for n in self.tracker.nodes.values() if n.get("lat") is not None)
        parts = [f"{nodes} node{'s' if nodes != 1 else ''} ({with_pos} with position)",
                 f"{c.get('messages', 0)} message{'s' if c.get('messages', 0) != 1 else ''}",
                 f"{c.get('frames', 0)} packets: {c.get('decrypted', 0)} decoded, {c.get('encrypted', 0)} "
                 f"encrypted, {c.get('lorawan', 0)} LoRaWAN, {c.get('other', 0)} other, "
                 f"{c.get('crc_errors', 0)} CRC errors"]
        st = self._stats
        if self.running and st:
            parts.append(f"preambles heard {st.get('preambles', 0)}, header errors {st.get('header_errors', 0)}, "
                         f"CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(f"{nodes} nodes · {c.get('frames', 0)} packets")

    def _item(self, text: str, value=None, num: bool = False) -> QtWidgets.QTableWidgetItem:
        it = _NumItem(text) if num else QtWidgets.QTableWidgetItem(text)
        it.setData(QtCore.Qt.UserRole, value if value is not None else (None if num else text))
        return it

    def _add_messages(self, msgs: list[dict]):
        new = [m for m in msgs if m["seq"] > self._last_msg_seq]
        if not new:
            return
        sb = self.msg_table.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 2
        for m in new:
            r = self.msg_table.rowCount()
            self.msg_table.insertRow(r)
            vals = [_ts(m["time"]), f"{m['from']} ({m['from_id']})" if m["from"] != m["from_id"] else m["from"],
                    m["text"], m.get("channel") or m.get("label", ""), _fmt(m.get("snr")), _fmt(m.get("hops"))]
            for c, v in enumerate(vals):
                self.msg_table.setItem(r, c, self._item(v))
            self._last_msg_seq = m["seq"]
        while self.msg_table.rowCount() > mesh.MeshTracker.MAX_MESSAGES:
            self.msg_table.removeRow(0)
        self.msg_table.resizeRowsToContents()
        if at_bottom:
            self.msg_table.scrollToBottom()

    def _add_packets(self, pkts: list[dict]):
        new = [p for p in pkts if p["seq"] > self._last_pkt_seq]
        if not new:
            return
        t = self.pkt_table
        t.setUpdatesEnabled(False)
        for p in new:
            t.insertRow(0)
            chan = p.get("label") or ""
            if not chan and p.get("freq") and p.get("sf"):
                chan = f"{p['freq'] / 1e6:.4f} MHz SF{p['sf']}"
            status = p.get("status", "")
            vals = [_ts(p["time"]), chan, p.get("from", ""), p.get("to", ""), p.get("type", ""),
                    p.get("details", ""), status, _fmt(p.get("snr")), _fmt(p.get("rssi"))]
            for c, v in enumerate(vals):
                it = self._item(str(v))
                if c == 6:
                    if "CRC" in status:
                        it.setForeground(QtGui.QColor("#ef9a9a"))
                    elif status.startswith("encrypted") or "encrypted" in status:
                        it.setForeground(QtGui.QColor("#9e9e9e"))
                    elif status in ("public", "own key") or status.startswith(("public", "own key")):
                        it.setForeground(QtGui.QColor("#a5d6a7"))
                t.setItem(0, c, it)
            self._last_pkt_seq = p["seq"]
        while t.rowCount() > MAX_PKT_ROWS:
            t.removeRow(t.rowCount() - 1)
        t.setUpdatesEnabled(True)

    def _fill_nodes(self, nodes: list[dict], now: float):
        t = self.node_table
        sel_id = None
        row = t.currentRow()
        if row >= 0 and t.item(row, 0):
            sel_id = t.item(row, 0).text()
        t.setSortingEnabled(False)
        t.setRowCount(len(nodes))
        for r, n in enumerate(nodes):
            pos = ""
            if n.get("lat") is not None and n.get("lon") is not None:
                pos = f"{n['lat']:.5f}, {n['lon']:.5f}"
            batt = ""
            if n.get("battery") is not None:
                batt = "powered" if n["battery"] > 100 else f"{n['battery']}%"
            cells = [
                (n["id"], n["id"], False), (n.get("long_name", ""), None, False), (n.get("short_name", ""), None, False),
                (n.get("hw_model", ""), None, False), (n.get("role", ""), None, False),
                (_ago(n.get("last_heard"), now), n.get("last_heard"), True),
                (_fmt(n.get("snr")), n.get("snr"), True), (_fmt(n.get("hops_away")), n.get("hops_away"), True),
                (pos, None, False), (_fmt(n.get("alt")), n.get("alt"), True),
                (batt, n.get("battery"), True), (_fmt(n.get("voltage"), 2), n.get("voltage"), True),
                (str(n.get("packets", 0)), n.get("packets", 0), True), (n.get("label", ""), None, False),
            ]
            for c, (text, val, num) in enumerate(cells):
                it = t.item(r, c)
                if it is None or isinstance(it, _NumItem) != num:
                    it = _NumItem() if num else QtWidgets.QTableWidgetItem()
                    t.setItem(r, c, it)
                it.setText(text)
                it.setData(QtCore.Qt.UserRole, val if num else text)
            first = t.item(r, 0)
            first.setData(QtCore.Qt.UserRole + 1, (n["lat"], n["lon"]) if pos else None)
            first.setToolTip("Double-click to show on the map" if pos else "No position heard yet")
        t.setSortingEnabled(True)
        if sel_id:
            for r in range(t.rowCount()):
                if t.item(r, 0) and t.item(r, 0).text() == sel_id:
                    t.selectRow(r)
                    break
