"""Remote tab: turn the phone web view on/off, PIN, port, interface, URL + QR code."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .webremote import DEFAULT_PORT, generate_pin, local_ipv4_addresses, qr_matrix

WARNING = ("Use this only on your own home network. The page is plain HTTP: don't forward this port "
           "on your router or expose it to the internet. If your phone can't connect: check it's on the same "
           "Wi-Fi (not mobile data or a guest network), set this PC's network to Private in Windows "
           "settings, and allow HackRF Studio through Windows Firewall for Private networks (Windows asks the "
           "first time).")


def qr_pixmap(text: str, scale: int = 6, border: int = 4, dpr: float = 1.0, matrix=None) -> QtGui.QPixmap:
    """The QR code as a pixmap `scale` logical pixels per module, sharp on high-DPI screens
    (drawn at the screen's device pixel ratio so Qt doesn't blur it when it scales)."""
    m = matrix if matrix is not None else qr_matrix(text)
    n = len(m) + 2 * border
    img = QtGui.QImage(n, n, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor("white"))
    black = QtGui.QColor("black").rgb()
    for r, row in enumerate(m):
        for c, v in enumerate(row):
            if v:
                img.setPixel(c + border, r + border, black)
    px = max(1, int(round(scale * max(1.0, dpr))))
    pm = QtGui.QPixmap.fromImage(img.scaled(n * px, n * px, QtCore.Qt.IgnoreAspectRatio,
                                            QtCore.Qt.FastTransformation))
    pm.setDevicePixelRatio(px / scale)
    return pm


class RemoteView(QtWidgets.QWidget):
    """Settings keys: remote/port, remote/host, remote/pin, remote/allow_control, remote/autostart.

    startRequested(dict)   {"port", "host", "pin", "allow_control"}: RemoteServer(controller, **settings)
    stopRequested()
    pinChanged(str)        while running: server.set_pin(pin)
    allowControlChanged(bool)  while running: server.set_allow_control(on)
    """

    startRequested = QtCore.Signal(dict)
    stopRequested = QtCore.Signal()
    pinChanged = QtCore.Signal(str)
    allowControlChanged = QtCore.Signal(bool)

    def __init__(self, settings: QtCore.QSettings | None = None, parent=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else QtCore.QSettings("HackRFStudio", "HackRFStudio")
        self._running = False
        self._urls: list[str] = []

        pin = str(self.settings.value("remote/pin", "") or "")
        if not self._pin_ok(pin):
            pin = generate_pin(6)
            self.settings.setValue("remote/pin", pin)

        v = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel("Run the radio from your phone's web browser over your home Wi-Fi: spectrum, "
                                 "waterfall, tuning, presets, receivers and live audio.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        top = QtWidgets.QHBoxLayout()
        self.toggle = QtWidgets.QPushButton("Turn on remote access")
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self._on_toggle)
        top.addWidget(self.toggle)
        self.state_lbl = QtWidgets.QLabel("Off")
        top.addWidget(self.state_lbl, 1)
        v.addLayout(top)

        form = QtWidgets.QFormLayout()
        self.port = QtWidgets.QSpinBox()
        self.port.setRange(1024, 65535)
        self.port.setValue(int(self.settings.value("remote/port", DEFAULT_PORT) or DEFAULT_PORT))
        self.port.valueChanged.connect(lambda x: self.settings.setValue("remote/port", int(x)))
        form.addRow("Port", self.port)

        self.iface = QtWidgets.QComboBox()
        self._fill_interfaces(str(self.settings.value("remote/host", "0.0.0.0") or "0.0.0.0"))
        self.iface.currentIndexChanged.connect(
            lambda _i: self.settings.setValue("remote/host", self.iface.currentData()))
        form.addRow("Listen on", self.iface)

        pin_row = QtWidgets.QHBoxLayout()
        self.pin_edit = QtWidgets.QLineEdit(pin)
        self.pin_edit.setEchoMode(QtWidgets.QLineEdit.Password)
        self.pin_edit.setMaxLength(32)
        self.pin_edit.setToolTip("6 to 32 characters. Changing it logs out every phone.")
        self.pin_edit.editingFinished.connect(self._pin_edited)
        pin_row.addWidget(self.pin_edit, 1)
        self.show_pin = QtWidgets.QToolButton()
        self.show_pin.setText("Show")
        self.show_pin.setCheckable(True)
        self.show_pin.toggled.connect(lambda on: (
            self.pin_edit.setEchoMode(QtWidgets.QLineEdit.Normal if on else QtWidgets.QLineEdit.Password),
            self.show_pin.setText("Hide" if on else "Show")))
        pin_row.addWidget(self.show_pin)
        regen = QtWidgets.QPushButton("New PIN")
        regen.clicked.connect(self._regen_pin)
        pin_row.addWidget(regen)
        form.addRow("PIN", pin_row)

        self.allow = QtWidgets.QCheckBox("Allow control from the phone (off = view and listen only)")
        self.allow.setChecked(str(self.settings.value("remote/allow_control", "true")).lower() == "true")
        self.allow.toggled.connect(self._allow_toggled)
        form.addRow("", self.allow)

        self.autostart = QtWidgets.QCheckBox("Turn on when HackRF Studio starts")
        self.autostart.setChecked(str(self.settings.value("remote/autostart", "false")).lower() == "true")
        self.autostart.toggled.connect(
            lambda on: self.settings.setValue("remote/autostart", "true" if on else "false"))
        form.addRow("", self.autostart)
        v.addLayout(form)

        mid = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        left.addWidget(QtWidgets.QLabel("Open on your phone (same Wi-Fi):"))
        self.url_list = QtWidgets.QListWidget()
        self.url_list.setMaximumHeight(110)
        self.url_list.currentTextChanged.connect(self._show_qr)
        left.addWidget(self.url_list)
        copy = QtWidgets.QPushButton("Copy address")
        copy.clicked.connect(self._copy_url)
        left.addWidget(copy)
        self.clients_lbl = QtWidgets.QLabel("Phones connected: 0")
        left.addWidget(self.clients_lbl)
        left.addStretch(1)
        mid.addLayout(left, 1)
        self.qr = QtWidgets.QLabel()
        self.qr.setFixedSize(260, 260)
        self.qr.setAlignment(QtCore.Qt.AlignCenter)
        self.qr.setToolTip("Scan with the phone's camera: it opens the remote and logs in (one use, 10 minutes)")
        qcol = QtWidgets.QVBoxLayout()
        qcol.addWidget(self.qr)
        self.qr_lbl = QtWidgets.QLabel("")
        self.qr_lbl.setWordWrap(True)
        self.qr_lbl.setAlignment(QtCore.Qt.AlignCenter)
        self.qr_lbl.setMaximumWidth(260)
        qcol.addWidget(self.qr_lbl)
        self.qr_new = QtWidgets.QPushButton("New pairing code")
        self.qr_new.setToolTip("Each code works once; press for another phone")
        self.qr_new.clicked.connect(lambda: self._show_qr(self.url_list.currentItem().text()
                                                          if self.url_list.currentItem() else ""))
        qcol.addWidget(self.qr_new)
        mid.addLayout(qcol)
        self.pair_code = None            # callable -> one-time code, set by the app while the server runs
        self._qr_timer = QtCore.QTimer(self)
        self._qr_timer.setInterval(9 * 60 * 1000)
        self._qr_timer.timeout.connect(lambda: self._show_qr(self.url_list.currentItem().text()
                                                             if self.url_list.currentItem() else ""))
        v.addLayout(mid)

        self.error_lbl = QtWidgets.QLabel("")
        self.error_lbl.setStyleSheet("color: #ef5350;")
        self.error_lbl.setWordWrap(True)
        self.error_lbl.hide()
        v.addWidget(self.error_lbl)
        warn = QtWidgets.QLabel("⚠ " + WARNING)
        warn.setWordWrap(True)
        warn.setStyleSheet("color: #ffb74d;")
        v.addWidget(warn)
        v.addStretch(1)
        self._sync_enabled()

    # ---------------------------------------------------------------- public
    def settings_dict(self) -> dict:
        return {"port": int(self.port.value()), "host": str(self.iface.currentData() or "0.0.0.0"),
                "pin": self.pin_edit.text(), "allow_control": self.allow.isChecked()}

    def autostart_enabled(self) -> bool:
        return self.autostart.isChecked()

    def set_running(self, on: bool, urls: list[str] | None = None):
        self._running = bool(on)
        self._urls = list(urls or [])
        self.toggle.blockSignals(True)
        self.toggle.setChecked(self._running)
        self.toggle.blockSignals(False)
        self.toggle.setText("Turn off remote access" if on else "Turn on remote access")
        self.state_lbl.setText("On" if on else "Off")
        self.url_list.clear()
        for u in self._urls:
            self.url_list.addItem(u)
        if self._urls:
            self.url_list.setCurrentRow(0)
        else:
            self.qr.clear()
        if on:
            self.error_lbl.hide()
        else:
            self.set_clients(0)
        self._sync_enabled()

    def set_clients(self, n: int):
        self.clients_lbl.setText(f"Phones connected: {int(n)}")

    def set_error(self, text: str):
        """Show why starting failed (e.g. port in use) and flip the toggle back off."""
        self.set_running(False, [])
        self.error_lbl.setText(text)
        self.error_lbl.setVisible(bool(text))

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _pin_ok(pin: str) -> bool:
        return 6 <= len(pin) <= 32 and pin.isprintable() and not pin.isspace() and pin.strip() == pin

    def _fill_interfaces(self, current: str):
        self.iface.clear()
        self.iface.addItem("All networks (0.0.0.0)", "0.0.0.0")
        for a in local_ipv4_addresses():
            self.iface.addItem(f"Only {a}", a)
        self.iface.addItem("This PC only (127.0.0.1, for testing)", "127.0.0.1")
        i = self.iface.findData(current)
        if i < 0:
            self.iface.addItem(f"{current} (not found now)", current)
            i = self.iface.count() - 1
        self.iface.setCurrentIndex(i)

    def _sync_enabled(self):
        for w in (self.port, self.iface):
            w.setEnabled(not self._running)

    def _on_toggle(self, on: bool):
        if on:
            self.error_lbl.hide()
            self.startRequested.emit(self.settings_dict())
        else:
            self.stopRequested.emit()

    def _pin_edited(self):
        pin = self.pin_edit.text()
        old = str(self.settings.value("remote/pin", ""))
        if pin == old:
            return
        if not self._pin_ok(pin):
            self.error_lbl.setText("The PIN needs 6 to 32 characters, without spaces at the ends.")
            self.error_lbl.show()
            self.pin_edit.setText(old)
            return
        self.error_lbl.hide()
        self.settings.setValue("remote/pin", pin)
        self.pinChanged.emit(pin)

    def _regen_pin(self):
        self.pin_edit.setText(generate_pin(6))
        self._pin_edited()

    def _allow_toggled(self, on: bool):
        self.settings.setValue("remote/allow_control", "true" if on else "false")
        self.allowControlChanged.emit(on)

    def _show_qr(self, url: str):
        if url:
            code = self.pair_code() if callable(self.pair_code) else None
            text = f"{url}#pair={code}" if code else url
            m = qr_matrix(text)
            self.qr.setPixmap(qr_pixmap(text, scale=max(2, 250 // (len(m) + 8)), dpr=self.devicePixelRatioF(),
                                        matrix=m))
            self.qr_lbl.setText("Scan with your phone's camera: it opens the remote and logs in. "
                                "Each code works once, for 10 minutes." if code else "Scan to open the remote.")
            self._qr_timer.start()
        else:
            self.qr.clear()
            self.qr_lbl.setText("")
            self._qr_timer.stop()

    def _copy_url(self):
        item = self.url_list.currentItem()
        if item:
            QtWidgets.QApplication.clipboard().setText(item.text())
