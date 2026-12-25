"""Meshtastic over LoRa: presets and frequency slots, the 16-byte radio header,
AES-CTR with the published default channel key, a small protobuf reader for the
useful payloads, and MeshTracker (nodes, public chat, packet log) for the LoRa tab.

Only the public default channel (1-byte PSK 0x01 = the well-known default key,
channel named after the modem preset) is decrypted, plus a key the user types
in for their own channel.  Anything else is shown as encrypted: private-channel
keys and PKI direct messages are never guessed.  LoRaWAN frames are described
from their clear-text MAC header only (DevAddr, FCnt, FPort); their payloads are
encrypted and stay that way.  Receive only.

Sources (re-implemented from reading them, no code copied):
* meshtastic/firmware src/mesh/MeshRadio.h (modemPresetToParams: SF/BW/CR per
  preset), RadioInterface.cpp (djb2 hash of the channel name -> slot,
  freq = start + bw/2 + slot*bw, US 902-928 MHz), DisplayFormatters.cpp (preset
  display names used as the default channel name), RadioInterface.h
  (PacketHeader layout and flag bits), Channels.cpp/.h (default PSK expansion,
  xor channel hash), CryptoEngine.cpp (AES-CTR nonce = packet id as u64 LE +
  sender u32 LE + 4 zero bytes, 32-bit big-endian block counter),
  RadioLibInterface.h (sync word 0x2B), preamble 16 symbols.
* meshtastic/protobufs mesh.proto, portnums.proto, telemetry.proto, config.proto
  (field numbers and enums).
* FIPS-197 appendix C (AES test vectors), RFC 3686 (AES-CTR vectors, also used
  by the firmware's test/test_crypto).
"""
from __future__ import annotations

import base64
import collections
import struct
import threading
import time

# --------------------------------------------------------------------------
# Presets and frequency slots
# --------------------------------------------------------------------------
# name -> sf, bw (Hz), cr (1..4 = 4/5..4/8), name the firmware hashes (display name)
PRESETS = {
    "ShortTurbo": {"sf": 7, "bw": 500e3, "cr": 1, "display": "ShortTurbo"},
    "ShortFast": {"sf": 7, "bw": 250e3, "cr": 1, "display": "ShortFast"},
    "ShortSlow": {"sf": 8, "bw": 250e3, "cr": 1, "display": "ShortSlow"},
    "MediumFast": {"sf": 9, "bw": 250e3, "cr": 1, "display": "MediumFast"},
    "MediumSlow": {"sf": 10, "bw": 250e3, "cr": 1, "display": "MediumSlow"},
    "LongFast": {"sf": 11, "bw": 250e3, "cr": 1, "display": "LongFast"},
    "LongModerate": {"sf": 11, "bw": 125e3, "cr": 4, "display": "LongMod"},
    "LongSlow": {"sf": 12, "bw": 125e3, "cr": 4, "display": "LongSlow"},
    "LongTurbo": {"sf": 11, "bw": 500e3, "cr": 4, "display": "LongTurbo"},   # newer firmware
}
DEFAULT_PRESET = "LongFast"
SYNC_WORD = 0x2B
PREAMBLE_LEN = 16

# region -> (start MHz, end MHz, spacing MHz)
REGIONS = {"US": (902.0, 928.0, 0.0)}

DEFAULT_KEY = bytes([0xD4, 0xF1, 0xBB, 0x3A, 0x20, 0x29, 0x07, 0x59,
                     0xF0, 0xBC, 0xFF, 0xAB, 0xCF, 0x4E, 0x69, 0x01])
BROADCAST = 0xFFFFFFFF


def djb2(s: str) -> int:
    h = 5381
    for c in s.encode("utf-8"):
        h = ((h << 5) + h + c) & 0xFFFFFFFF
    return h


def num_slots(bw: float, region: str = "US") -> int:
    start, end, spacing = REGIONS[region]
    return int((end - start) // (spacing + bw / 1e6))


def preset_frequency(name: str, region: str = "US", channel_name: str | None = None,
                     slot: int | None = None) -> float:
    """Centre frequency (Hz) a preset uses: the slot is the djb2 hash of the primary
    channel's name (the preset's display name for the default channel) modulo the
    number of slots, unless a 1-based slot number is given (LoRa config channel_num)."""
    if region not in REGIONS:
        raise ValueError(f"region {region!r} not supported")
    p = PRESETS[name]
    start, _end, spacing = REGIONS[region]
    n = num_slots(p["bw"], region)
    ch = (slot - 1) % n if slot else djb2(channel_name or p["display"]) % n
    bw_mhz = p["bw"] / 1e6
    return round((start + bw_mhz / 2.0 + ch * (bw_mhz + spacing)) * 1e6, 3)


def preset_channels(names, region: str = "US") -> list[dict]:
    """Channel dicts (absolute frequency) for LoraReceiver / startRequested."""
    out = []
    for n in names:
        p = PRESETS[n]
        out.append({"freq": preset_frequency(n, region), "sf": p["sf"], "bw": p["bw"],
                    "label": f"Meshtastic {n}", "preset": n})
    return out


# --------------------------------------------------------------------------
# Keys and channel hash
# --------------------------------------------------------------------------
def expand_psk(psk: bytes) -> bytes:
    """Firmware rules: 0 bytes or [0] = no encryption, [n] = default key with the
    last byte + n - 1, 2..15 bytes padded to 16, 17..31 padded to 32."""
    psk = bytes(psk)
    if len(psk) == 0 or psk == b"\x00":
        return b""
    if len(psk) == 1:
        k = bytearray(DEFAULT_KEY)
        k[-1] = (k[-1] + psk[0] - 1) & 0xFF
        return bytes(k)
    if len(psk) < 16:
        return psk.ljust(16, b"\x00")
    if 16 < len(psk) < 32:
        return psk.ljust(32, b"\x00")
    return psk[:32]


def parse_key(text: str) -> bytes:
    """Base64 (as the apps show it, e.g. 'AQ==' or a 16/32-byte key) -> expanded key."""
    t = text.strip()
    if not t:
        raise ValueError("empty key")
    t = t.replace("-", "+").replace("_", "/")          # URL-safe form, as in channel links
    try:
        raw = base64.b64decode(t + "=" * (-len(t) % 4), validate=True)
    except ValueError:
        raise ValueError("not base64 text") from None
    if len(raw) not in (1, 16, 32):
        raise ValueError("a channel key is 1, 16 or 32 bytes")
    k = expand_psk(raw)
    if not k:
        raise ValueError("that key means 'no encryption'")
    return k


def xor_hash(b: bytes) -> int:
    h = 0
    for x in b:
        h ^= x
    return h


def channel_hash(name: str, key: bytes) -> int:
    return xor_hash(name.encode("utf-8")) ^ xor_hash(key)


# public default channels: hash -> preset name (channel named after the preset, PSK 0x01)
DEFAULT_HASHES = {}
for _n, _p in PRESETS.items():
    DEFAULT_HASHES.setdefault(channel_hash(_p["display"], DEFAULT_KEY), _n)


# --------------------------------------------------------------------------
# AES (encrypt direction only: CTR mode needs nothing else)
# --------------------------------------------------------------------------
def _xtime(a: int) -> int:
    a <<= 1
    return (a ^ 0x11B) & 0xFF if a & 0x100 else a


def _gmul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = _xtime(a)
        b >>= 1
    return r


def _make_sbox() -> list[int]:
    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if _gmul(a, b) == 1:
                inv[a] = b
                break
    sbox = []
    for a in range(256):
        x = inv[a]
        s = x
        for i in range(1, 5):
            s ^= ((x << i) | (x >> (8 - i))) & 0xFF
        sbox.append(s ^ 0x63)
    return sbox


_SBOX = _make_sbox()
_T0 = []
for _s in _SBOX:
    _T0.append((_gmul(_s, 2) << 24) | (_s << 16) | (_s << 8) | _gmul(_s, 3))
_T1 = [((t >> 8) | (t << 24)) & 0xFFFFFFFF for t in _T0]
_T2 = [((t >> 16) | (t << 16)) & 0xFFFFFFFF for t in _T0]
_T3 = [((t >> 24) | (t << 8)) & 0xFFFFFFFF for t in _T0]


class AES:
    """AES-128/192/256 block encryption (FIPS-197)."""

    def __init__(self, key: bytes):
        key = bytes(key)
        if len(key) not in (16, 24, 32):
            raise ValueError("AES key must be 16, 24 or 32 bytes")
        nk = len(key) // 4
        self.nr = nk + 6
        w = list(struct.unpack(f">{nk}I", key))
        rcon = 1
        for i in range(nk, 4 * (self.nr + 1)):
            t = w[i - 1]
            if i % nk == 0:
                t = ((t << 8) | (t >> 24)) & 0xFFFFFFFF
                t = (_SBOX[t >> 24] << 24) | (_SBOX[(t >> 16) & 0xFF] << 16) | \
                    (_SBOX[(t >> 8) & 0xFF] << 8) | _SBOX[t & 0xFF]
                t ^= rcon << 24
                rcon = _xtime(rcon)
            elif nk > 6 and i % nk == 4:
                t = (_SBOX[t >> 24] << 24) | (_SBOX[(t >> 16) & 0xFF] << 16) | \
                    (_SBOX[(t >> 8) & 0xFF] << 8) | _SBOX[t & 0xFF]
            w.append(w[i - nk] ^ t)
        self.w = w

    def encrypt_block(self, block: bytes) -> bytes:
        w, S = self.w, _SBOX
        s0, s1, s2, s3 = struct.unpack(">4I", block)
        s0 ^= w[0]
        s1 ^= w[1]
        s2 ^= w[2]
        s3 ^= w[3]
        for r in range(1, self.nr):
            k = 4 * r
            t0 = _T0[s0 >> 24] ^ _T1[(s1 >> 16) & 0xFF] ^ _T2[(s2 >> 8) & 0xFF] ^ _T3[s3 & 0xFF] ^ w[k]
            t1 = _T0[s1 >> 24] ^ _T1[(s2 >> 16) & 0xFF] ^ _T2[(s3 >> 8) & 0xFF] ^ _T3[s0 & 0xFF] ^ w[k + 1]
            t2 = _T0[s2 >> 24] ^ _T1[(s3 >> 16) & 0xFF] ^ _T2[(s0 >> 8) & 0xFF] ^ _T3[s1 & 0xFF] ^ w[k + 2]
            t3 = _T0[s3 >> 24] ^ _T1[(s0 >> 16) & 0xFF] ^ _T2[(s1 >> 8) & 0xFF] ^ _T3[s2 & 0xFF] ^ w[k + 3]
            s0, s1, s2, s3 = t0, t1, t2, t3
        k = 4 * self.nr
        out = []
        for a, b, c, d, kw in ((s0, s1, s2, s3, w[k]), (s1, s2, s3, s0, w[k + 1]),
                               (s2, s3, s0, s1, w[k + 2]), (s3, s0, s1, s2, w[k + 3])):
            out.append(((S[a >> 24] << 24) | (S[(b >> 16) & 0xFF] << 16) |
                        (S[(c >> 8) & 0xFF] << 8) | S[d & 0xFF]) ^ kw)
        return struct.pack(">4I", *out)


def aes_ctr(key: bytes, iv: bytes, data: bytes) -> bytes:
    """AES-CTR, the last 4 IV bytes a big-endian block counter (as the firmware's
    CTR<AES> with setCounterSize(4)).  Encrypt and decrypt are the same."""
    aes = AES(key)
    iv = bytearray(iv)
    out = bytearray()
    for i in range(0, len(data), 16):
        ks = aes.encrypt_block(bytes(iv))
        chunk = data[i:i + 16]
        out += bytes(a ^ b for a, b in zip(chunk, ks))
        ctr = (int.from_bytes(iv[12:16], "big") + 1) & 0xFFFFFFFF
        iv[12:16] = ctr.to_bytes(4, "big")
    return bytes(out)


def packet_nonce(sender: int, packet_id: int) -> bytes:
    return struct.pack("<QI", packet_id & 0xFFFFFFFFFFFFFFFF, sender & 0xFFFFFFFF) + b"\x00" * 4


def crypt(key: bytes, sender: int, packet_id: int, data: bytes) -> bytes:
    return aes_ctr(key, packet_nonce(sender, packet_id), data)


# --------------------------------------------------------------------------
# Radio header
# --------------------------------------------------------------------------
HEADER_LEN = 16


def parse_header(b: bytes) -> dict | None:
    if len(b) < HEADER_LEN:
        return None
    dest, sender, pid, flags, chan, nxt, relay = struct.unpack("<IIIBBBB", b[:16])
    return {"to": dest, "from": sender, "id": pid, "flags": flags,
            "hop_limit": flags & 0x07, "want_ack": bool(flags & 0x08), "via_mqtt": bool(flags & 0x10),
            "hop_start": (flags >> 5) & 0x07, "channel": chan, "next_hop": nxt, "relay_node": relay}


def node_id(num: int) -> str:
    return f"!{num & 0xFFFFFFFF:08x}"


# --------------------------------------------------------------------------
# Protobuf (wire format) reader / writer
# --------------------------------------------------------------------------
class ProtoError(ValueError):
    pass


def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = shift = 0
    while True:
        if i >= len(b):
            raise ProtoError("truncated varint")
        c = b[i]
        i += 1
        v |= (c & 0x7F) << shift
        if not c & 0x80:
            return v, i
        shift += 7
        if shift > 63:
            raise ProtoError("varint too long")


def pb_fields(b: bytes) -> list[tuple[int, int, object]]:
    """[(field, wire type, value)]: varint -> int, 64/32-bit -> int (raw), bytes."""
    out, i = [], 0
    b = bytes(b)
    while i < len(b):
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if f == 0:
            raise ProtoError("field 0")
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            if i + 8 > len(b):
                raise ProtoError("truncated fixed64")
            v = int.from_bytes(b[i:i + 8], "little")
            i += 8
        elif wt == 2:
            n, i = _varint(b, i)
            if i + n > len(b):
                raise ProtoError("truncated bytes")
            v = b[i:i + n]
            i += n
        elif wt == 5:
            if i + 4 > len(b):
                raise ProtoError("truncated fixed32")
            v = int.from_bytes(b[i:i + 4], "little")
            i += 4
        else:
            raise ProtoError(f"wire type {wt}")
        out.append((f, wt, v))
    return out


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def _i64(v: int) -> int:
    return v - (1 << 64) if v & (1 << 63) else v


def _zz(v: int) -> int:
    return (v >> 1) ^ -(v & 1)


def _f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", v & 0xFFFFFFFF))[0]


def _str(v) -> str:
    return bytes(v).decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else ""


def _packed(wt: int, v, kind: str) -> list[int]:
    """Repeated numeric field, packed (wire 2) or not."""
    if wt != 2:
        return [v]
    out, i = [], 0
    if kind == "fixed32":
        return [int.from_bytes(v[j:j + 4], "little") for j in range(0, len(v) - 3, 4)]
    while i < len(v):
        x, i = _varint(v, i)
        out.append(x)
    return out


def _enc_varint(v: int) -> bytes:
    v &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def pb_encode(fields: list[tuple[int, str, object]]) -> bytes:
    """[(field, kind, value)] with kind varint/sint/fixed32/sfixed32/float/bytes/string."""
    out = bytearray()
    for f, kind, v in fields:
        if v is None:
            continue
        if kind == "varint":
            out += _enc_varint(f << 3) + _enc_varint(int(v))
        elif kind == "sint":
            v = int(v)
            out += _enc_varint(f << 3) + _enc_varint((v << 1) ^ (v >> 63))
        elif kind in ("fixed32", "sfixed32"):
            out += _enc_varint((f << 3) | 5) + struct.pack("<I", int(v) & 0xFFFFFFFF)
        elif kind == "float":
            out += _enc_varint((f << 3) | 5) + struct.pack("<f", float(v))
        elif kind in ("bytes", "string"):
            b = v.encode("utf-8") if isinstance(v, str) else bytes(v)
            out += _enc_varint((f << 3) | 2) + _enc_varint(len(b)) + b
        else:
            raise ValueError(kind)
    return bytes(out)


# --------------------------------------------------------------------------
# Meshtastic messages
# --------------------------------------------------------------------------
PORTNUMS = {
    0: "UNKNOWN_APP", 1: "TEXT_MESSAGE_APP", 2: "REMOTE_HARDWARE_APP", 3: "POSITION_APP", 4: "NODEINFO_APP",
    5: "ROUTING_APP", 6: "ADMIN_APP", 7: "TEXT_MESSAGE_COMPRESSED_APP", 8: "WAYPOINT_APP", 9: "AUDIO_APP",
    10: "DETECTION_SENSOR_APP", 11: "ALERT_APP", 12: "KEY_VERIFICATION_APP", 13: "REMOTE_SHELL_APP",
    32: "REPLY_APP", 33: "IP_TUNNEL_APP", 34: "PAXCOUNTER_APP", 35: "STORE_FORWARD_PLUSPLUS_APP",
    36: "NODE_STATUS_APP", 37: "MESH_BEACON_APP", 38: "PAGING_APP", 64: "SERIAL_APP", 65: "STORE_FORWARD_APP",
    67: "TELEMETRY_APP", 68: "ZPS_APP", 69: "SIMULATOR_APP", 70: "TRACEROUTE_APP", 71: "NEIGHBORINFO_APP",
    72: "ATAK_PLUGIN", 73: "MAP_REPORT_APP", 74: "POWERSTRESS_APP", 75: "LORAWAN_BRIDGE",
    76: "RETICULUM_TUNNEL_APP", 77: "CAYENNE_APP", 78: "ATAK_PLUGIN_V2", 79: "LORA_OTA_APP",
    112: "GROUPALARM_APP", 256: "PRIVATE_APP", 257: "ATAK_FORWARDER",
}
PORT_LABELS = {
    1: "Text", 3: "Position", 4: "Node info", 5: "Routing", 6: "Admin", 7: "Text (compressed)", 8: "Waypoint",
    10: "Detection sensor", 11: "Alert", 34: "Paxcounter", 65: "Store & forward", 67: "Telemetry",
    70: "Traceroute", 71: "Neighbor info", 72: "ATAK", 73: "Map report", 78: "ATAK",
}

HW_MODELS = {
    0: "UNSET", 1: "TLORA_V2", 2: "TLORA_V1", 3: "TLORA_V2_1_1P6", 4: "TBEAM", 5: "HELTEC_V2_0", 6: "TBEAM_V0P7",
    7: "T_ECHO", 8: "TLORA_V1_1P3", 9: "RAK4631", 10: "HELTEC_V2_1", 11: "HELTEC_V1", 12: "LILYGO_TBEAM_S3_CORE",
    13: "RAK11200", 14: "NANO_G1", 15: "TLORA_V2_1_1P8", 16: "TLORA_T3_S3", 17: "NANO_G1_EXPLORER",
    18: "NANO_G2_ULTRA", 19: "LORA_TYPE", 20: "WIPHONE", 21: "WIO_WM1110", 22: "RAK2560", 23: "HELTEC_HRU_3601",
    24: "HELTEC_WIRELESS_BRIDGE", 25: "STATION_G1", 26: "RAK11310", 27: "MAKERFABS_TRACKER",
    28: "MAKERFABS_RESERVED", 29: "CANARYONE", 30: "RP2040_LORA", 31: "STATION_G2", 32: "LORA_RELAY_V1",
    33: "T_ECHO_PLUS", 34: "PPR", 35: "GENIEBLOCKS", 36: "NRF52_UNKNOWN", 37: "PORTDUINO", 38: "ANDROID_SIM",
    39: "DIY_V1", 40: "NRF52840_PCA10059", 41: "DR_DEV", 42: "M5STACK", 43: "HELTEC_V3", 44: "HELTEC_WSL_V3",
    45: "BETAFPV_2400_TX", 46: "BETAFPV_900_NANO_TX", 47: "RPI_PICO", 48: "HELTEC_WIRELESS_TRACKER",
    49: "HELTEC_WIRELESS_PAPER", 50: "T_DECK", 51: "T_WATCH_S3", 52: "PICOMPUTER_S3", 53: "HELTEC_HT62",
    54: "EBYTE_ESP32_S3", 55: "ESP32_S3_PICO", 56: "CHATTER_2", 57: "HELTEC_WIRELESS_PAPER_V1_0",
    58: "HELTEC_WIRELESS_TRACKER_V1_0", 59: "UNPHONE", 60: "TD_LORAC", 61: "CDEBYTE_EORA_S3", 62: "TWC_MESH_V4",
    63: "NRF52_PROMICRO_DIY", 64: "RADIOMASTER_900_BANDIT_NANO", 65: "HELTEC_CAPSULE_SENSOR_V3",
    66: "HELTEC_VISION_MASTER_T190", 67: "HELTEC_VISION_MASTER_E213", 68: "HELTEC_VISION_MASTER_E290",
    69: "HELTEC_MESH_NODE_T114", 70: "SENSECAP_INDICATOR", 71: "TRACKER_T1000_E", 72: "RAK3172", 73: "WIO_E5",
    74: "RADIOMASTER_900_BANDIT", 75: "ME25LS01_4Y10TD", 76: "RP2040_FEATHER_RFM95", 77: "M5STACK_COREBASIC",
    78: "M5STACK_CORE2", 79: "RPI_PICO2", 80: "M5STACK_CORES3", 81: "SEEED_XIAO_S3", 82: "MS24SF1", 83: "TLORA_C6",
    84: "WISMESH_TAP", 85: "ROUTASTIC", 86: "MESH_TAB", 87: "MESHLINK", 88: "XIAO_NRF52_KIT", 89: "THINKNODE_M1",
    90: "THINKNODE_M2", 91: "T_ETH_ELITE", 92: "HELTEC_SENSOR_HUB", 93: "MUZI_BASE", 94: "HELTEC_MESH_POCKET",
    95: "SEEED_SOLAR_NODE", 96: "NOMADSTAR_METEOR_PRO", 97: "CROWPANEL", 98: "LINK_32", 99: "SEEED_WIO_TRACKER_L1",
    100: "SEEED_WIO_TRACKER_L1_EINK", 101: "MUZI_R1_NEO", 102: "T_DECK_PRO", 103: "T_LORA_PAGER",
    104: "M5STACK_RESERVED", 105: "WISMESH_TAG", 106: "RAK3312", 107: "THINKNODE_M5", 108: "HELTEC_MESH_SOLAR",
    109: "T_ECHO_LITE", 110: "HELTEC_V4", 111: "M5STACK_C6L", 112: "M5STACK_CARDPUTER_ADV",
    113: "HELTEC_WIRELESS_TRACKER_V2", 114: "T_WATCH_ULTRA", 115: "THINKNODE_M3", 116: "WISMESH_TAP_V2",
    117: "RAK3401", 118: "RAK6421", 119: "THINKNODE_M4", 120: "THINKNODE_M6", 121: "MESHSTICK_1262",
    122: "TBEAM_1_WATT", 123: "T5_S3_EPAPER_PRO", 124: "TBEAM_BPF", 125: "MINI_EPAPER_S3", 126: "TDISPLAY_S3_PRO",
    127: "HELTEC_MESH_NODE_T096", 128: "MESH_TRACKER_X1", 129: "THINKNODE_M7", 130: "THINKNODE_M8",
    131: "THINKNODE_M9", 132: "HELTEC_V4_R8", 133: "HELTEC_MESH_NODE_T1", 134: "STATION_G3", 135: "T_IMPULSE_PLUS",
    136: "T_ECHO_CARD", 137: "SEEED_WIO_TRACKER_L2", 138: "CROWPANEL_P4", 139: "HELTEC_MESH_TOWER_V2",
    140: "MESHNOLOGY_W10", 141: "HELTEC_RC32", 142: "HELTEC_RC52", 143: "HELTEC_RCC6",
    144: "SEEED_WIO_TRACKER_L1_PRO_1W", 145: "MESHNOLOGY_W12", 146: "MESHPAGER_X2", 147: "T_CONNECT_PRO",
    148: "AXIOMETA_GENESIS_MINI", 149: "MAKERFABS_NOMAD_TERMINAL", 150: "THINKNODE_MX", 151: "NODARA",
    152: "HELTEC_MESH_POCKET_V2", 153: "MESHNOLOGY_W15", 154: "M5STACK_SOLAR_NODE", 155: "RAK11722",
    254: "VIRTUAL_NODE", 255: "PRIVATE_HW",
}
ROLES = {0: "Client", 1: "Client mute", 2: "Router", 3: "Router client", 4: "Repeater", 5: "Tracker",
         6: "Sensor", 7: "TAK", 8: "Client hidden", 9: "Lost and found", 10: "TAK tracker", 11: "Router late",
         12: "Client base"}
ROUTING_ERRORS = {0: "ACK", 1: "no route", 2: "got NAK", 3: "timeout", 4: "no interface", 5: "max retransmit",
                  6: "no channel", 7: "too large", 8: "no response", 9: "duty cycle limit", 32: "bad request",
                  33: "not authorized", 34: "PKI failed", 35: "PKI unknown key", 36: "admin bad session key",
                  37: "admin key unauthorized", 38: "rate limit exceeded", 39: "PKI send failed (public key)"}

# Data message: field -> allowed wire type (used to validate a decryption)
_DATA_WT = {1: 0, 2: 2, 3: 0, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5, 9: 0, 10: 2}


def parse_data(b: bytes) -> dict | None:
    """meshtastic.Data -> dict, or None when the bytes are not a plausible Data
    message (how a wrong key is recognised)."""
    try:
        fields = pb_fields(b)
    except ProtoError:
        return None
    d = {}
    for f, wt, v in fields:
        if _DATA_WT.get(f) != wt:
            return None
        if f == 1:
            d["portnum"] = v
        elif f == 2:
            d["payload"] = v
        elif f == 3:
            d["want_response"] = bool(v)
        elif f == 4:
            d["dest"] = v
        elif f == 5:
            d["source"] = v
        elif f == 6:
            d["request_id"] = v
        elif f == 7:
            d["reply_id"] = v
        elif f == 8:
            d["emoji"] = v
        elif f == 9:
            d["bitfield"] = v
    if not 0 < d.get("portnum", 0) < 512:
        return None
    d.setdefault("payload", b"")
    return d


def parse_position(b: bytes) -> dict:
    p = {}
    for f, wt, v in pb_fields(b):
        if f == 1 and wt == 5:
            p["lat"] = _s32(v) / 1e7
        elif f == 2 and wt == 5:
            p["lon"] = _s32(v) / 1e7
        elif f == 3 and wt == 0:
            p["alt"] = _s32(_i64(v))
        elif f == 4 and wt == 5:
            p["time"] = v
        elif f == 7 and wt == 5:
            p["timestamp"] = v
        elif f == 9 and wt == 0:
            p["alt_hae"] = _zz(v)
        elif f == 11 and wt == 0:
            p["pdop"] = v / 100.0
        elif f == 12 and wt == 0:
            p["hdop"] = v / 100.0
        elif f == 15 and wt == 0:
            p["ground_speed"] = v
        elif f == 16 and wt == 0:
            p["ground_track"] = v / 1e5
        elif f == 19 and wt == 0:
            p["sats"] = v
        elif f == 23 and wt == 0:
            p["precision_bits"] = v
    return p


def parse_user(b: bytes) -> dict:
    u = {}
    for f, wt, v in pb_fields(b):
        if f == 1 and wt == 2:
            u["id"] = _str(v)
        elif f == 2 and wt == 2:
            u["long_name"] = _str(v)
        elif f == 3 and wt == 2:
            u["short_name"] = _str(v)
        elif f == 4 and wt == 2:
            u["macaddr"] = bytes(v).hex(":")
        elif f == 5 and wt == 0:
            u["hw_model_num"] = v
            u["hw_model"] = HW_MODELS.get(v, f"model {v}")
        elif f == 6 and wt == 0:
            u["is_licensed"] = bool(v)
        elif f == 7 and wt == 0:
            u["role"] = ROLES.get(v, str(v))
        elif f == 8 and wt == 2:
            u["has_public_key"] = len(v) == 32
    return u


_DEVICE = {1: ("battery", "u"), 2: ("voltage", "f"), 3: ("channel_util", "f"), 4: ("air_util_tx", "f"),
           5: ("uptime", "u")}
_ENV = {1: ("temperature", "f"), 2: ("humidity", "f"), 3: ("pressure", "f"), 4: ("gas_resistance", "f"),
        5: ("env_voltage", "f"), 6: ("env_current", "f"), 7: ("iaq", "u"), 8: ("distance", "f"), 9: ("lux", "f"),
        13: ("wind_direction", "u"), 14: ("wind_speed", "f"), 15: ("weight", "f"), 16: ("wind_gust", "f"),
        18: ("radiation", "f"), 19: ("rainfall_1h", "f"), 20: ("rainfall_24h", "f")}
_POWER = {1: ("ch1_voltage", "f"), 2: ("ch1_current", "f"), 3: ("ch2_voltage", "f"), 4: ("ch2_current", "f"),
          5: ("ch3_voltage", "f"), 6: ("ch3_current", "f")}
_LOCAL = {1: ("uptime", "u"), 2: ("channel_util", "f"), 3: ("air_util_tx", "f"), 4: ("packets_tx", "u"),
          5: ("packets_rx", "u"), 6: ("packets_rx_bad", "u"), 7: ("online_nodes", "u"), 8: ("total_nodes", "u")}


def _metrics(b: bytes, table: dict) -> dict:
    out = {}
    for f, wt, v in pb_fields(b):
        if f in table:
            name, kind = table[f]
            if kind == "f" and wt == 5:
                out[name] = round(_f32(v), 3)
            elif kind == "u" and wt == 0:
                out[name] = v
    return out


def parse_telemetry(b: bytes) -> dict:
    t = {}
    for f, wt, v in pb_fields(b):
        if f == 1 and wt == 5:
            t["time"] = v
        elif f == 2 and wt == 2:
            t["kind"] = "device"
            t.update(_metrics(v, _DEVICE))
        elif f == 3 and wt == 2:
            t["kind"] = "environment"
            t.update(_metrics(v, _ENV))
        elif f == 4 and wt == 2:
            t["kind"] = "air quality"
        elif f == 5 and wt == 2:
            t["kind"] = "power"
            t.update(_metrics(v, _POWER))
        elif f == 6 and wt == 2:
            t["kind"] = "local stats"
            t.update(_metrics(v, _LOCAL))
        elif f == 7 and wt == 2:
            t["kind"] = "health"
        elif f == 8 and wt == 2:
            t["kind"] = "host"
    return t


def parse_neighbors(b: bytes) -> dict:
    n = {"neighbors": []}
    for f, wt, v in pb_fields(b):
        if f == 1 and wt == 0:
            n["node_id"] = node_id(v)
        elif f == 3 and wt == 0:
            n["interval_s"] = v
        elif f == 4 and wt == 2:
            nb = {}
            for g, gwt, gv in pb_fields(v):
                if g == 1 and gwt == 0:
                    nb["id"] = node_id(gv)
                elif g == 2 and gwt == 5:
                    nb["snr"] = round(_f32(gv), 1)
            n["neighbors"].append(nb)
    return n


def parse_waypoint(b: bytes) -> dict:
    w = {}
    for f, wt, v in pb_fields(b):
        if f == 1 and wt == 0:
            w["id"] = v
        elif f == 2 and wt == 5:
            w["lat"] = _s32(v) / 1e7
        elif f == 3 and wt == 5:
            w["lon"] = _s32(v) / 1e7
        elif f == 6 and wt == 2:
            w["name"] = _str(v)
        elif f == 7 and wt == 2:
            w["description"] = _str(v)
    return w


def parse_route(b: bytes) -> dict:
    r = {"route": [], "route_back": []}
    for f, wt, v in pb_fields(b):
        if f == 1:
            r["route"] += [node_id(x) for x in _packed(wt, v, "fixed32")]
        elif f == 3:
            r["route_back"] += [node_id(x) for x in _packed(wt, v, "fixed32")]
    return r


def parse_routing(b: bytes) -> dict:
    for f, wt, v in pb_fields(b):
        if f == 3 and wt == 0:
            return {"error": ROUTING_ERRORS.get(v, str(v)), "error_code": v}
        if f in (1, 2) and wt == 2:
            return {"route": parse_route(v)["route"], "kind": "request" if f == 1 else "reply"}
    return {}


def describe_payload(portnum: int, payload: bytes) -> tuple[dict, str]:
    """Parse the payload of a known port -> (fields, one-line description)."""
    try:
        if portnum == 1:
            text = payload.decode("utf-8", "replace")
            return {"text": text}, text
        if portnum == 3:
            p = parse_position(payload)
            if "lat" in p and "lon" in p:
                s = f"{p['lat']:.5f}, {p['lon']:.5f}"
                if "alt" in p:
                    s += f", {p['alt']} m"
                if "sats" in p:
                    s += f", {p['sats']} sats"
            else:
                s = "no position"
            return {"position": p}, s
        if portnum == 4:
            u = parse_user(payload)
            s = f"{u.get('long_name', '?')} ({u.get('short_name', '?')})"
            if u.get("hw_model"):
                s += f", {u['hw_model']}"
            if u.get("role"):
                s += f", {u['role']}"
            return {"user": u}, s
        if portnum == 67:
            t = parse_telemetry(payload)
            parts = []
            for k, fmt in (("battery", "battery {}%"), ("voltage", "{:.2f} V"), ("channel_util", "ch util {:.1f}%"),
                           ("air_util_tx", "air tx {:.1f}%"), ("temperature", "{:.1f} °C"),
                           ("humidity", "{:.0f}% RH"), ("pressure", "{:.1f} hPa"), ("uptime", "up {} s")):
                if k in t:
                    parts.append(fmt.format(t[k]))
            known = {"time", "kind", "battery", "voltage", "channel_util", "air_util_tx", "temperature",
                     "humidity", "pressure", "uptime"}
            parts += [f"{k} {v:g}" for k, v in t.items() if k not in known and isinstance(v, (int, float))]
            return {"telemetry": t}, f"{t.get('kind', 'telemetry')}: " + (", ".join(parts) or "-")
        if portnum == 71:
            n = parse_neighbors(payload)
            return {"neighbors": n}, f"{len(n['neighbors'])} neighbours"
        if portnum == 8:
            w = parse_waypoint(payload)
            s = w.get("name", "waypoint")
            if "lat" in w and "lon" in w:
                s += f" at {w['lat']:.5f}, {w['lon']:.5f}"
            return {"waypoint": w}, s
        if portnum == 70:
            r = parse_route(payload)
            return {"traceroute": r}, "route " + (" → ".join(r["route"]) or "(direct)")
        if portnum == 5:
            r = parse_routing(payload)
            return {"routing": r}, r.get("error", r.get("kind", "routing"))
        if portnum == 7:
            return {}, f"compressed text, {len(payload)} bytes"
    except ProtoError as e:
        return {}, f"malformed payload ({e})"
    return {}, f"{len(payload)} bytes"


def decode_packet(raw: bytes, user_keys: list[tuple[bytes, str | None]] | None = None) -> dict | None:
    """A Meshtastic radio frame (header + encrypted Data) -> dict, or None if too short.

    status: 'public' (default channel decrypted), 'own key' (the user's key),
    'encrypted (private channel)', 'encrypted (direct message)', 'not decodable'."""
    h = parse_header(raw)
    if h is None:
        return None
    body = bytes(raw[HEADER_LEN:])
    out = dict(h)
    out.update({"from_id": node_id(h["from"]),
                "to_id": "broadcast" if h["to"] == BROADCAST else node_id(h["to"]),
                "hops_away": (h["hop_start"] - h["hop_limit"]) if h["hop_start"] >= h["hop_limit"] and
                h["hop_start"] else None,
                "encrypted_len": len(body), "status": "encrypted (private channel)", "port": None})
    tries = []
    if h["channel"] in DEFAULT_HASHES:
        tries.append((DEFAULT_KEY, "public", DEFAULT_HASHES[h["channel"]]))
    for key, name in user_keys or []:
        if name and channel_hash(name, key) != h["channel"]:
            continue
        tries.append((key, "own key", name))
    for key, status, chan in tries:
        data = parse_data(crypt(key, h["from"], h["id"], body))
        if data is None:
            continue
        out["status"] = status
        out["channel_name"] = chan
        out["data"] = data
        pn = data["portnum"]
        out["portnum"] = pn
        out["port"] = PORT_LABELS.get(pn) or PORTNUMS.get(pn, f"port {pn}")
        fields, desc = describe_payload(pn, data["payload"])
        out.update(fields)
        out["details"] = desc
        return out
    if h["channel"] == 0 and not tries:
        out["status"] = "encrypted (direct message)"
    out["details"] = f"{len(body)} bytes encrypted"
    return out


# --------------------------------------------------------------------------
# Building packets (tests and the app's simulator)
# --------------------------------------------------------------------------
def encode_data(portnum: int, payload: bytes, **kw) -> bytes:
    return pb_encode([(1, "varint", portnum), (2, "bytes", payload),
                      (3, "varint", 1 if kw.get("want_response") else None),
                      (4, "fixed32", kw.get("dest")), (5, "fixed32", kw.get("source")),
                      (6, "fixed32", kw.get("request_id")), (7, "fixed32", kw.get("reply_id")),
                      (9, "varint", kw.get("bitfield"))])


def encode_position(lat: float, lon: float, alt: int | None = None, t: int | None = None,
                    sats: int | None = None, precision_bits: int | None = None) -> bytes:
    return pb_encode([(1, "sfixed32", int(round(lat * 1e7))), (2, "sfixed32", int(round(lon * 1e7))),
                      (3, "varint", alt), (4, "fixed32", t), (19, "varint", sats),
                      (23, "varint", precision_bits)])


def encode_user(uid: str, long_name: str, short_name: str, hw_model: int = 0, role: int | None = None) -> bytes:
    return pb_encode([(1, "string", uid), (2, "string", long_name), (3, "string", short_name),
                      (5, "varint", hw_model or None), (7, "varint", role)])


def encode_device_telemetry(battery: int, voltage: float, channel_util: float, air_util_tx: float,
                            uptime: int, t: int | None = None) -> bytes:
    dm = pb_encode([(1, "varint", battery), (2, "float", voltage), (3, "float", channel_util),
                    (4, "float", air_util_tx), (5, "varint", uptime)])
    return pb_encode([(1, "fixed32", t), (2, "bytes", dm)])


def build_packet(sender: int, dest: int, packet_id: int, portnum: int, payload: bytes,
                 key: bytes = DEFAULT_KEY, channel_name: str = "LongFast", hop_limit: int = 3,
                 hop_start: int = 3, want_ack: bool = False, next_hop: int = 0, relay_node: int = 0,
                 **data_kw) -> bytes:
    """Header + AES-CTR encrypted Data, as a node puts it on the air."""
    flags = (hop_limit & 7) | (0x08 if want_ack else 0) | ((hop_start & 7) << 5)
    hdr = struct.pack("<IIIBBBB", dest, sender, packet_id, flags, channel_hash(channel_name, key),
                      next_hop & 0xFF, (relay_node or sender) & 0xFF)
    return hdr + crypt(key, sender, packet_id, encode_data(portnum, payload, **data_kw))


# --------------------------------------------------------------------------
# Other LoRa traffic
# --------------------------------------------------------------------------
LORAWAN_MTYPES = {0: "Join request", 1: "Join accept", 2: "Unconfirmed data up", 3: "Unconfirmed data down",
                  4: "Confirmed data up", 5: "Confirmed data down", 6: "Rejoin request", 7: "Proprietary"}


def parse_lorawan(p: bytes) -> dict | None:
    """Clear-text LoRaWAN 1.0/1.1 MAC header fields (payloads stay encrypted)."""
    p = bytes(p)
    if len(p) < 5:
        return None
    mtype, major = p[0] >> 5, p[0] & 3
    if major != 0:
        return None
    out = {"mtype": LORAWAN_MTYPES[mtype], "mtype_num": mtype, "mic": p[-4:].hex()}
    if mtype == 0 and len(p) == 23:
        out.update(join_eui=p[1:9][::-1].hex(), dev_eui=p[9:17][::-1].hex(),
                   dev_nonce=int.from_bytes(p[17:19], "little"))
        out["details"] = f"Join request · DevEUI {out['dev_eui']} · JoinEUI {out['join_eui']}"
    elif mtype == 1 and len(p) in (17, 33):
        out["details"] = "Join accept (encrypted)"
    elif mtype in (2, 3, 4, 5) and len(p) >= 12:
        fctrl = p[5]
        fopts = fctrl & 0x0F
        if 8 + fopts + 4 > len(p):
            return None
        rest = p[8 + fopts:-4]
        out.update(dev_addr=p[1:5][::-1].hex().upper(), fcnt=int.from_bytes(p[6:8], "little"),
                   adr=bool(fctrl & 0x80), ack=bool(fctrl & 0x20), fopts_len=fopts,
                   fport=rest[0] if rest else None, frm_len=max(0, len(rest) - 1))
        s = f"{out['mtype']} · DevAddr {out['dev_addr']} · FCnt {out['fcnt']}"
        if out["fport"] is not None:
            s += f" · FPort {out['fport']} · {out['frm_len']} B payload (encrypted)"
        if out["ack"]:
            s += " · ACK"
        out["details"] = s
    elif mtype == 7:
        out["details"] = f"Proprietary, {len(p)} bytes"
    else:
        return None
    return out


# --------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------
class MeshTracker:
    """Everything the LoRa tab shows.  handle() runs on the GUI thread (or any);
    readers take `lock` or use snapshot()/positions()."""

    MAX_MESSAGES = 500
    MAX_PACKETS = 3000
    DUP_WINDOW_S = 600.0

    def __init__(self):
        self.lock = threading.RLock()
        self.user_keys: list[tuple[bytes, str | None]] = []
        self.clear()

    def clear(self):
        with self.lock:
            self.nodes: dict[int, dict] = {}
            self.messages = collections.deque(maxlen=self.MAX_MESSAGES)
            self.packets = collections.deque(maxlen=self.MAX_PACKETS)
            self.counts = collections.Counter()
            self._seen: dict[tuple[int, int], float] = {}
            self._seq = 0
            self.version = 0

    def set_user_key(self, key_b64: str | None, channel_name: str | None = None) -> None:
        """The user's own channel key (base64); '' or None removes it.  Raises ValueError."""
        with self.lock:
            if not key_b64:
                self.user_keys = []
                return
            self.user_keys = [(parse_key(key_b64), channel_name or None)]

    # ---- input ---------------------------------------------------------------
    def handle(self, frame: dict) -> dict:
        """One frame from LoraReceiver.take_frames() -> its packet-log entry."""
        now = frame.get("time") or time.time()
        payload = bytes(frame.get("payload", b""))
        e = {"time": now, "freq": frame.get("freq"), "sf": frame.get("sf"), "bw": frame.get("bw"),
             "label": frame.get("label", ""), "snr": frame.get("snr_db"), "rssi": frame.get("rssi_dbfs"),
             "crc_ok": frame.get("crc_ok"), "length": len(payload), "sync_word": frame.get("sync_word"),
             "from": "", "to": "", "type": "", "details": "", "status": "", "duplicate": False}
        with self.lock:
            self.counts["frames"] += 1
            if frame.get("crc_ok") is False:
                self.counts["crc_errors"] += 1
                e.update(type="LoRa", status="CRC error", details=payload[:24].hex(" "))
                return self._log(e)
            sw = frame.get("sync_word")
            if sw == SYNC_WORD and len(payload) >= HEADER_LEN:
                p = decode_packet(payload, self.user_keys)
                if p is not None:
                    self._mesh(p, frame, e, now)
                    return self._log(e)
            lw = parse_lorawan(payload) if sw == 0x34 else None
            if lw:
                self.counts["lorawan"] += 1
                e.update(type="LoRaWAN", status="payload encrypted", details=lw["details"],
                         **{"from": lw.get("dev_addr") or lw.get("dev_eui", "")})
            else:
                self.counts["other"] += 1
                e.update(type="LoRa", status="raw",
                         details=f"sync 0x{sw:02X}, {len(payload)} B: " + payload[:32].hex(" ")
                         if sw is not None else payload[:32].hex(" "))
            return self._log(e)

    def _log(self, e: dict) -> dict:
        self._seq += 1
        e["seq"] = self._seq
        self.packets.append(e)
        self.version += 1
        return e

    def _mesh(self, p: dict, frame: dict, e: dict, now: float) -> None:
        self.counts["meshtastic"] += 1
        key = (p["from"], p["id"])
        dup = key in self._seen and now - self._seen[key] < self.DUP_WINDOW_S
        self._seen[key] = now
        if len(self._seen) > 5000:
            cut = now - self.DUP_WINDOW_S
            self._seen = {k: t for k, t in self._seen.items() if t >= cut}
        e.update(**{"from": self._name(p["from"]), "to": "all" if p["to"] == BROADCAST else self._name(p["to"])},
                 type=p.get("port") or "Meshtastic", details=p.get("details", ""), status=p["status"],
                 duplicate=dup, hops=p.get("hops_away"), from_id=p["from_id"], packet_id=p["id"])
        if dup:
            e["status"] += ", repeat"
        if p["status"] in ("public", "own key"):
            self.counts["decrypted"] += 1
        else:
            self.counts["encrypted"] += 1
        n = self._node(p["from"], now)
        n["packets"] += 1
        n["label"] = frame.get("label", n.get("label"))
        hops = p.get("hops_away")
        if hops is not None and (n.get("hops_away") is None or hops <= n["hops_away"] or not dup):
            n["hops_away"] = hops
        if hops == 0 or hops is None:
            n["snr"] = frame.get("snr_db")
            n["rssi"] = frame.get("rssi_dbfs")
        if "user" in p:
            u = p["user"]
            for k in ("long_name", "short_name", "hw_model", "role"):
                if u.get(k):
                    n[k] = u[k]
            e["from"] = self._name(p["from"])
        if "position" in p:
            pos = p["position"]
            if "lat" in pos and "lon" in pos and (pos["lat"] or pos["lon"]) \
                    and abs(pos["lat"]) <= 90 and abs(pos["lon"]) <= 180:
                n.update(lat=pos["lat"], lon=pos["lon"], alt=pos.get("alt"), pos_time=now)
                if "sats" in pos:
                    n["sats"] = pos["sats"]
        if "telemetry" in p:
            for k, v in p["telemetry"].items():
                if k in ("battery", "voltage", "channel_util", "air_util_tx", "uptime", "temperature",
                         "humidity", "pressure"):
                    n[k] = v
        if "neighbors" in p:
            n["neighbors"] = p["neighbors"]["neighbors"]
        if p.get("portnum") == 1 and not dup:
            self.messages.append({"seq": self._seq + 1, "time": now, "from": self._name(p["from"]),
                                  "from_id": p["from_id"], "to": e["to"], "text": p.get("text", ""),
                                  "channel": p.get("channel_name") or "", "label": frame.get("label", ""),
                                  "snr": frame.get("snr_db"), "hops": hops, "id": p["id"]})
            self.counts["messages"] += 1

    def _node(self, num: int, now: float) -> dict:
        n = self.nodes.get(num)
        if n is None:
            n = {"num": num, "id": node_id(num), "long_name": "", "short_name": "", "hw_model": "",
                 "role": "", "first_heard": now, "last_heard": now, "snr": None, "rssi": None,
                 "hops_away": None, "lat": None, "lon": None, "alt": None, "pos_time": None,
                 "battery": None, "voltage": None, "channel_util": None, "air_util_tx": None,
                 "temperature": None, "humidity": None, "pressure": None, "packets": 0}
            self.nodes[num] = n
        n["last_heard"] = max(n["last_heard"], now)
        return n

    def _name(self, num: int) -> str:
        n = self.nodes.get(num)
        if n and n.get("long_name"):
            return n["long_name"]
        if n and n.get("short_name"):
            return n["short_name"]
        return node_id(num)

    # ---- output ----------------------------------------------------------------
    def snapshot(self) -> dict:
        with self.lock:
            nodes = sorted((dict(n) for n in self.nodes.values()), key=lambda n: -n["last_heard"])
            return {"nodes": nodes, "messages": [dict(m) for m in self.messages],
                    "packets": [dict(p) for p in self.packets], "counts": dict(self.counts),
                    "version": self.version}

    def positions(self) -> list[dict]:
        with self.lock:
            return [{"id": n["id"], "name": n["long_name"] or n["short_name"] or n["id"],
                     "lat": n["lat"], "lon": n["lon"], "alt": n["alt"], "last_heard": n["last_heard"],
                     "snr": n["snr"]}
                    for n in self.nodes.values() if n["lat"] is not None and n["lon"] is not None]
