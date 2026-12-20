#!/usr/bin/env python3
"""Pack adopted CPU weights and their runtime policy into one .zensr v2 file.

Standard library only. Uses canonical XXH3-128 (little-endian 16-byte digests)
matching `zenhash::xxh3_128(..).to_le_bytes()`. Built-in calibration belongs
exclusively to the exact canon4 f16 bytes. Other weights use --policy manual
and explicit runtime routing.
"""
import argparse
import json
import math
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "crates/zensr/src"
FORMAT_VERSION = 2
HEADER = 48
CURVES = ("G420", "GRAPHIC420", "PHOTO420", "G444", "GRAPHIC444", "PHOTO444",
          "DIST420", "GRAPHIC_DIST420", "PHOTO_DIST420", "DIST444", "GRAPHIC_DIST444",
          "PHOTO_DIST444", "AQ_OFF_DELTA_420", "AQ_OFF_DELTA_444")
GATES = ("GATE_IJG_420", "GATE_IJG_444", "GATE_MOZJPEG_420", "GATE_MOZJPEG_444",
         "GATE_DISTANCE_420", "GATE_DISTANCE_444")
LIMIT = 64 * 1024 * 1024

# ---------------------------------------------------------------------------
# Pure-stdlib canonical XXH3-128 (seed 0, default secret), returning 16 bytes LE
# matching `zenhash::xxh3_128(data).to_le_bytes()`.

_M32 = 0xFFFF_FFFF
_M64 = 0xFFFF_FFFF_FFFF_FFFF
_PRIME32_1 = 0x9E37_79B1
_PRIME32_2 = 0x85EB_CA77
_PRIME32_3 = 0xC2B2_AE3D
_PRIME64_1 = 0x9E37_79B1_85EB_CA87
_PRIME64_2 = 0xC2B2_AE3D_27D4_EB4F
_PRIME64_3 = 0x1656_67B1_9E37_79F9
_PRIME64_4 = 0x85EB_CA77_C2B2_AE63
_PRIME64_5 = 0x27D4_EB2F_1656_67C5
_PRIME_MX1 = 0x1656_6791_9E37_79F9
_PRIME_MX2 = 0x9FB2_1C65_1E98_DF25

_DEFAULT_SECRET = bytes([
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
])


def _r32(buf, off):
    return struct.unpack_from("<I", buf, off)[0]


def _r64(buf, off):
    return struct.unpack_from("<Q", buf, off)[0]


def _bswap32(v):
    return int.from_bytes((v & _M32).to_bytes(4, "little"), "big")


def _bswap64(v):
    return int.from_bytes((v & _M64).to_bytes(8, "little"), "big")


def _mul128_fold64(a, b):
    p = (a & _M64) * (b & _M64)
    return (p & _M64) ^ ((p >> 64) & _M64)


def _avalanche(h):
    h = (h ^ (h >> 37)) & _M64
    h = (h * _PRIME_MX1) & _M64
    return (h ^ (h >> 32)) & _M64


def _xxh64_avalanche(h):
    h = (h ^ (h >> 33)) & _M64
    h = (h * _PRIME64_2) & _M64
    h = (h ^ (h >> 29)) & _M64
    h = (h * _PRIME64_3) & _M64
    return (h ^ (h >> 32)) & _M64


def _mix16(buf, i, secret, s):
    return _mul128_fold64(_r64(buf, i) ^ _r64(secret, s), _r64(buf, i + 8) ^ _r64(secret, s + 8))


def _mix32b(acc_lo, acc_hi, buf, i1, i2, secret, s):
    lo = (acc_lo + _mix16(buf, i1, secret, s)) & _M64
    lo ^= (_r64(buf, i2) + _r64(buf, i2 + 8)) & _M64
    hi = (acc_hi + _mix16(buf, i2, secret, s + 16)) & _M64
    hi ^= (_r64(buf, i1) + _r64(buf, i1 + 8)) & _M64
    return lo, hi


def _finish_mid_128(lo, hi, length):
    out_lo = (lo + hi) & _M64
    out_hi = ((lo * _PRIME64_1) + (hi * _PRIME64_4) + (length * _PRIME64_2)) & _M64
    return _avalanche(out_lo), (-_avalanche(out_hi)) & _M64


def _accumulate_stripe(acc, stripe, key):
    d = struct.unpack_from("<8Q", stripe, 0)
    k = struct.unpack_from("<8Q", key, 0)
    for i in range(8):
        dv = d[i]
        dk = dv ^ k[i]
        acc[i ^ 1] = (acc[i ^ 1] + dv) & _M64
        acc[i] = (acc[i] + ((dk & _M32) * (dk >> 32))) & _M64


def _scramble(acc, key):
    k = struct.unpack_from("<8Q", key, 0)
    for i in range(8):
        v = (acc[i] ^ (acc[i] >> 47)) ^ k[i]
        acc[i] = (v * _PRIME32_1) & _M64


def _merge_accs(acc, secret, s, start):
    res = start & _M64
    for i in range(4):
        res = (res + _mul128_fold64(acc[2 * i] ^ _r64(secret, s + 16 * i),
                                    acc[2 * i + 1] ^ _r64(secret, s + 16 * i + 8))) & _M64
    return _avalanche(res)


def xxh3_128(data: bytes) -> bytes:
    """Return the 16-byte little-endian XXH3-128 digest (seed 0, default secret)."""
    buf = memoryview(data)
    n = len(buf)
    sec = _DEFAULT_SECRET
    if n == 0:
        lo = _xxh64_avalanche(_r64(sec, 64) ^ _r64(sec, 72))
        hi = _xxh64_avalanche(_r64(sec, 80) ^ _r64(sec, 88))
    elif n <= 3:
        c1, c2, c3 = buf[0], buf[n >> 1], buf[n - 1]
        combl = (c1 << 16) | (c2 << 24) | c3 | (n << 8)
        bs = _bswap32(combl)
        combh = ((bs << 13) | (bs >> 19)) & _M32
        bfl = (_r32(sec, 0) ^ _r32(sec, 4)) & _M64
        bfh = (_r32(sec, 8) ^ _r32(sec, 12)) & _M64
        lo = _xxh64_avalanche(combl ^ bfl)
        hi = _xxh64_avalanche(combh ^ bfh)
    elif n <= 8:
        in64 = _r32(buf, 0) + (_r32(buf, n - 4) << 32)
        keyed = in64 ^ (_r64(sec, 16) ^ _r64(sec, 24))
        p = keyed * ((_PRIME64_1 + (n << 2)) & _M64)
        lo, hi = p & _M64, (p >> 64) & _M64
        hi = (hi + ((lo << 1) & _M64)) & _M64
        lo ^= hi >> 3
        lo ^= lo >> 35
        lo = (lo * _PRIME_MX2) & _M64
        lo ^= lo >> 28
        hi = _avalanche(hi)
    elif n <= 16:
        bfl = _r64(sec, 32) ^ _r64(sec, 40)
        bfh = _r64(sec, 48) ^ _r64(sec, 56)
        in_lo = _r64(buf, 0)
        in_hi = _r64(buf, n - 8)
        p = (in_lo ^ in_hi ^ bfl) * _PRIME64_1
        lo = ((p & _M64) + (((n - 1) << 54) & _M64)) & _M64
        in_hi ^= bfh
        hi = (((p >> 64) & _M64) + in_hi + ((in_hi & _M32) * (_PRIME32_2 - 1))) & _M64
        lo ^= _bswap64(hi)
        p2 = lo * _PRIME64_2
        h_lo = p2 & _M64
        h_hi = (((p2 >> 64) & _M64) + (hi * _PRIME64_2)) & _M64
        lo, hi = _avalanche(h_lo), _avalanche(h_hi)
    elif n <= 128:
        lo, hi = (n * _PRIME64_1) & _M64, 0
        if n > 32:
            if n > 64:
                if n > 96:
                    lo, hi = _mix32b(lo, hi, buf, 48, n - 64, sec, 96)
                lo, hi = _mix32b(lo, hi, buf, 32, n - 48, sec, 64)
            lo, hi = _mix32b(lo, hi, buf, 16, n - 32, sec, 32)
        lo, hi = _mix32b(lo, hi, buf, 0, n - 16, sec, 0)
        lo, hi = _finish_mid_128(lo, hi, n)
    elif n <= 240:
        lo, hi = (n * _PRIME64_1) & _M64, 0
        for i in range(4):
            lo, hi = _mix32b(lo, hi, buf, 32 * i, 32 * i + 16, sec, 32 * i)
        lo, hi = _avalanche(lo), _avalanche(hi)
        rounds = n // 32
        for i in range(4, rounds):
            lo, hi = _mix32b(lo, hi, buf, 32 * i, 32 * i + 16, sec, 3 + 32 * (i - 4))
        lo, hi = _mix32b(lo, hi, buf, n - 16, n - 32, sec, 136 - 17 - 16)
        lo, hi = _finish_mid_128(lo, hi, n)
    else:
        acc = [_PRIME32_3, _PRIME64_1, _PRIME64_2, _PRIME64_3,
               _PRIME64_4, _PRIME32_2, _PRIME64_5, _PRIME32_1]
        nb_stripes_per_block = (len(sec) - 64) // 8  # 16
        block_len = 64 * nb_stripes_per_block         # 1024
        nb_blocks = (n - 1) // block_len
        for b in range(nb_blocks):
            base = b * block_len
            for s in range(nb_stripes_per_block):
                _accumulate_stripe(acc, buf[base + s * 64:base + (s + 1) * 64], sec[s * 8:s * 8 + 64])
            _scramble(acc, sec[len(sec) - 64:])
        nb_stripes = ((n - 1) - block_len * nb_blocks) // 64
        base = nb_blocks * block_len
        for s in range(nb_stripes):
            _accumulate_stripe(acc, buf[base + s * 64:base + (s + 1) * 64], sec[s * 8:s * 8 + 64])
        _accumulate_stripe(acc, buf[n - 64:n], sec[len(sec) - 64 - 7:len(sec) - 7])
        lo = _merge_accs(acc, sec, 11, (n * _PRIME64_1) & _M64)
        hi = _merge_accs(acc, sec, len(sec) - 64 - 11, (~((n * _PRIME64_2) & _M64)) & _M64)
    return struct.pack("<QQ", lo, hi)


def xxh3_128_hex(data: bytes) -> str:
    return xxh3_128(data).hex()


# Exact XXH3-128 (little-endian hex) of models/adopted/dejpeg_rt24i_canon4/weights_f16.raw.
CANON4 = "6843094c35d45810b20d42b4ee0c47ed"


def string(value):
    raw = value.encode("utf-8")
    if not raw or len(raw) > 256 or b"\0" in raw:
        raise ValueError("invalid container string")
    return struct.pack("<H", len(raw)) + raw


def constant(source, name):
    match = re.search(r"\bconst " + re.escape(name) + r"\s*:[^=]+=(.*?);", source, re.S)
    if not match:
        raise ValueError(f"missing frozen constant {name}")
    return match[1].strip()


def numbers(source, name):
    return [float(n) for n in re.findall(r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?",
                                       constant(source, name))]


def floats(values, word="f"):
    return struct.pack("<" + word * len(values), *values)


def policy_bytes(mode, metadata, weights):
    data = bytearray(struct.pack("<BII", mode, 1, 0))  # pipeline ABI, automatic tiling
    data += floats([9.5, 0.25])
    data += b"\1"  # texture gate
    data += floats([0.35, 0.10, 0.06, 0.15, 0.35, 0.45, 0.45, 0.5, 1.5, 0.25, 6.0])
    data += xxh3_128(metadata + weights)  # binds interpretation and weights
    if mode == 0:
        return bytes(data)
    if xxh3_128_hex(weights) != CANON4:
        raise ValueError("canon4 calibration requires the exact canon4 f16 weight hash")
    calibration = (SRC / "calibration.rs").read_text()
    data += floats(numbers(calibration, "GRAPHIC_ZERO_AC_THRESHOLD"))
    data += floats([numbers(calibration, name)[0] for name in GATES])
    for name in CURVES:
        values = numbers(calibration, name)
        if len(values) % 2:
            raise ValueError(f"invalid curve {name}")
        data += struct.pack("<H", len(values) // 2) + floats(values)
    if mode == 1:
        feat_src = (SRC / "decoded_router_features.rs").read_text()
        pairs = re.findall(r'\(\s*"([^"\n]+)"\s*,\s*"([^"\n]+)"\s*,?\s*\)', constant(feat_src, "PIXELS"))
        if len(pairs) != 24:
            raise ValueError("invalid router feature schema")
        schema_bytes = "".join(f"{qual}\n" for _, qual in pairs).encode("utf-8")
        data += xxh3_128(schema_bytes)
        heads = (SRC / "decoded_router_candidate.rs").read_text()
        for name, count in (("MEAN", 37), ("SCALE", 37), ("GAIN", 47), ("RISK", 47)):
            values = numbers(heads, name)
            if len(values) != count:
                raise ValueError(f"invalid router {name}")
            data += floats(values, "d")
        data += floats([numbers(heads, name)[0] for name in
                        ("GAIN_BIAS", "RISK_BIAS", "PENALTY", "THRESHOLD")], "d")
        groups = re.findall(r"&\[(.*?)\]", constant(heads, "CATEGORIES"), re.S)
        if len(groups) != 3:
            raise ValueError("invalid router category schema")
        for group in groups:
            values = re.findall(r'"([^"\n]+)"', group)
            data += struct.pack("<B", len(values))
            data += b"".join(string(value) for value in values)
    return bytes(data)


def assemble(metadata, policy, weights):
    prefix = struct.pack("<8sIIQQ", b"ZSRMODEL", FORMAT_VERSION, len(metadata), len(policy), len(weights))
    body = metadata + policy + weights
    if HEADER + len(body) > LIMIT:
        raise ValueError("container exceeds runtime size limit")
    return prefix + xxh3_128(prefix + body) + body


def pack(directory, policy, budget):
    meta = json.loads((directory / "meta.json").read_text())
    arch = {"compact": 1, "span": 2, "span48": 2}[meta["arch"]]
    encoding = 1 if meta.get("f16_goldens", False) else 2
    filename = "weights_f16.raw" if encoding == 1 else "weights.raw"
    weight_path = directory / filename
    if weight_path.stat().st_size > LIMIT:
        raise ValueError("weights exceed runtime size limit")
    weights = weight_path.read_bytes()
    nf, nc, scale = int(meta["nf"]), int(meta["nc"]), int(meta["scale"])
    if scale not in (1, 2, 4) or not 4 <= nf <= 64 or not 0 <= nc <= 128:
        raise ValueError("unsupported model geometry")
    if arch == 1:
        if nf % 4:
            raise ValueError("unsupported Compact channel geometry")
        count = 29 * nf + nc * (9 * nf * nf + 2 * nf) + 27 * nf * scale * scale + 3 * scale * scale
        if len(weights) != count * (2 if encoding == 1 else 4):
            raise ValueError("weight size does not match Compact geometry")
    else:
        if not 4 <= nf <= 64 or nc != 6 or scale not in (2, 4):
            raise ValueError("Span requires 4 <= nf <= 64, nc=6 and scale=2 or 4")
        count = 28*nf + 19*(9*nf*nf+nf) + 4*nf*nf+nf + 27*nf*scale*scale+3*scale*scale
        if len(weights) != count * (2 if encoding == 1 else 4):
            raise ValueError("weight size does not match Span geometry")
    if any(not math.isfinite(v[0]) for v in struct.iter_unpack("<e" if encoding == 1 else "<f", weights)):
        raise ValueError("non-finite model weights")
    mode = {"manual": 0, "canon4": 1, "canon4-coefficients": 2}[policy]
    if mode and (arch, nf, nc, scale, meta["space"], encoding) != (1, 24, 8, 1, "rgb", 1):
        raise ValueError("canon4 policy requires canon4 architecture and colour space")
    metadata = string(directory.name) + struct.pack("<BBBHHBB", arch,
        {"rgb": 0, "ycbcr": 1}[meta["space"]], scale, nf, nc,
        {"realtime": 0, "quality": 1}[budget], encoding)
    return assemble(metadata, policy_bytes(mode, metadata, weights), weights)


def inspect_bytes(data):
    if not HEADER <= len(data) <= LIMIT:
        raise ValueError("invalid container size")
    magic, version, m, p, w = struct.unpack_from("<8sIIQQ", data)
    if magic != b"ZSRMODEL" or version != FORMAT_VERSION or HEADER + m + p + w != len(data) or m > 4096 or p > 65536:
        raise ValueError("invalid container header")
    if xxh3_128(data[:32] + data[HEADER:]) != data[32:HEADER]:
        raise ValueError("container checksum mismatch")
    n, = struct.unpack_from("<H", data, HEADER)
    if not 1 <= n <= 256 or m != 2 + n + 9:
        raise ValueError("invalid model metadata")
    name = data[HEADER+2:HEADER+2+n].decode("utf-8")
    arch, space, scale, nf, nc, budget, encoding = struct.unpack_from("<BBBHHBB", data, HEADER+2+n)
    mode = data[HEADER+m]
    return dict(name=name, format_version=version, bytes=len(data),
                xxh3_128=xxh3_128_hex(data), weights_bytes=w,
                weights_xxh3_128=xxh3_128_hex(data[HEADER+m+p:]),
                policy_bytes=p, policy={0: "manual", 1: "decoded-router", 2: "coefficients"}[mode],
                architecture={1: "compact", 2: "span"}[arch], nf=nf, nc=nc, scale=scale,
                space={0: "rgb", 1: "ycbcr"}[space],
                budget={0: "realtime", 1: "quality"}[budget], encoding={1: "f16", 2: "f32"}[encoding])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("pack")
    create.add_argument("model_dir", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("--policy", required=True, choices=("manual", "canon4", "canon4-coefficients"))
    create.add_argument("--budget", required=True, choices=("realtime", "quality"))
    info = sub.add_parser("inspect", help="inspect header/checksum; runtime performs full validation")
    info.add_argument("model", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        data = pack(args.model_dir, args.policy, args.budget)
        report = inspect_bytes(data)
        with args.output.open("xb") as stream:
            stream.write(data)
    else:
        if args.model.stat().st_size > LIMIT:
            raise ValueError("container exceeds runtime size limit")
        report = inspect_bytes(args.model.read_bytes())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
