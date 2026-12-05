"""qwen4_split_gguf.py - bridge Strata's qwen4exp engine layout to Unsloth's Qwen4-35B-A3B UD-Q4_K_XL GGUF.

Strata's engine (geometry header q4_lite) reads the qwen4exp dense/GDN tensors under DECOMPOSED names:
  attn_qkv.weight + attn_gate.weight          (the file fuses them: attn_qkv_gate.weight [N, conv+value])
  ssm_beta.weight + ssm_alpha.weight          (the file fuses: ssm_beta_alpha.weight [N, 2*v_heads])
  hc_attn_down.weight + hc_attn_inject.weight (the file fuses: hc_attn_down_inject.weight [hc_dim, hc_lr+hc])
  hc_ffn_down.weight  + hc_ffn_inject.weight  (the file fuses: hc_ffn_down_inject.weight  [hc_dim, hc_lr+hc])
All four fusions are along the output dim (ne1), and every fused part is Q8_0 here, so each split is a contiguous
row range (row = one ne1 index, ne0 contiguous).  Splitting keeps ne0 and the quant type; iq_pack's --compat-bf16
then converts the pieces the engine reads as BF16 (hc_*_down/inject, ssm_alpha/beta) to BF16, because those names
are in its FORM_OF table and the fused names were not.

It also drops the in-file MTP block (blk.40), which this engine revision models as a separate draft (mtp/rt), and
rewrites block_count 41 -> 40 so read_geometry (qwen4exp: n_layers = block_count) yields the q4_lite layer count.

Shard 1 (the header shard, all 40 layers + blk.40) is rewritten; shard 2 (the PLE table alone) is copied unchanged.
"""
from __future__ import annotations
import argparse
import os
import struct
import sys

# q4_lite compiled geometry (include/strata/core/geometries/q4_lite.hpp)
N_EMBD = 2048
SSM_STATE = 128
SSM_K_HEADS = 16
SSM_V_HEADS = 32
SSM_CONV_CHANNELS = 2 * SSM_STATE * SSM_K_HEADS + SSM_STATE * SSM_V_HEADS   # 8192
SSM_VALUE_DIM = SSM_STATE * SSM_V_HEADS                                     # 4096
HC = 4
HC_LR = 256
HC_DIM = HC * N_EMBD                                                        # 8192

GGUF_MAGIC = 0x46554747
GGML_TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL", 30: "BF16"}
BLOCK = {  # (block elements, bytes per block)
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ4_NL": (32, 18),
}
GGUF_META = {0: ("u8", 1), 1: ("i8", 1), 2: ("u16", 2), 3: ("i16", 2), 4: ("u32", 4), 5: ("i32", 4),
             6: ("f32", 4), 7: ("bool", 1), 8: ("string", None), 9: ("array", None), 10: ("u64", 8),
             11: ("i64", 8), 12: ("f64", 8)}


def nbytes(type_name: str, shape: list[int]) -> int:
    be, bb = BLOCK[type_name]
    elems = 1
    for d in shape:
        elems *= d
    if elems % be:
        raise SystemExit(f"{type_name} tensor of {elems} elements is not a whole number of {be}-element blocks")
    return elems // be * bb


class Header:
    """Raw GGUF header of one shard: magic/version/counts, the KV byte span (patched in place), and tensor infos."""

    def __init__(self, path: str):
        self.path = path
        self.kvs_patch: dict[str, tuple[int, int]] = {}   # key -> (abs_offset_of_value, nbytes) within file
        self.kvs_trim: dict[str, tuple[int, int, int]] = {}  # key -> (abs_offset_of_array_header, elem_bytes, count)
        with open(path, "rb") as f:
            self.raw_prefix = f.read(24)
            magic, = struct.unpack("<I", self.raw_prefix[:4])
            if magic != GGUF_MAGIC:
                raise SystemExit(f"{path}: not a GGUF")
            self.version, self.n_tensors, self.n_kv = struct.unpack("<IQQ", self.raw_prefix[4:24])
            # walk KVs to find their end and the two values we patch, keeping the raw KV bytes for a verbatim copy
            pos = 24
            self.kv_start = 24
            align = 32
            for _ in range(self.n_kv):
                klen, = struct.unpack("<Q", f.read(8)); pos += 8
                key = f.read(klen).decode("utf-8"); pos += klen
                vtype, = struct.unpack("<I", f.read(4)); pos += 4
                name, _ = GGUF_META[vtype]
                vpos = pos
                if name == "string":
                    slen, = struct.unpack("<Q", f.read(8)); pos += 8; f.read(slen); pos += slen
                elif name == "array":
                    et, cnt = struct.unpack("<IQ", f.read(12)); pos += 12
                    ename, esize = GGUF_META[et]
                    if ename == "string":
                        for _ in range(cnt):
                            slen, = struct.unpack("<Q", f.read(8)); pos += 8; f.read(slen); pos += slen
                    else:
                        nb = cnt * esize; f.read(nb); pos += nb
                else:
                    _, esize = GGUF_META[vtype]
                    f.read(esize); pos += esize
                if key in ("qwen4exp.block_count", "qwen4exp.nextn_predict_layers"):
                    self.kvs_patch[key] = (vpos, esize)
                if key == "general.alignment":
                    f.seek(vpos); align = struct.unpack("<I", f.read(4))[0]; f.seek(pos)
                if name == "array" and key in ("qwen4exp.attention.compress_ratios",
                                               "qwen4exp.attention.recurrent_layers"):
                    esize_arr = GGUF_META[et][1]
                    if esize_arr is not None and cnt > 40:
                        self.kvs_trim[key] = (vpos, esize_arr, cnt)
            self.kv_end = pos
            # tensor infos
            self.tensors = []
            for _ in range(self.n_tensors):
                nlen, = struct.unpack("<Q", f.read(8))
                name = f.read(nlen).decode("utf-8")
                ndim, = struct.unpack("<I", f.read(4))
                shape = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
                type_id, offset = struct.unpack("<IQ", f.read(12))
                self.tensors.append({"name": name, "shape": shape, "type_id": type_id,
                                     "type": GGML_TYPES.get(type_id, f"type{type_id}"), "offset": offset})
            self.ti_end = f.tell()
            self.alignment = align
            self.data_start = (self.ti_end + align - 1) // align * align
            # raw KV bytes for a byte-exact copy, with the two patches applied
            f.seek(self.kv_start)
            kv = bytearray(f.read(self.kv_end - self.kv_start))
            self._apply_patch(kv, "qwen4exp.block_count", 40)
            self._apply_patch(kv, "qwen4exp.nextn_predict_layers", 0)
            # the source file writes one array entry per block, its 41st being the in-file MTP block we drop:
            # trim both per-layer arrays to the 40 real layers (the engine compares their length with block_count)
            for key in sorted(self.kvs_trim, key=lambda k: self.kvs_trim[k][0], reverse=True):
                vpos, esz, cnt = self.kvs_trim[key]
                rel = vpos - self.kv_start
                kv[rel + 4:rel + 12] = struct.pack("<Q", 40)
                del kv[rel + 12 + 40 * esz: rel + 12 + cnt * esz]
            self.kv_bytes = bytes(kv)

    def _apply_patch(self, kv: bytearray, key: str, value: int):
        if key not in self.kvs_patch:
            return
        vpos, esize = self.kvs_patch[key]
        rel = vpos - self.kv_start
        fmt = "<I" if esize == 4 else "<Q"
        kv[rel:rel + esize] = struct.pack(fmt, value)


def plan_tensors(h: Header):
    """Build the new tensor list: (name, shape, type, src_offset, src_byte_start, nbytes).  Drops blk.40, splits 4 fusions."""
    out = []
    dropped = split = 0
    for t in h.tensors:
        name, shape, ty, off = t["name"], t["shape"], t["type"], t["offset"]
        total = nbytes(ty, shape)
        if name.startswith("blk.40."):
            dropped += 1
            continue
        row_bytes = nbytes(ty, [shape[0], 1])            # one ne1 index: ne0 contiguous elements
        def emit(new_name, row_lo, row_hi):
            new_shape = [shape[0], row_hi - row_lo]
            out.append({"name": new_name, "shape": new_shape, "type": ty, "type_id": t["type_id"],
                        "src_offset": off, "src_byte_start": row_lo * row_bytes,
                        "nbytes": nbytes(ty, new_shape)})
        if name.endswith(".attn_qkv_gate.weight"):
            assert shape[1] == SSM_CONV_CHANNELS + SSM_VALUE_DIM, name
            base = name[: -len("attn_qkv_gate.weight")]
            emit(base + "attn_qkv.weight", 0, SSM_CONV_CHANNELS)
            emit(base + "attn_gate.weight", SSM_CONV_CHANNELS, SSM_CONV_CHANNELS + SSM_VALUE_DIM)
            split += 1
        elif name.endswith(".ssm_beta_alpha.weight"):
            assert shape[1] == 2 * SSM_V_HEADS, name
            base = name[: -len("ssm_beta_alpha.weight")]
            emit(base + "ssm_beta.weight", 0, SSM_V_HEADS)
            emit(base + "ssm_alpha.weight", SSM_V_HEADS, 2 * SSM_V_HEADS)
            split += 1
        elif name.endswith(".hc_attn_down_inject.weight") or name.endswith(".hc_ffn_down_inject.weight"):
            assert shape[0] == HC_DIM and shape[1] == HC_LR + HC, name
            base = name[: -len("down_inject.weight")]
            emit(base + "down.weight", 0, HC_LR)
            emit(base + "inject.weight", HC_LR, HC_LR + HC)
            split += 1
        else:
            out.append({"name": name, "shape": shape, "type": ty, "type_id": t["type_id"],
                        "src_offset": off, "src_byte_start": 0, "nbytes": total})
    return out, dropped, split


def write_gguf(h: Header, tensors, out_path: str):
    # assign new offsets, aligned
    align = h.alignment
    at = 0
    for t in tensors:
        at = (at + align - 1) // align * align
        t["new_offset"] = at
        at += t["nbytes"]
    data_bytes = at
    # build header bytes
    buf = bytearray()
    buf += struct.pack("<I", GGUF_MAGIC)
    buf += struct.pack("<IQQ", 3, len(tensors), h.n_kv)
    buf += h.kv_bytes
    for t in tensors:
        nb = t["name"].encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(t["shape"]))
        buf += struct.pack(f"<{len(t['shape'])}Q", *t["shape"])
        buf += struct.pack("<IQ", t["type_id"], t["new_offset"])
    pad = (-len(buf)) % align
    buf += b"\x00" * pad
    data_start_new = len(buf)                 # the new header is larger than the original (more, longer names)

    src = open(h.path, "rb")
    dst = open(out_path, "wb")
    try:
        dst.write(buf)
        src.seek(h.data_start)
        # copy tensor data in tensor order (source tensors are contiguous; splits read sub-ranges)
        for t in tensors:
            src_abs = h.data_start + t["src_offset"] + t["src_byte_start"]
            dst_pos = data_start_new + t["new_offset"]
            # data section already positioned; write sequentially to avoid seeks on the huge file
            assert dst.tell() <= dst_pos
            if dst.tell() < dst_pos:                       # alignment gap
                dst.write(b"\x00" * (dst_pos - dst.tell()))
            src.seek(src_abs)
            remaining = t["nbytes"]
            while remaining:
                chunk = src.read(min(remaining, 64 << 20))
                if not chunk:
                    raise SystemExit(f"short read on {t['name']}")
                dst.write(chunk)
                remaining -= len(chunk)
    finally:
        src.close()
        dst.close()
    return len(buf), data_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="shard 1 of the source model")
    ap.add_argument("--out", required=True, help="output directory for the rewritten shard 1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    h = Header(args.gguf)
    tensors, dropped, split = plan_tensors(h)
    print(f"source: {h.n_tensors} tensors, data_start {h.data_start:,}, alignment {h.alignment}")
    print(f"plan: drop {dropped} (blk.40 MTP), split {split} fused groups -> {len(tensors)} tensors")
    for t in tensors:
        if t["name"].endswith((".attn_qkv.weight", ".attn_gate.weight", ".ssm_beta.weight", ".ssm_alpha.weight",
                               ".hc_attn_down.weight", ".hc_attn_inject.weight", ".hc_ffn_down.weight",
                               ".hc_ffn_inject.weight")) and t["name"].startswith(("blk.0.", "blk.3.")):
            print(f"   {t['name']:40s} {t['type']:6s} {t['shape']} from off {t['src_offset']}+{t['src_byte_start']}")
    if args.dry_run:
        return 0
    os.makedirs(args.out, exist_ok=True)
    out1 = os.path.join(args.out, os.path.basename(args.gguf))
    hdr, data = write_gguf(h, tensors, out1)
    print(f"wrote {out1}  header {hdr:,}  data {data:,}  total {os.path.getsize(out1):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
