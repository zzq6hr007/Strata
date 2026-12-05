"""qwen4_mtp_rt.py - build a Strata MTP drafter runtime dir from Unsloth Qwen4-35B-A3B's in-file MTP block (blk.40).

Strata's MtpDrafter reads an rt/ dir with dense.txt/dense.bin/experts.txt/experts.bin (+ optional draft_vocab.bin).
tools/mtp_rt.py does this for the Flash-Next checkpoint, but Qwen4's GGUF fuses several tensors the engine wants apart.
This script reads blk.40 straight from the original (un-rewritten) shard 1 and emits:

  dense.bin/dense.txt:
    blk.40.attn_q/k/v/output        -> self_attn.q/k/v/o_proj        Q8_0
    blk.40.nextn.eh_proj [4096,2048] -> fc_embedding + fc_hidden     Q8_0 (split along ne0 at Q5_K block boundaries;
                                        order --order eh (default) | he decides which half is the embedding map)
    blk.40.ffn_gate_shexp/up/down    -> mlp.shared_expert.{gate,up,down}_proj  Q8_0
    blk.40.ffn_gate_inp              -> mlp.gate.weight               BF16
    blk.40.ffn_gate_inp_shexp        -> mlp.shared_expert_gate.weight BF16
    blk.40.hc_attn_down_inject [8192,260] -> attn_hyper_connection.input_mix_weight_down (rows 0..255) +
                                            block_inject_weight (rows 256..259)   BF16
    blk.40.hc_attn_up   -> attn_hyper_connection.input_mix_weight_up   BF16
    blk.40.hc_ffn_*     -> mlp_hyper_connection.*                      (same split) BF16
    blk.40.nextn.hc_head_down/up -> hyper_connection_mixer.input_mix_weight_down/up  BF16 (no inject)
    blk.40.nextn.enorm -> pre_fc_norm_embedding   F32 (raw, no Gemma +1: Qwen4 norms are standard RMSNorm)
    blk.40.nextn.hnorm -> pre_fc_norm_hidden      F32
    blk.40.attn_q_norm/k_norm -> self_attn.q/k_norm   F32
    blk.40.*_norm        -> *.hc_norm             F32
    (indexer.* is skipped: the drafter's attention is dense and reads no indexer state)

  experts.bin/experts.txt: the 256 routed experts as raw Q5_K blocks in NativeExpertLayout order
                           ([gate rows | up rows | down rows] per expert), format native, gu_type 13, d_type 13
                           -> 2162688 B per expert (matches iq_row_bytes(13,2048)=1408 and (13,512)=352).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np

SRC_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_TOOLS))
from gguf_reader import GGUFFile  # noqa: E402
import strata_quants as SQ  # noqa: E402

QK_Q5K = 256
Q5K_BYTES = 176


def read_raw(fh, g, t) -> bytes:
    n = t.expected_bytes()
    if n is None:
        raise SystemExit(f"{t.name}: unknown byte count for {t.type_name}")
    fh.seek(g.data_start + t.offset)
    b = fh.read(n)
    if len(b) != n:
        raise SystemExit(f"{t.name}: short read ({len(b)} of {n})")
    return b


def deq(raw: bytes, rows: int, elems: int, qtype: str) -> np.ndarray:
    bs = SQ.BLOCK[qtype][0]
    tb = SQ.BLOCK[qtype][1]
    assert elems % bs == 0, (elems, qtype)
    arr = np.frombuffer(raw, np.uint8).reshape(rows, elems // bs * tb)
    return SQ.dequantize(arr, qtype)


def q8bits(x: np.ndarray) -> bytes:
    return SQ.quantize(np.ascontiguousarray(x, dtype=np.float32), "Q8_0").tobytes()


def bf16bits(x: np.ndarray) -> bytes:
    return SQ.quantize(np.ascontiguousarray(x, dtype=np.float32), "BF16").tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="original shard 1 (with blk.40)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", choices=("eh", "he"), default="eh",
                    help="eh_proj's two input halves: 'eh' = embedding first then hidden (DeepSeek order, default)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    g = GGUFFile(Path(a.gguf))
    T = {t.name: t for t in g.tensors}
    need = [
        "blk.40.attn_q.weight", "blk.40.attn_k.weight", "blk.40.attn_v.weight", "blk.40.attn_output.weight",
        "blk.40.attn_q_norm.weight", "blk.40.attn_k_norm.weight",
        "blk.40.nextn.eh_proj.weight", "blk.40.nextn.enorm.weight", "blk.40.nextn.hnorm.weight",
        "blk.40.ffn_gate_inp.weight", "blk.40.ffn_gate_inp_shexp.weight",
        "blk.40.ffn_gate_shexp.weight", "blk.40.ffn_up_shexp.weight", "blk.40.ffn_down_shexp.weight",
        "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_norm.weight", "blk.40.hc_attn_up.weight",
        "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_norm.weight", "blk.40.hc_ffn_up.weight",
        "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_norm.weight", "blk.40.nextn.hc_head_up.weight",
        "blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight",
    ]
    missing = [n for n in need if n not in T]
    if missing:
        raise SystemExit("missing tensors: " + ", ".join(missing))
    for n in need:
        want = "Q5_K"
        if n.endswith("_exps.weight"):
            continue
        if n.endswith(("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "_norm.weight",
                       "nextn.enorm.weight", "nextn.hnorm.weight")):
            want = "F32"
        if T[n].type_name != want:
            raise SystemExit(f"{n}: unexpected type {T[n].type_name} (want {want})")

    out = Path(a.out)
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)

    # ---- experts: raw Q5_K blocks, [gate | up | down] per expert
    N, FF, NE = 2048, 512, 256
    assert T["blk.40.ffn_gate_exps.weight"].shape == [N, FF, NE]
    assert T["blk.40.ffn_up_exps.weight"].shape == [N, FF, NE]
    assert T["blk.40.ffn_down_exps.weight"].shape == [FF, N, NE]
    gate_row = N // QK_Q5K * Q5K_BYTES            # 1408
    down_row = FF // QK_Q5K * Q5K_BYTES           # 352
    per_exp = FF * gate_row + FF * gate_row + N * down_row   # 2162688
    blob_bytes = per_exp
    exp_total = NE * blob_bytes
    print(f"experts: {NE} x {blob_bytes:,} B = {exp_total:,} B (gu_type 13 Q5_K / d_type 13 Q5_K)")

    # ---- plan dense tensors: (name, kind, rows, cols, producer)
    lines = []
    dense_off = 0
    dense_parts: list[bytes] = []

    def emit(name: str, kind: str, rows: int, cols: int, raw: bytes):
        nonlocal dense_off
        if kind == "f32":
            assert len(raw) == rows * cols * 4, (name, len(raw), rows * cols * 4)
        elif kind == "bf16":
            assert len(raw) == rows * cols * 2, (name, len(raw), rows * cols * 2)
        else:
            assert len(raw) == rows * (cols // 32 * 34), (name, len(raw))
        pad = (-dense_off) % 256
        if pad:
            dense_parts.append(b"\0" * pad)
            dense_off += pad
        dense_parts.append(raw)
        lines.append(f"{name} {kind} {rows} {cols} {dense_off} {len(raw)}")
        dense_off += len(raw)

    with open(a.gguf, "rb") as fh:
        def q5k(name, rows):
            t = T[name]
            assert t.shape[1] == rows, (name, t.shape)
            return deq(read_raw(fh, g, t), rows, t.shape[0], "Q5_K")

        def f32raw(name):
            return read_raw(fh, g, T[name])

        # q8 projections
        f = q5k("blk.40.attn_q.weight", 8192);        emit("self_attn.q_proj.weight", "q8_0", 8192, 2048, q8bits(f))
        f = q5k("blk.40.attn_k.weight", 512);         emit("self_attn.k_proj.weight", "q8_0", 512, 2048, q8bits(f))
        f = q5k("blk.40.attn_v.weight", 512);         emit("self_attn.v_proj.weight", "q8_0", 512, 2048, q8bits(f))
        f = q5k("blk.40.attn_output.weight", 2048);   emit("self_attn.o_proj.weight", "q8_0", 2048, 4096, q8bits(f))
        f = q5k("blk.40.ffn_gate_shexp.weight", 512); emit("mlp.shared_expert.gate_proj.weight", "q8_0", 512, 2048, q8bits(f))
        f = q5k("blk.40.ffn_up_shexp.weight", 512);   emit("mlp.shared_expert.up_proj.weight", "q8_0", 512, 2048, q8bits(f))
        f = q5k("blk.40.ffn_down_shexp.weight", 2048); emit("mlp.shared_expert.down_proj.weight", "q8_0", 2048, 512, q8bits(f))

        # eh_proj [4096, 2048] -> two [2048, 2048] q8 maps. Half-row = 8 Q5_K blocks = 1408 B.
        eh = T["blk.40.nextn.eh_proj.weight"]
        assert eh.shape == [2 * N, N]
        raw = read_raw(fh, g, eh)
        rows = eh.shape[1]
        half = 8 * Q5K_BYTES
        arr = np.frombuffer(raw, np.uint8).reshape(rows, 2 * half)
        e_half = deq(arr[:, :half].tobytes(), rows, N, "Q5_K")
        h_half = deq(arr[:, half:].tobytes(), rows, N, "Q5_K")
        emb, hid = (e_half, h_half) if a.order == "eh" else (h_half, e_half)
        emit("fc_embedding.weight", "q8_0", 2048, 2048, q8bits(emb))
        emit("fc_hidden.weight", "q8_0", 2048, 2048, q8bits(hid))

        # router / shared gate (F32 -> BF16, standard Qwen4 RMSNorm: raw, no +1)
        gi = T["blk.40.ffn_gate_inp.weight"]   # [2048, 256]
        assert gi.shape == [N, NE]
        fr = np.frombuffer(f32raw("blk.40.ffn_gate_inp.weight"), np.float32).reshape(NE, N)
        emit("mlp.gate.weight", "bf16", NE, N, bf16bits(fr))
        fs = np.frombuffer(f32raw("blk.40.ffn_gate_inp_shexp.weight"), np.float32).reshape(1, N)
        emit("mlp.shared_expert_gate.weight", "bf16", 1, N, bf16bits(fs))

        # hyper-connection down_inject [8192, 260]: rows 0..255 = down, 256..259 = inject
        def hc_down_inject(name, rows_out, prefix):
            t = T[name]
            assert t.shape == [8192, 260]
            f = q5k(name, 260)                     # (260, 8192)
            emit(prefix + ".input_mix_weight_down.weight", "bf16", rows_out, 8192, bf16bits(f[:rows_out]))
            emit(prefix + ".block_inject_weight.weight", "bf16", 4, 8192, bf16bits(f[rows_out:rows_out + 4]))

        hc_down_inject("blk.40.hc_attn_down_inject.weight", 256, "attn_hyper_connection")
        emit("attn_hyper_connection.input_mix_weight_up.weight", "bf16", 8192, 256,
             bf16bits(q5k("blk.40.hc_attn_up.weight", 8192)))
        emit("attn_hyper_connection.hc_norm.weight", "f32", 1, 8192, f32raw("blk.40.hc_attn_norm.weight"))

        hc_down_inject("blk.40.hc_ffn_down_inject.weight", 256, "mlp_hyper_connection")
        emit("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", 8192, 256,
             bf16bits(q5k("blk.40.hc_ffn_up.weight", 8192)))
        emit("mlp_hyper_connection.hc_norm.weight", "f32", 1, 8192, f32raw("blk.40.hc_ffn_norm.weight"))

        # mixer (hc_head_*): down [8192,256], up [256,8192], no inject
        emit("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", 256, 8192,
             bf16bits(q5k("blk.40.nextn.hc_head_down.weight", 256)))
        emit("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", 8192, 256,
             bf16bits(q5k("blk.40.nextn.hc_head_up.weight", 8192)))
        emit("hyper_connection_mixer.hc_norm.weight", "f32", 1, 8192, f32raw("blk.40.nextn.hc_head_norm.weight"))

        # norms (F32 raw)
        emit("pre_fc_norm_embedding.weight", "f32", 1, N, f32raw("blk.40.nextn.enorm.weight"))
        emit("pre_fc_norm_hidden.weight", "f32", 1, 8192, f32raw("blk.40.nextn.hnorm.weight"))
        emit("self_attn.q_norm.weight", "f32", 1, 256, f32raw("blk.40.attn_q_norm.weight"))
        emit("self_attn.k_norm.weight", "f32", 1, 256, f32raw("blk.40.attn_k_norm.weight"))

    print(f"dense.bin {dense_off:,} B, {len(lines)} tensors")
    for l in lines:
        print("  " + l)

    if a.dry_run:
        return 0
    (out / "dense.bin").write_bytes(b"".join(dense_parts))
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- experts.bin: 3 seeks + 3 reads per expert
    gate_t, up_t, dn_t = (T[k] for k in ("blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight",
                                         "blk.40.ffn_down_exps.weight"))
    gate_base = g.data_start + gate_t.offset
    up_base = g.data_start + up_t.offset
    dn_base = g.data_start + dn_t.offset
    g_bytes = gate_row * FF      # 720896
    d_bytes = down_row * N       # 720896
    with open(a.gguf, "rb") as fh, open(out / "experts.bin", "wb") as fo:
        for e in range(NE):
            for base, n in ((gate_base, g_bytes), (up_base, g_bytes), (dn_base, d_bytes)):
                fh.seek(base + e * n)
                b = fh.read(n)
                if len(b) != n:
                    raise SystemExit(f"expert {e}: short read")
                fo.write(b)
    (out / "experts.txt").write_text(
        "format native\n"
        "gu_type 13\n"
        "d_type 13\n"
        f"n_expert {NE}\n"
        f"n_embd {N}\n"
        f"n_ff {FF}\n"
        f"blob_bytes {blob_bytes}\n", encoding="utf-8")
    print(f"wrote {out}: experts.bin {exp_total:,} B, dense.bin {dense_off:,} B, order={a.order}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
