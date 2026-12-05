"""mtp_stage_ref.py - CPU reference for the q4_lite MTP drafter, checked against a STRATA_MTP_STAGE_DUMP file.

Parses the stage dump (see MtpDump in engine/src/core/mtp.cpp), loads the drafter's weights from
qwen4-mtp-rt (dense.bin/experts.bin), token_embd/output from the split GGUF, and walks the layer stage by
stage from the inputs outward, printing the relative error of every stage that can be recomputed from
earlier (verified or reference) values.  The first stage that blows up is the bug.

    python mtp_stage_ref.py <dump.bin> [--rt DIR] [--gguf FILE]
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

EPS = 1e-6
N, HC, HC_LR, NH, HD, NKV, K, NFF, NE = 2048, 4, 256, 16, 256, 2, 8, 512, 256
HCN = HC * N
BLOCK = SQ.BLOCK


def deq_bytes(raw: bytes, kind: str, rows: int, cols: int) -> np.ndarray:
    if kind == "f32":
        return np.frombuffer(raw, np.float32).reshape(rows, cols).copy()
    if kind == "bf16":
        u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
        return np.frombuffer(u.tobytes(), np.float32).reshape(rows, cols).copy()
    bs, tb = BLOCK["Q8_0"]
    arr = np.frombuffer(raw, np.uint8).reshape(rows, cols // bs * tb)
    return SQ.dequantize(arr, "Q8_0")


def load_dense(rt: Path) -> dict[str, np.ndarray]:
    blob = (rt / "dense.bin").read_bytes()
    out = {}
    for ln in (rt / "dense.txt").read_text().splitlines():
        name, kind, rows, cols, off, nbytes = ln.split()
        rows, cols, off, nbytes = int(rows), int(cols), int(off), int(nbytes)
        out[name] = deq_bytes(blob[off:off + nbytes], kind, rows, cols)
    return out


def load_dump(path: Path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"strata mtp stage dump v1"
        ln = f.readline().split()
        hdr = {"T": int(ln[2]), "p": int(ln[4]), "a": int(ln[6]), "n": int(ln[8])}
        hdr["tokens"] = [int(x) for x in f.readline().split()[2:]]
        hdr["drafts"] = [int(x) for x in f.readline().split()[2:]]
        hdr["probs"] = [float(x) for x in f.readline().split()[2:]]
        nseg = int(f.readline().split()[1])
        segs = {}
        for _ in range(nseg):
            name, off, nbytes = f.readline().decode().split()
            segs[name] = (int(off), int(nbytes))
        assert f.readline().strip() == b"payload"
        base = f.tell()
    payload = np.memmap(path, dtype=np.uint8, mode="r", offset=base)

    def seg(name: str, dtype=np.float32, shape=None):
        off, nb = segs[name]
        a = np.frombuffer(payload[off:off + nb], dtype=dtype)
        return a.reshape(shape) if shape else a
    return hdr, seg


def rms(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    s = 1.0 / np.sqrt((x.astype(np.float32) ** 2).mean() + EPS)
    return x.astype(np.float32) * s * gamma.astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def rel(a, b, label):
    a = np.asarray(a, np.float32).ravel()
    b = np.asarray(b, np.float32).ravel()
    num = float(np.sqrt(((a - b) ** 2).mean()))
    den = float(np.sqrt((b ** 2).mean())) + 1e-30
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"  {label:14s} relerr {num / den:9.5f}  cos {cos:8.5f}  |ref| {np.sqrt((b**2).mean()):11.5f}  |got| {np.sqrt((a**2).mean()):11.5f}")


def hc_read(R: np.ndarray, W: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """R (HCN,) -> xn (HC,N), lo, gate-projected mixed (N,), inject (HC,), rs (HC,) - fused_gr math."""
    R = R.astype(np.float32)
    rs = 1.0 / np.sqrt((R.reshape(HC, N) ** 2).mean(axis=1) + EPS)
    xn = R.reshape(HC, N) * rs[:, None] * W["norm"].reshape(HC, N)
    xf = xn.reshape(-1)
    lo = silu((W["down"] @ xf) / HC)
    gated = (W["up"] @ lo).reshape(HC, N)
    mixed = (xn * sigmoid(gated)).mean(axis=0)
    inj = W["inject"] @ xf if W["inject"] is not None else None
    return xn, lo, mixed, inj, rs


def gguf_row_bytes(t) -> int:
    bs, tb = BLOCK[t.type_name]
    assert t.shape[0] % bs == 0
    return t.shape[0] // bs * tb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--rt", default=r"C:\Users\XEON\tools\qwen4-mtp-rt")
    ap.add_argument("--gguf", default=r"C:\Users\XEON\tools\qwen4-split\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    a = ap.parse_args()

    hdr, seg = load_dump(Path(a.dump))
    print(f"round T={hdr['T']} p={hdr['p']} a={hdr['a']} n={hdr['n']} tokens={hdr['tokens']} "
          f"drafts={hdr['drafts']} probs={hdr['probs']}")
    T = hdr["T"]
    W = load_dense(Path(a.rt))

    g = GGUFFile(Path(a.gguf))
    G = {t.name: t for t in g.tensors}
    fh = open(a.gguf, "rb")

    def gguf_tensor(name):
        t = G[name]
        n = t.expected_bytes()
        fh.seek(g.data_start + t.offset)
        return t, fh.read(n)

    # ---- 1. embedding of the round's first token (the row the whole front hangs from)
    te = G["token_embd.weight"]
    rowb = gguf_row_bytes(te)
    fh.seek(g.data_start + te.offset + hdr["tokens"][0] * rowb)
    emb_ref = SQ.dequantize(np.frombuffer(fh.read(rowb), np.uint8).reshape(1, -1), te.type_name)[0]
    print("\n[f front: two input branches]")
    rel(seg("emb"), emb_ref, "emb")

    en_ref = rms(emb_ref, W["pre_fc_norm_embedding.weight"][0])
    rel(seg("en"), en_ref, "en")
    e2_ref = W["fc_embedding.weight"] @ en_ref
    rel(seg("e2"), e2_ref, "e2")

    Rin = seg("Rin", shape=(T, HCN))
    hn_ref = np.stack([rms(Rin[t, c * N:(c + 1) * N], W["pre_fc_norm_hidden.weight"][0][c * N:(c + 1) * N])
                       for t in range(T) for c in range(HC)])
    rel(seg("hn"), hn_ref.reshape(-1), "hn")
    h2_ref = hn_ref @ W["fc_hidden.weight"].T
    rel(seg("h2"), h2_ref.reshape(-1), "h2")
    R_attn_ref = (h2_ref.reshape(T, HC, N) + e2_ref.reshape(T, 1, N)).reshape(T, HCN)
    rel(seg("R_attn"), R_attn_ref, "R_attn")

    # attention hc read (row 0: the rest runs on row 0)
    W_attn = {"norm": W["attn_hyper_connection.hc_norm.weight"][0],
              "down": W["attn_hyper_connection.input_mix_weight_down.weight"],
              "up": W["attn_hyper_connection.input_mix_weight_up.weight"],
              "inject": W["attn_hyper_connection.block_inject_weight.weight"]}
    xn_a, lo_a, mixed_a, inj_a, _ = hc_read(R_attn_ref[0], W_attn)
    rel(seg("xn_attn"), xn_a.reshape(-1), "xn_attn")
    rel(seg("mixed_attn"), mixed_a, "mixed_attn")
    rel(seg("inj_attn"), inj_a, "inj_attn")

    # k/v projections off the mixed activation
    kv_ref = W["self_attn.k_proj.weight"] @ mixed_a
    vv_ref = W["self_attn.v_proj.weight"] @ mixed_a
    print("  (k/v pre-norm/post-rope: compare only the norms)")
    kc = seg("kcur", shape=(NKV, HD))
    vc = seg("vcur", shape=(NKV, HD))
    rel(vc, vv_ref.reshape(NKV, HD), "vcur(raw)")

    # ---- 2. q path (given the dumped attention input)
    print("\n[q path - from the dumped mixed_attn, isolating q_proj/norm/rope]")
    qfull_ref = W["self_attn.q_proj.weight"] @ mixed_a
    rel(seg("qfull"), qfull_ref, "qfull")

    qfull = seg("qfull", shape=(NH, 2, HD))
    qcur = seg("qcur", shape=(NH, HD))
    qn = np.stack([rms(qfull[h, 0], W["self_attn.q_norm.weight"][0]) for h in range(NH)])
    # rope: report both conventions' cos on head 0 (positions all = p)
    def rope_neox(x, pos, nrot, base=1e7):
        inv = base ** (-np.arange(0, nrot, 2, dtype=np.float64) / nrot)
        ang = pos * inv
        c, s = np.cos(ang), np.sin(ang)
        y = x.astype(np.float64).copy()
        h2_ = nrot // 2
        y[:h2_], y[h2_:nrot] = x[:h2_] * c - x[h2_:nrot] * s, x[:h2_] * s + x[h2_:nrot] * c
        return y
    ro = rope_neox(qn[0], hdr["p"], 64)
    rel(qcur[0], ro, "qcur[h0] neox")

    # ---- 3. attention output is not recomputable here (needs the K/V cache); verify the POST-attention stages
    print("\n[post-attention, given the dumped attn/attn32]")
    attn32 = seg("attn32", shape=(NH, HD))
    gate_sig = sigmoid(qfull[:, 1, :])
    rel(attn32, seg("attn", shape=(NH, HD)) * gate_sig, "attn32")
    bo_ref = W["self_attn.o_proj.weight"] @ attn32.reshape(-1)
    rel(seg("bo"), bo_ref, "bo")

    inj_attn = seg("inj_attn")
    scale = 2.0 * sigmoid(inj_attn / HC)
    bo = seg("bo")
    R_mlp_ref = (R_attn_ref[0].reshape(HC, N) + bo[None, :] * scale[:, None]).reshape(-1)
    rel(seg("R_mlp"), R_mlp_ref, "R_mlp")

    print("\n[MLP hyper-connection read]")
    W_mlp = {"norm": W["mlp_hyper_connection.hc_norm.weight"][0],
             "down": W["mlp_hyper_connection.input_mix_weight_down.weight"],
             "up": W["mlp_hyper_connection.input_mix_weight_up.weight"],
             "inject": W["mlp_hyper_connection.block_inject_weight.weight"]}
    xn_m, lo_m, mixed_m, inj2_ref, rs_m = hc_read(R_mlp_ref, W_mlp)
    rel(seg("xn_mlp"), xn_m.reshape(-1), "xn_mlp")
    rel(seg("lo"), lo_m, "lo")
    rel(seg("rs"), rs_m, "rs")
    rel(seg("mixed_mlp"), mixed_m, "mixed_mlp")
    rel(seg("inj2"), inj2_ref, "inj2")

    print("\n[router]")
    logits_ref = W["mlp.gate.weight"] @ mixed_m
    rel(seg("logits"), logits_ref, "logits")
    p = np.exp(logits_ref - logits_ref.max())
    p /= p.sum()
    order = np.argsort(-logits_ref, kind="stable")[:K]
    w_ref = p[order]
    w_ref = w_ref / np.maximum(w_ref.sum(), 1e-12)
    ids_got = seg("ids", dtype=np.int32)
    print(f"  ids ref {order.tolist()}  got {ids_got.tolist()}  {'MATCH' if (order == ids_got).all() else 'MISMATCH'}")
    rel(seg("w"), w_ref, "w")

    print("\n[experts on the dumped ids]")
    ex_blob = (Path(a.rt) / "experts.bin").read_bytes()
    gate_row, down_row = N // 256 * 176, NFF // 256 * 176
    per_exp = NFF * gate_row * 2 + N * down_row
    parts_got = seg("parts", shape=(K, N))
    xq = mixed_m.astype(np.float32)
    for j, e in enumerate(ids_got):
        base = e * per_exp
        Gt = SQ.dequantize(np.frombuffer(ex_blob[base:base + NFF * gate_row], np.uint8).reshape(NFF, -1), "Q5_K")
        Ut = SQ.dequantize(np.frombuffer(ex_blob[base + NFF * gate_row:base + 2 * NFF * gate_row], np.uint8).reshape(NFF, -1), "Q5_K")
        Dt = SQ.dequantize(np.frombuffer(ex_blob[base + 2 * NFF * gate_row:base + per_exp], np.uint8).reshape(N, -1), "Q5_K")
        part_ref = Dt @ (silu(Gt @ xq) * (Ut @ xq))
        rel(parts_got[j], part_ref, f"part[e={e}]")

    print("\n[shared expert]")
    sh_ref = W["mlp.shared_expert.down_proj.weight"] @ (
        silu(W["mlp.shared_expert.gate_proj.weight"] @ mixed_m) * (W["mlp.shared_expert.up_proj.weight"] @ mixed_m))
    sh_ref = sh_ref * sigmoid(W["mlp.shared_expert_gate.weight"][0] @ mixed_m)
    rel(seg("shared"), sh_ref, "shared")

    print("\n[combine + write]")
    y_ref = np.zeros(N, np.float32)
    w_got = seg("w")
    for j in range(K):
        y_ref += w_got[j] * parts_got[j]
    y_ref += seg("shared")
    rel(seg("y"), y_ref, "y")
    inj2 = seg("inj2")
    R_out_ref = (R_mlp_ref.reshape(HC, N) + y_ref[None, :] * (2.0 * sigmoid(inj2 / HC))[:, None]).reshape(-1)
    rel(seg("R_out"), R_out_ref, "R_out")

    print("\n[final mixer]")
    W_mix = {"norm": W["hyper_connection_mixer.hc_norm.weight"][0],
             "down": W["hyper_connection_mixer.input_mix_weight_down.weight"],
             "up": W["hyper_connection_mixer.input_mix_weight_up.weight"],
             "inject": None}
    _, _, sample_ref, _, _ = hc_read(R_out_ref, W_mix)
    rel(seg("sample"), sample_ref, "sample")

    print("\n[head - candidate rows only]")
    ho = G["output.weight"]
    hob = gguf_row_bytes(ho)
    hl = seg("head")
    out_ids = seg("out_ids", dtype=np.int32)
    print(f"  out_ids {out_ids.tolist()}  argmax(dumped head) {int(hl.argmax())}")
    top = np.argsort(-hl)[:12]
    for c in top:
        fh.seek(g.data_start + ho.offset + int(c) * hob)
        r = SQ.dequantize(np.frombuffer(fh.read(hob), np.uint8).reshape(1, -1), ho.type_name)[0]
        ref = float(sample_ref @ r)
        print(f"    id {int(c):7d}: gpu {float(hl[c]):10.4f}  ref {ref:10.4f}  diff {float(hl[c]) - ref:9.4f}")
    lse = np.log(np.exp(hl - hl.max()).sum()) + hl.max()
    print(f"  softmax p(top1) = {float(np.exp(hl.max() - lse)):.6f}  (dump prob {hdr['probs'][0]:.6f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
