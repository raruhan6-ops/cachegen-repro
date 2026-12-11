"""
Re-implementation of the CacheGen KV-cache codec (Liu et al., SIGCOMM'24, Section 5.2).

KV cache layout:  float32 [L, 2, T, C]   (layers, K/V, tokens, channels)

Encoder steps, as in the paper:
  1. Change-based encoding  - tokens are split into groups of 10; the first token of each
     group is the *anchor*; every other token stores its delta w.r.t. the anchor.
  2. Layer-wise quantization - anchors: 8-bit. Deltas: bin size grows from the first third
     of layers to the last third (default 0.5 / 1 / 1.5, paper appendix C.2), multiplied by
     an encoding-level scale.  Bin sizes are in units of the per-(layer, K/V) std of the
     KV values, profiled offline.
  3. Arithmetic coding       - lossless; one symbol distribution per (layer, K/V, channel),
     profiled offline once per model and reused for every context.

The same class also implements the ablation variants of Fig. 15 (no delta / uniform bins /
global or per-layer symbol distribution) and the "default quantization" baseline.
"""
import numpy as np, torch, constriction

GROUP = 10          # tokens per token-group (paper: 10)
M_SYM = 255         # symbols are clipped to [-M_SYM, M_SYM]
M_ANC = 127         # anchors: 8-bit
Cat = constriction.stream.model.Categorical


def layer_groups(L, bins3):
    """Per-layer bin multiplier: first / middle / last third of the layers."""
    return torch.tensor([bins3[min(2, 3 * l // L)] for l in range(L)], dtype=torch.float32)


class Codec:
    def __init__(s, sigma, scale=1.0, bins3=(0.5, 1.0, 1.5), delta=True, grouping="channel_layer"):
        """sigma: [L,2] std of KV values (offline profile). grouping: global | layer | channel_layer."""
        s.sigma, s.delta, s.grouping, s.scale, s.bins3 = sigma, delta, grouping, scale, bins3
        L = sigma.shape[0]
        s.binw = (layer_groups(L, bins3)[:, None] * scale * sigma)[:, :, None, None]   # [L,2,1,1]
        s.pmf = s.pmf_anc = None

    # ---------- lossy part: quantize / dequantize ----------
    def quantize(s, kv):
        """-> dict(sym=[L,2,Tn,C] int32, anc=[L,2,Na,C] int32 or None, amax=[L,2] or None)"""
        L, _, T, C = kv.shape
        if not s.delta:
            return dict(sym=torch.round(kv / s.binw).clamp(-M_SYM, M_SYM).int(), anc=None, amax=None, T=T)
        is_anc = torch.arange(T) % GROUP == 0
        a = kv[:, :, is_anc]
        amax = a.abs().amax(dim=(2, 3)).clamp_min(1e-8)                      # side info, [L,2]
        anc = torch.round(a / amax[:, :, None, None] * M_ANC).int()
        a_hat = anc.float() / M_ANC * amax[:, :, None, None]                 # what the decoder will see
        ref = a_hat.repeat_interleave(GROUP, dim=2)[:, :, :T]
        d = (kv - ref)[:, :, ~is_anc]
        return dict(sym=torch.round(d / s.binw).clamp(-M_SYM, M_SYM).int(), anc=anc, amax=amax, T=T)

    def dequantize(s, q):
        T = q["T"]
        if not s.delta:
            return q["sym"].float() * s.binw
        is_anc = torch.arange(T) % GROUP == 0
        a_hat = q["anc"].float() / M_ANC * q["amax"][:, :, None, None]
        out = a_hat.repeat_interleave(GROUP, dim=2)[:, :, :T].clone()
        out[:, :, ~is_anc] += q["sym"].float() * s.binw
        return out

    def lossy(s, kv):
        return s.dequantize(s.quantize(kv))

    # ---------- lossless part: symbol distributions + arithmetic coding ----------
    def _hist(s, sym, M):
        """sym [L,2,T,C] -> counts [L,2,C,2M+1]"""
        L, _, T, C = sym.shape
        K = 2 * M + 1
        g = torch.arange(L * 2 * C).view(L, 2, 1, C)
        idx = (g * K + (sym.long() + M)).flatten()
        return torch.bincount(idx, minlength=L * 2 * C * K).view(L, 2, C, K).double()

    def fit(s, kvs, alpha=0.05):
        """Offline profiling of the symbol distributions on a set of KV caches."""
        h = ha = 0
        for kv in kvs:
            q = s.quantize(kv)
            h = h + s._hist(q["sym"], M_SYM)
            if s.delta:
                ha = ha + s._hist(q["anc"], M_ANC)

        def norm(h):
            if s.grouping == "global":
                h = h.sum(dim=(0, 1, 2), keepdim=True).expand_as(h)
            elif s.grouping == "layer":
                h = h.sum(dim=2, keepdim=True).expand_as(h)
            h = h + alpha                                           # additive smoothing
            return (h / h.sum(-1, keepdim=True)).numpy()

        s.pmf = norm(h)
        s.pmf_anc = norm(ha) if s.delta else None
        s._models = None
        return s

    def ideal_bits(s, q):
        """Cross-entropy code length (bits) of the symbols under the profiled distributions."""
        def ce(sym, pmf, M):
            cnt = s._hist(sym, M).numpy()
            return float(-(cnt * np.log2(pmf)).sum())
        b = ce(q["sym"], s.pmf, M_SYM)
        if s.delta:
            b += ce(q["anc"], s.pmf_anc, M_ANC) + 32 * q["amax"].numel()
        return b

    def _get_models(s):
        if s._models is None:
            L, _, C, _ = s.pmf.shape
            mk = lambda p: [[[Cat(np.ascontiguousarray(p[l, k, c]), perfect=False) for c in range(C)]
                             for k in range(2)] for l in range(L)]
            if s.grouping == "channel_layer":
                s._models = (mk(s.pmf), mk(s.pmf_anc) if s.delta else None)
            else:   # share model objects where the distributions are identical
                one = lambda p: [[[Cat(np.ascontiguousarray(p[l, k, 0]), perfect=False)] * C
                                  for k in range(2)] for l in range(L)]
                s._models = (one(s.pmf), one(s.pmf_anc) if s.delta else None)
        return s._models

    def encode(s, kv):
        """KV cache -> bitstream (bytes). Real range coder."""
        q = s.quantize(kv)
        m_sym, m_anc = s._get_models()
        L, _, Tn, C = q["sym"].shape
        enc = constriction.stream.queue.RangeEncoder()
        sym = (q["sym"] + M_SYM).numpy().astype(np.int32)
        anc = (q["anc"] + M_ANC).numpy().astype(np.int32) if s.delta else None
        for l in range(L):
            for k in range(2):
                for c in range(C):
                    if s.delta:
                        enc.encode(np.ascontiguousarray(anc[l, k, :, c]), m_anc[l][k][c])
                    enc.encode(np.ascontiguousarray(sym[l, k, :, c]), m_sym[l][k][c])
        body = enc.get_compressed().tobytes()
        head = np.array([q["T"]], dtype=np.int32).tobytes()
        if s.delta:
            head += q["amax"].numpy().astype(np.float32).tobytes()
        return head + body

    def decode(s, blob):
        """bitstream -> reconstructed KV cache."""
        m_sym, m_anc = s._get_models()
        L, _, C, _ = s.pmf.shape
        T = int(np.frombuffer(blob[:4], dtype=np.int32)[0])
        off = 4
        Na = (T + GROUP - 1) // GROUP if s.delta else 0
        Tn = T - Na
        amax = None
        if s.delta:
            amax = torch.from_numpy(np.frombuffer(blob[off:off + 4 * L * 2], dtype=np.float32).reshape(L, 2).copy())
            off += 4 * L * 2
        dec = constriction.stream.queue.RangeDecoder(np.frombuffer(blob[off:], dtype=np.uint32).copy())
        sym = np.empty((L, 2, Tn, C), dtype=np.int32)
        anc = np.empty((L, 2, Na, C), dtype=np.int32) if s.delta else None
        for l in range(L):
            for k in range(2):
                for c in range(C):
                    if s.delta:
                        anc[l, k, :, c] = dec.decode(m_anc[l][k][c], Na)
                    sym[l, k, :, c] = dec.decode(m_sym[l][k][c], Tn)
        q = dict(sym=torch.from_numpy(sym) - M_SYM, anc=torch.from_numpy(anc) - M_ANC if s.delta else None,
                 amax=amax, T=T)
        return s.dequantize(q)


def default_quant(kv, nbits):
    """Baseline: uniform n-bit quantization, same precision for every layer (paper's
    'default quantization'). Per-(layer,K/V,channel) abs-max scaling. Returns (kv_hat, bits)."""
    L, _, T, C = kv.shape
    m = 2 ** (nbits - 1) - 1
    amax = kv.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
    kv_hat = torch.round(kv / amax * m).clamp(-m, m) / m * amax
    return kv_hat, nbits * kv.numel() + 32 * amax.numel()
