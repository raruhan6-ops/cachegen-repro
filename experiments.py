"""
Experiments reproducing the main claims of CacheGen on a tiny GPT (see model.py).

  E1  the three empirical insights of Section 5.1
  E2  size vs. quality: CacheGen vs. default quantization  (Fig. 9 / Table 1 analogue)
  E3  ablation of the encoder components                   (Fig. 15 analogue)
  E4  real arithmetic-coder round trip + timing            (Section 7.5 analogue)
  E5  streaming adaptation under bandwidth traces          (Fig. 13 analogue, trace-driven simulation)

Run:  python experiments.py      -> results.json
"""
import json, math, time, os, sys, warnings
import numpy as np, torch, torch.nn.functional as F
warnings.filterwarnings("ignore")
from model import load_model, load_ids, HERE
from cachegen import Codec, default_quant, GROUP

torch.manual_seed(0); np.random.seed(0)
T_CTX, T_CONT = 800, 32           # cached context length / scored continuation length (tokens).
# The continuation is kept short on purpose: this tiny LM only uses a short attention range, so with a
# long continuation the cached context has no measurable effect on quality (see README).
N_PROF, N_TEST = 32, 128          # contexts for offline profiling (train split) / evaluation (test split)
R = {}                            # results
save = lambda: json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1)


def make_set(ids, n):
    starts = np.linspace(0, len(ids) - T_CTX - T_CONT - 1, n).astype(int)
    return [(ids[s:s + T_CTX], ids[s + T_CTX:s + T_CTX + T_CONT]) for s in starts]


model = load_model()
L, C = model.cfg["n_layer"], model.cfg["d"]
prof = make_set(load_ids("train"), N_PROF)
test = make_set(load_ids("test"), N_TEST)
with torch.no_grad():
    prof_kv = [model.calculate_kv(c) for c, _ in prof]
    test_kv = [model.calculate_kv(c) for c, _ in test]
NUMEL = test_kv[0].numel()
sigma = torch.stack(prof_kv).transpose(0, 1).transpose(1, 2).reshape(L, 2, -1).std(-1)     # [L,2], offline profile
R["setup"] = dict(params=sum(p.numel() for p in model.parameters()), cfg=model.cfg, T_ctx=T_CTX, T_cont=T_CONT,
                  n_profile=N_PROF, n_test=N_TEST, kv_elements=NUMEL,
                  kv_fp32_kB=NUMEL * 4 / 1e3, kv_fp16_kB=NUMEL * 2 / 1e3)
print("setup", R["setup"], flush=True)


@torch.no_grad()
def score(kv_hat, cont):
    logits = model(cont[None], past_kv=kv_hat)[0][:-1]
    return F.cross_entropy(logits, cont[1:], reduction="sum").item(), logits.argmax(-1), F.log_softmax(logits, -1)


exact = [score(kv, c) for kv, (_, c) in zip(test_kv, test)]
NTOK = N_TEST * (T_CONT - 1)


def evaluate(fn):
    """fn(i, kv) -> (kv_hat or None, bits).  Returns perplexity / accuracy / size statistics."""
    nll = acc = agree = bits = kl = 0
    for i, (kv, (_, cont)) in enumerate(zip(test_kv, test)):
        kv_hat, b = fn(i, kv)
        n, pred, lp = score(kv_hat, cont)
        kl += (exact[i][2].exp() * (exact[i][2] - lp)).sum().item()   # KL(lossless output || this output)
        nll += n; bits += b
        acc += (pred == cont[1:]).sum().item(); agree += (pred == exact[i][1]).sum().item()
    return dict(ppl=math.exp(nll / NTOK), acc=acc / NTOK, agree=agree / NTOK, kl=kl / NTOK,
                bpe=bits / (N_TEST * NUMEL), kB=bits / 8e3 / N_TEST)


R["exact"] = evaluate(lambda i, kv: (kv, 32 * NUMEL))
R["no_context"] = evaluate(lambda i, kv: (None, 0))
print("exact KV   ", R["exact"]); print("no context ", R["no_context"], flush=True)

# ------------------------------------------------------------------ E1: insights
ins = {}
allkv = torch.stack(test_kv[:48])                                 # [N, L, 2, T, C]
# Insight 1: token-wise locality
d1 = allkv[:, :, :, 1:] - allkv[:, :, :, :-1]                  # consecutive-token deltas
is_anc = torch.arange(T_CTX) % GROUP == 0
da = (allkv - allkv[:, :, :, is_anc].repeat_interleave(GROUP, dim=3))[:, :, :, ~is_anc]   # deltas to group anchor
var_o = allkv.transpose(0, 2).reshape(2, L, -1).var(-1)        # [2, L] raw variance
cen = allkv - allkv.mean(dim=(0, 3), keepdim=True)             # remove per-(layer,kv,channel) mean
var_c = cen.transpose(0, 2).reshape(2, L, -1).var(-1)
var_d1 = d1.transpose(0, 2).reshape(2, L, -1).var(-1)
var_da = da.transpose(0, 2).reshape(2, L, -1).var(-1)
ins["var_ratio_orig_over_consecutive_delta"] = (var_o / var_d1).tolist()      # [K per layer, V per layer]
ins["var_ratio_centered_over_consecutive_delta"] = (var_c / var_d1).tolist()
ins["var_ratio_orig_over_anchor_delta"] = (var_o / var_da).tolist()
ins["var_ratio_centered_over_anchor_delta"] = (var_c / var_da).tolist()
# adjacent-token correlation of (centered) values, per layer
ins["adjacent_token_corr"] = [[float((cen[:, l, k, 1:] * cen[:, l, k, :-1]).mean() / cen[:, l, k].var())
                               for l in range(L)] for k in range(2)]
lm = L // 2
qs = torch.linspace(0, 1, 101)
sub = lambda t: t.flatten()[torch.randperm(t.numel())[:400000]].abs()
ins["cdf_layer"] = lm
ins["cdf_orig"] = torch.quantile(sub(allkv[:, lm, 0]), qs).tolist()
ins["cdf_delta"] = torch.quantile(sub(d1[:, lm, 0]), qs).tolist()

# Insight 2: layer-wise sensitivity (apply the same rounding loss to one layer at a time)
def round_layer(l, bw):
    def fn(i, kv):
        out = kv.clone()
        b = (bw * sigma[l])[:, None, None]
        out[l] = torch.round(kv[l] / b) * b
        return out, 0
    return fn
ins["layer_sensitivity"] = {str(bw): [evaluate(round_layer(l, bw))["ppl"] for l in range(L)] for bw in (1.0, 2.0, 4.0)}
ins["layer_sensitivity_acc"] = {str(bw): [evaluate(round_layer(l, bw))["acc"] for l in range(L)] for bw in (2.0,)}

# Insight 3: entropy of quantized values under different groupings
def cond_entropy(sym, group, n_group, K):
    h = torch.bincount((group * K + sym).flatten(), minlength=n_group * K).view(n_group, K).double()
    p = h / h.sum()
    pg = p.sum(1, keepdim=True)
    return float(-(p * torch.log2((p / pg).clamp_min(1e-300))).sum())
Ms = 255
sub_kv = allkv[:16]
sym = (torch.round(sub_kv / (0.1 * sub_kv.std())).clamp(-Ms, Ms) + Ms).long()
N = sym.shape[0]
iL = torch.arange(L).view(1, L, 1, 1, 1).expand_as(sym)
iK = torch.arange(2).view(1, 1, 2, 1, 1).expand_as(sym)
iT = torch.arange(T_CTX).view(1, 1, 1, T_CTX, 1).expand_as(sym)
iC = torch.arange(C).view(1, 1, 1, 1, C).expand_as(sym)
ins["entropy_bits"] = dict(
    no_grouping=cond_entropy(sym, torch.zeros_like(sym), 1, 2 * Ms + 1),
    by_token=cond_entropy(sym, iT, T_CTX, 2 * Ms + 1),
    by_channel=cond_entropy(sym, iC, C, 2 * Ms + 1),
    by_layer=cond_entropy(sym, iL * 2 + iK, 2 * L, 2 * Ms + 1),
    by_channel_and_layer=cond_entropy(sym, (iL * 2 + iK) * C + iC, 2 * L * C, 2 * Ms + 1))
R["insights"] = ins; save()
print("insights", json.dumps({k: v for k, v in ins.items() if not k.startswith("cdf")}, indent=1), flush=True)
del allkv, d1, da, cen, sym, iL, iK, iT, iC

# ------------------------------------------------------------------ E2 + E3: size-quality curves, ablation
SCALES = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5]
VARIANTS = {   # name: (delta, bins3, grouping)
    "quant_ac_global":       (False, (1, 1, 1), "global"),          # uniform quant + AC, one global distribution
    "quant_ac_chlayer":      (False, (1, 1, 1), "channel_layer"),   # + channel-layer distributions
    "delta_ac_chlayer":      (True,  (1, 1, 1), "channel_layer"),   # + change-based encoding
    "cachegen":              (True,  (0.5, 1, 1.5), "channel_layer"),  # + layer-wise quantization (full CacheGen)
    "cachegen_reversed":     (True,  (1.5, 1, 0.5), "channel_layer"),  # sanity check: coarse bins on EARLY layers
    "cachegen_layer_only":   (True,  (0.5, 1, 1.5), "layer"),       # AC distribution grouped by layer only
}
curves = {"default_quant": []}
for nb in (2, 3, 4, 5, 6, 8):
    r = evaluate(lambda i, kv: default_quant(kv, nb)); r["nbits"] = nb
    curves["default_quant"].append(r); print("default_quant", nb, r, flush=True)
codecs = {}
for name, (delta, bins3, grouping) in VARIANTS.items():
    curves[name] = []
    for sc in SCALES:
        cd = Codec(sigma, sc, bins3, delta, grouping).fit(prof_kv)
        def fn(i, kv, cd=cd):
            q = cd.quantize(kv)
            return cd.dequantize(q), cd.ideal_bits(q)
        r = evaluate(fn); r["scale"] = sc
        curves[name].append(r)
        if name == "cachegen":
            codecs[(name, sc)] = cd
        print(name, sc, r, flush=True)
R["curves"] = curves

def size_at_kl(curve, kl):
    """log-log interpolation of size (bits/element) at a target KL divergence from the lossless output."""
    pts = sorted((c["kl"], c["bpe"]) for c in curve)
    xs, ys = [math.log(p) for p, _ in pts], [math.log(b) for _, b in pts]
    return float(math.exp(np.interp(math.log(kl), xs, ys))) if xs[0] <= math.log(kl) <= xs[-1] else None

matched = []
for b in curves["default_quant"]:
    row = dict(nbits=b["nbits"], kl=b["kl"], quant_bpe=b["bpe"])
    for name in VARIANTS:
        s = size_at_kl(curves[name], b["kl"])
        row[name + "_bpe"] = s; row[name + "_x_smaller"] = b["bpe"] / s if s else None
    matched.append(row)
R["matched_quality"] = matched; save()
print("matched quality", json.dumps(matched, indent=1), flush=True)

# ------------------------------------------------------------------ E4: real arithmetic coder round trip + timing
rt = []
for sc in (0.35, 1.0, 2.0):
    cd = codecs[("cachegen", sc)]
    t_enc = t_dec = real = ideal = 0; ok = True
    for kv in test_kv[:6]:
        q = cd.quantize(kv)
        t = time.time(); blob = cd.encode(kv); t_enc += time.time() - t
        t = time.time(); kv_hat = cd.decode(blob); t_dec += time.time() - t
        ok &= bool(torch.equal(kv_hat, cd.dequantize(q)))
        real += len(blob) * 8; ideal += cd.ideal_bits(q)
    rt.append(dict(scale=sc, lossless_roundtrip=ok, real_kB=real / 8e3 / 6, ideal_kB=ideal / 8e3 / 6,
                   real_over_ideal=real / ideal, enc_s=t_enc / 6, dec_s=t_dec / 6))
    print("roundtrip", rt[-1], flush=True)
t = time.time()
for c, _ in test[:6]:
    model.calculate_kv(c)
R["roundtrip"] = rt
R["prefill_s_cpu"] = (time.time() - t) / 6; save()

# ------------------------------------------------------------------ E5: streaming adaptation (trace-driven simulation)
# Sizes and quality are measured on the tiny model. Only *time* is modelled, using the paper's
# Mistral-7B / LongChat scale: the 8-bit-quantised KV of a context is 622 MB (Table 1) and prefill
# from text takes 2 s (Fig. 14a); per-chunk bandwidth ~ U(0.1, 10) Gbps (Section 7.4).
CH = 200; NCH = T_CTX // CH
N_TR, N_S = 10, 48            # traces per context, contexts used in the simulation
LEVELS = [0.35, 0.75, 1.5, 3.0]                  # encoding levels, best quality first
PAPER_Q8_GBIT, T_TEXT_CHUNK = 0.622 * 8, 2.0 / NCH
q8_bits = 8 * NUMEL / NCH                        # bits of one 8-bit-quantised chunk on our model
to_gbit = lambda bits: bits / (q8_bits * NCH) * PAPER_Q8_GBIT
lvl_cd = [codecs[("cachegen", s)] for s in LEVELS]
sl = lambda kv, c: kv[:, :, c * CH:(c + 1) * CH]
# pre-compute per context/chunk/level: reconstructed chunk + size (chunks are encoded independently)
dec, size = [], np.zeros((N_S, NCH, len(LEVELS)))
for i, kv in enumerate(test_kv[:N_S]):
    dec.append([])
    for c in range(NCH):
        dec[i].append([])
        for j, cd in enumerate(lvl_cd):
            q = cd.quantize(sl(kv, c))
            dec[i][c].append(cd.dequantize(q)); size[i, c, j] = to_gbit(cd.ideal_bits(q))
rng = np.random.default_rng(0)
traces = rng.uniform(0.1, 10, size=(N_S, N_TR, NCH))   # Gbps per chunk


def run_adaptive(i, bw, slo):
    """Algorithm 1 of the paper. Returns (ttft, kv_hat)."""
    elapsed, parts, thr = 0.0, [], None
    for c in range(NCH):
        n_rem = NCH - c
        if thr is None:
            choice = 1                                         # no prior knowledge: default medium level
        else:
            remaining = slo - elapsed
            cost = [n_rem * T_TEXT_CHUNK] + [size[i, c:, j].sum() / thr for j in range(len(LEVELS))]
            fits = [o for o in range(len(cost)) if cost[o] <= remaining]     # option 0 = text (lossless)
            choice = (fits[0] if fits else int(np.argmin(cost))) - 1         # -1 = text
        if choice < 0:     # send text; LLM recomputes this chunk's KV on top of what was already loaded
            past = torch.cat(parts, 2) if parts else None
            parts.append(model.calculate_kv(test[i][0][c * CH:(c + 1) * CH], past))
            elapsed += T_TEXT_CHUNK
        else:
            parts.append(dec[i][c][choice])
            elapsed += size[i, c, choice] / bw[c]
            thr = bw[c]                                        # throughput measured on this chunk
    return elapsed, torch.cat(parts, 2)


def quality(pairs):
    """pairs: iterable of (context index, kv_hat). Perplexity, and share of next-token predictions
    that agree with the lossless cache (perplexity alone is too noisy on this model, see README)."""
    nll = agree = n = 0
    for i, kv_hat in pairs:
        l, pred, _ = score(kv_hat, test[i][1])
        nll += l; agree += (pred == exact[i][1]).sum().item(); n += T_CONT - 1
    return dict(ppl=math.exp(nll / n), agree=agree / n)


R["stream_lossless_ppl"] = quality((i, test_kv[i]) for i in range(N_S))["ppl"]   # reference for the plot
stream = {}
for slo in (0.5, 1.0):
    res = {}
    # adaptive CacheGen
    ttfts = []
    def adaptive_runs():          # generator: keeps one reconstructed cache in memory at a time
        for i in range(N_S):
            for t in range(N_TR):
                ttft, kv_hat = run_adaptive(i, traces[i, t], slo)
                ttfts.append(ttft); yield i, kv_hat
    q = quality(adaptive_runs())
    res["cachegen_adaptive"] = dict(violation=float(np.mean(np.array(ttfts) > slo)), **q)
    # CacheGen without adaptation (fixed level) and quantization baseline (fixed bits)
    res["cachegen_fixed"] = []
    for j, s in enumerate(LEVELS):
        ttft = (size[:, None, :, j] / traces).sum(-1)
        q = quality((i, torch.cat([dec[i][c][j] for c in range(NCH)], 2)) for i in range(N_S))
        res["cachegen_fixed"].append(dict(scale=s, violation=float((ttft > slo).mean()), **q))
    res["quant_fixed"] = []
    for b in curves["default_quant"]:
        ttft = (to_gbit(b["nbits"] * NUMEL / NCH) / traces).sum(-1)
        q = quality((i, default_quant(test_kv[i], b["nbits"])[0]) for i in range(N_S))
        res["quant_fixed"].append(dict(nbits=b["nbits"], violation=float((ttft > slo).mean()), **q))
    res["text_violation"] = float(2.0 > slo)
    stream[str(slo)] = res
    print("stream SLO", slo, json.dumps(res, indent=1), flush=True)
R["stream"] = stream

save()
print("saved results.json")
