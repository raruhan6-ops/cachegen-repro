"""Plots results.json -> fig_insights.png, fig_results.png"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))
I, L = R["insights"], R["setup"]["cfg"]["n_layer"]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

# ---------------- insights
fig, ax = plt.subplots(1, 4, figsize=(15, 3.3))
q = np.linspace(0, 1, 101)
ax[0].plot(I["cdf_orig"], q, label="original"); ax[0].plot(I["cdf_delta"], q, "--", label="delta (consecutive tokens)")
ax[0].set_xlim(0, np.percentile(I["cdf_orig"], 99)); ax[0].set_xlabel("|value|"); ax[0].set_ylabel("CDF")
ax[0].set_title("Insight 1: K tensor, layer %d" % I["cdf_layer"]); ax[0].legend()
x = np.arange(L); w = 0.2
for j, (key, lab) in enumerate([("var_ratio_orig_over_consecutive_delta", "raw / consecutive delta"),
                                ("var_ratio_orig_over_anchor_delta", "raw / anchor delta")]):
    ax[1].bar(x - 1.5 * w + 2 * j * w, I[key][0], w, label="K: " + lab)
    ax[1].bar(x - 0.5 * w + 2 * j * w, I[key][1], w, label="V: " + lab)
ax[1].axhline(1, color="k", lw=0.8); ax[1].set_yscale("log"); ax[1].set_xlabel("layer")
ax[1].set_title("Insight 1: variance(original) / variance(delta)"); ax[1].legend(fontsize=7)
for bw, v in I["layer_sensitivity"].items():
    ax[2].plot(x, v, "o-", label="rounding bin = %s$\\sigma$" % bw)
ax[2].axhline(R["exact"]["ppl"], color="k", ls=":", label="lossless")
ax[2].set_xlabel("layer that receives the loss"); ax[2].set_ylabel("perplexity (lower = better)")
ax[2].set_title("Insight 2: layer-wise sensitivity"); ax[2].legend(fontsize=7)
e = I["entropy_bits"]
ax[3].bar(range(len(e)), list(e.values()), color=["C0", "C3", "C1", "C2", "C4"])
ax[3].set_xticks(range(len(e))); ax[3].set_xticklabels([k.replace("_", "\n") for k in e], fontsize=7)
ax[3].set_ylim(min(e.values()) - 0.5, max(e.values()) + 0.2); ax[3].set_ylabel("entropy (bits / element)")
ax[3].set_title("Insight 3: entropy under different groupings")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "fig_insights.png"), dpi=140); plt.close()

# ---------------- results
C = R["curves"]
chg = lambda c: max(100 * (1 - c["agree"]), 0.02)       # % of next-token predictions that differ from the lossless cache
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
def curve(a, name, lab, style, **kw):
    a.plot([c["kB"] for c in C[name]], [chg(c) for c in C[name]], style, label=lab, **kw)
for a in ax[:2]:
    a.axhline(chg(R["no_context"]), color="gray", ls="--", lw=1, label="no context at all")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("KV cache size per context (kB, log); fp32 = %.0f kB" % R["setup"]["kv_fp32_kB"])
    a.set_ylabel("predictions changed vs. lossless KV (%, lower = better)")
curve(ax[0], "default_quant", "default quantization (2-8 bit)", "v--", color="C0")
curve(ax[0], "cachegen", "CacheGen", "o-", color="C3")
ax[0].set_title("Size vs. quality (Fig. 9 analogue)"); ax[0].legend(fontsize=7)
curve(ax[1], "default_quant", "default quantization", "v--", color="C0")
curve(ax[1], "quant_ac_global", "quant + AC (global distribution)", "x:", color="C1")
curve(ax[1], "quant_ac_chlayer", "quant + AC (channel-layer)", "^-.", color="C2")
curve(ax[1], "delta_ac_chlayer", "+ change-based encoding", "s-", color="C4")
curve(ax[1], "cachegen", "+ layer-wise quant (= CacheGen)", "o-", color="C3")
ax[1].set_title("Ablation (Fig. 15 analogue)"); ax[1].legend(fontsize=7)
mk = {"0.5": "o", "1.0": "s"}
S = R["stream"]
# Quality axis: perplexity cannot separate the codecs on this model (lossy settings sometimes score *below*
# the lossless cache), so use the share of predictions changed vs. the lossless cache when it was recorded.
fid = all("agree" in res["cachegen_adaptive"] for res in S.values())
qv = chg if fid else (lambda p: p["ppl"])
for slo, res in S.items():
    a = res["cachegen_adaptive"]
    ax[2].plot(100 * a["violation"], qv(a), mk[slo], color="C3", ms=11, label="CacheGen adaptive, SLO=%ss" % slo)
    ax[2].plot([100 * p["violation"] for p in res["cachegen_fixed"]], [qv(p) for p in res["cachegen_fixed"]],
               mk[slo] + "-", color="C1", mfc="none", label="CacheGen fixed level, SLO=%ss" % slo)
    ax[2].plot([100 * p["violation"] for p in res["quant_fixed"]], [qv(p) for p in res["quant_fixed"]],
               mk[slo] + "--", color="C0", mfc="none", label="quantization 2-8 bit, SLO=%ss" % slo)
ax[2].set_xlabel("SLO violation rate (%)")
if fid:
    ax[2].set_yscale("log"); ax[2].set_ylabel("predictions changed vs. lossless KV (%, lower = better)")
else:   # older results.json: perplexity only, with the lossless level and a noise warning
    ref = R.get("stream_lossless_ppl")
    if ref is None:
        ref = next(p["ppl"] for p in next(iter(S.values()))["quant_fixed"] if p["nbits"] == 8)
        ref_lab = "8-bit quantization (~ lossless)"
    else:
        ref_lab = "lossless KV"
    ax[2].axhline(ref, color="k", ls=":", lw=1, label=ref_lab)
    ax[2].set_ylabel("perplexity (lower = better)")
    ax[2].text(0.45, 0.5, "differences under ~0.5 ppl are noise\n(lossy settings can score below lossless)",
               transform=ax[2].transAxes, va="bottom", fontsize=7, color="0.3")
ax[2].set_title("Streaming adaptation (Fig. 13 analogue, simulated time)"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "fig_results.png"), dpi=140); plt.close()
print("saved figures")
