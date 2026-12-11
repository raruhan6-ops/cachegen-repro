# CacheGen on a tiny model - implementation and verification

Re-implementation of the KV-cache codec and streaming logic of
*CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving* (SIGCOMM'24),
tested on a 1.84M-parameter GPT trained from scratch. Prepared by Rejuan Ahmed Ruhan with Claude.

## Files
| File | Content |
|---|---|
| `model.py` | 6-layer / 128-channel / 4-head GPT with a loadable KV cache; BPE tokenizer (4096); training loop |
| `cachegen.py` | The codec: anchor + delta encoding (groups of 10), 8-bit anchors, layer-wise delta quantization (0.5/1/1.5), arithmetic coding with per-(layer, channel) distributions; baselines and ablation variants |
| `experiments.py` | All experiments -> `results.json` |
| `plots.py` | `fig_insights.png`, `fig_results.png` |
| `get_data.py` | Downloads WikiText-2 into `data/` |
| `tinygpt.pt`, `bpe.json` | Trained model (1300 steps, WikiText-2, validation perplexity 104) and tokenizer |
| `train.log`, `exp.log` | Raw logs |

Reproduce: `python get_data.py && python model.py 1300 && python experiments.py && python plots.py`.
`get_data.py` puts WikiText-2 `train.txt / valid.txt / test.txt` (from `pytorch/examples`,
`word_language_model/data/wikitext-2`, about 13 MB) in `data/`; the dataset is not included here.
With the shipped `tinygpt.pt` and `bpe.json`, `python model.py` can be skipped. `python plots.py` alone redraws
the figures from `results.json` and needs only `matplotlib`.
Needs `torch`, `tokenizers`, `constriction`, `matplotlib`.

## Setup
* Context: 800 cached tokens, then 32 scored tokens. 128 test contexts (test split); symbol distributions
  profiled on 32 other contexts (train split).
* KV cache per context: 1,228,800 values = 4915 kB in fp32.
* Quality: perplexity, and fidelity to the lossless cache (share of next-token predictions that change; KL divergence).
* Time in the streaming experiment is simulated with the paper's Mistral-7B numbers (622 MB 8-bit KV, 2 s text prefill,
  bandwidth U(0.1, 10) Gbps per chunk). Sizes and quality are measured.

## Results
**The testbed is weak.** Perplexity is 100.95 with the lossless cache and 108.05 with no context at all, so this model
hardly uses its cache. Perplexity therefore cannot separate the codecs; fidelity metrics are used instead
(no context changes 35% of predictions).

**Insights of Section 5.1**
| Insight | Paper | This model |
|---|---|---|
| 1. Token-wise locality | delta variance 2.4-2.9x lower | **not reproduced**: delta variance is 1.4-2x *higher* (variance ratio 0.51-0.72); adjacent-token correlation 0.01-0.27 |
| 2. Early layers more sensitive | large accuracy gap | direction agrees, effect tiny: rounding at 4 sigma gives ppl 101.7 for layer 0 vs 101.2-101.3 for the others |
| 3. Channel/layer grouping lowers entropy more than token grouping | yes | reproduced, small: 5.356 bits (none), 5.352 (token), 5.336 (channel), 5.294 (layer), 5.114 (channel+layer) |

**Size at equal fidelity (KL to lossless output) - how many times smaller than default quantization**
| Encoder | vs 3-bit (467 kB) | vs 4-bit (621 kB) | vs 5-bit (774 kB) |
|---|---|---|---|
| quant + AC, global distribution | 1.45x | 1.30x | 1.23x |
| quant + AC, channel-layer distributions | 1.54x | 1.37x | 1.28x |
| + change-based (delta) encoding | 1.59x | 1.21x | 1.11x |
| + layer-wise quantization = full CacheGen | 1.35x | 1.13x | 1.05x |

The paper reports 3.5-4.3x. Here the gain comes almost entirely from entropy coding. Delta encoding helps a little
only at the lowest quality (1.54x -> 1.59x at the 3-bit point) and hurts at 4 and 5 bits; layer-wise quantization
hurts at every point. Both are consistent with insights 1 and 2 being absent or weak on this model.
Against 8-bit quantization (1235 kB) CacheGen needs 456 kB with 99.2% of predictions unchanged (2.7x smaller),
but plain 3-bit quantization reaches 467 kB with 97.9% unchanged.

**Arithmetic coder.** Round trip is lossless; real bitstream is within 0.01% of the theoretical size.
Encode 0.02 s, decode 0.05 s, prefill from text 0.03-0.07 s per context (CPU; two runs on different machines) - so on a model this small,
recomputing from text is as fast as decoding or faster, and caching brings no real TTFT benefit.

**Streaming adaptation (simulated time).** Violation rates: SLO 0.5 s - adaptive 65%, fixed levels 84/65/47/28%,
3-bit quantization 57%. SLO 1 s - adaptive 26%, fixed levels 39/28/21/13%, 3-bit quantization 25%, 8-bit 79%.
Adaptation performs like the fixed medium level and does not reproduce the paper's 81% -> 8%. Likely contributors:
only 4 chunks per context, bandwidth drawn independently per chunk (the previous chunk does not predict the next),
and a text fallback that costs 0.5 s per chunk.
Quality is measured as the share of predictions unchanged versus the lossless cache, because perplexity is too
noisy to rank the settings here: on these 48 contexts the fixed coarsest level scores 96.00 against 96.39 lossless,
while changing 5.1% of predictions.

| SLO | Setting | Violations | Predictions unchanged |
|---|---|---|---|
| 0.5 s | CacheGen adaptive | 65% | 97.7% |
| 0.5 s | CacheGen fixed, medium level | 65% | 98.6% |
| 0.5 s | 3-bit quantization | 57% | 97.8% |
| 1 s | CacheGen adaptive | 26% | 98.7% |
| 1 s | CacheGen fixed, medium level | 28% | 98.6% |
| 1 s | 3-bit quantization | 25% | 97.8% |

At 0.5 s adaptation is worse than always using the medium level (same violations, fewer predictions unchanged),
and plain 3-bit quantization beats it on both axes. At 1 s adaptation is marginally ahead (similar violations,
0.9 points more predictions unchanged than 3-bit quantization).

## Conclusion
The method is implemented end to end and works mechanically. Its performance claims are **not confirmed** on this
model: 1.05-1.35x instead of 3.5-4.3x, with two of the three underlying statistical properties missing. Because the
model barely uses long context and was trained for 25 minutes, this says little about real LLMs in either direction.
A meaningful check needs a pretrained model (e.g. GPT-2 or TinyLlama); `cachegen.py` only needs the KV cache as a
`[layers, 2, tokens, channels]` tensor.
