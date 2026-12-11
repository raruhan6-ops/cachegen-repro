"""
A small GPT-style decoder with an explicit, externally loadable KV cache.

The two interfaces CacheGen needs (Section 6 of the paper) are exposed directly:
    calculate_kv(tokens[, past_kv])   -> KV cache       (prefill only)
    forward(tokens, past_kv=KV cache) -> logits         (generate while skipping prefill of the context)

KV cache layout used everywhere in this repo:  float32 tensor of shape [L, 2, T, C]
    L = layers, 2 = (K, V), T = tokens, C = channels (= n_head * head_dim = d_model)
"""
import math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CG_DATA", os.path.join(HERE, "data"))
CKPT = os.path.join(HERE, "tinygpt.pt")
TOK = os.path.join(HERE, "bpe.json")


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.q, s.k, s.v, s.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x, past=None):
        """x: [B, Tn, d]; past: None or (K, V) each [B, Tp, d]. Returns x, (K_new, V_new)."""
        B, Tn, d = x.shape
        y = s.ln1(x)
        q, k_new, v_new = s.q(y), s.k(y), s.v(y)
        k, v = (k_new, v_new) if past is None else (torch.cat([past[0], k_new], 1), torch.cat([past[1], v_new], 1))
        Tt = k.shape[1]
        sp = lambda t: t.view(B, -1, s.h, d // s.h).transpose(1, 2)
        # causal mask: new token i (absolute position Tp+i) may attend to positions <= Tp+i
        mask = torch.ones(Tn, Tt, dtype=torch.bool, device=x.device).tril(diagonal=Tt - Tn)
        a = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), attn_mask=mask)
        x = x + s.o(a.transpose(1, 2).reshape(B, Tn, d))
        x = x + s.mlp(s.ln2(x))
        return x, (k_new, v_new)


class TinyGPT(nn.Module):
    def __init__(s, vocab=4096, d=128, n_layer=6, n_head=4, block=1024):
        super().__init__()
        s.cfg = dict(vocab=vocab, d=d, n_layer=n_layer, n_head=n_head, block=block)
        s.tok, s.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        s.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        s.lnf = nn.LayerNorm(d)
        s.head = nn.Linear(d, vocab, bias=False)
        s.head.weight = s.tok.weight  # weight tying
        s.apply(s._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(s, idx, past_kv=None, return_kv=False):
        """idx: [B, Tn]. past_kv: [L, 2, Tp, C] (shared across batch) or None."""
        B, Tn = idx.shape
        Tp = 0 if past_kv is None else past_kv.shape[2]
        x = s.tok(idx) + s.pos(torch.arange(Tp, Tp + Tn, device=idx.device))
        new = []
        for l, blk in enumerate(s.blocks):
            past = None if past_kv is None else (past_kv[l, 0].expand(B, -1, -1), past_kv[l, 1].expand(B, -1, -1))
            x, kv = blk(x, past)
            if return_kv:
                new.append(torch.stack([kv[0][0], kv[1][0]]))
        logits = s.head(s.lnf(x))
        return (logits, torch.stack(new)) if return_kv else logits

    @torch.no_grad()
    def calculate_kv(s, tokens, past_kv=None):
        """Prefill. tokens: 1-D LongTensor. Returns KV cache [L, 2, T, C] of *these* tokens."""
        return s.forward(tokens[None], past_kv, return_kv=True)[1]


def get_tokenizer():
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    if os.path.exists(TOK):
        return Tokenizer.from_file(TOK)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train([os.path.join(DATA, "train.txt")], trainers.BpeTrainer(
        vocab_size=4096, special_tokens=["<unk>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(TOK)
    return tok


def load_ids(split):
    cache = os.path.join(DATA, split + ".ids.pt")
    if not os.path.exists(cache):
        tok = get_tokenizer()
        lines = open(os.path.join(DATA, split + ".txt"), encoding="utf8").read().split("\n")
        ids = [i for enc in tok.encode_batch(lines) for i in enc.ids + [tok.token_to_id("Ċ") or 0]]
        torch.save(torch.tensor(ids, dtype=torch.long), cache)
    return torch.load(cache)


def load_model():
    ck = torch.load(CKPT)
    m = TinyGPT(**ck["cfg"])
    m.load_state_dict(ck["sd"])
    return m.eval()


def train(steps=1300, batch=4, lr=1.5e-3, **cfg):
    """Step-based schedule, checkpointed every 100 steps so that an interrupted run can resume."""
    torch.manual_seed(0)
    tr, va = load_ids("train"), load_ids("valid")
    m = TinyGPT(**cfg)
    T = m.cfg["block"]
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.05)
    step, part = 0, CKPT + ".part"
    if os.path.exists(part):
        ck = torch.load(part)
        m.load_state_dict(ck["sd"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        torch.manual_seed(step)
    print("params: %.2fM  train tokens: %.2fM  resume at step %d" % (
        sum(p.numel() for p in m.parameters()) / 1e6, len(tr) / 1e6, step), flush=True)

    def get(d, b):
        i = torch.randint(0, len(d) - T - 1, (b,))
        return torch.stack([d[j:j + T] for j in i]), torch.stack([d[j + 1:j + T + 1] for j in i])

    t0 = time.time()
    while step < steps:
        for g in opt.param_groups:  # warmup + cosine
            g["lr"] = lr * min(1, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        x, y = get(tr, batch)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        step += 1
        if step % 50 == 0:
            print("step %d  %.0fs  loss %.3f" % (step, time.time() - t0, loss.item()), flush=True)
        if step % 100 == 0:
            torch.save(dict(sd=m.state_dict(), opt=opt.state_dict(), step=step), part + ".tmp")
            os.replace(part + ".tmp", part)
    m.eval()
    with torch.no_grad():
        torch.manual_seed(1)
        vl = sum(F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item() for x, y in (get(va, 8) for _ in range(6))) / 6
    print("done: %d steps, valid loss %.3f, valid ppl %.1f" % (step, vl, math.exp(vl)), flush=True)
    torch.save(dict(cfg=m.cfg, sd=m.state_dict(), steps=step, valid_ppl=math.exp(vl)), CKPT)


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count())
    train(steps=int(sys.argv[1]) if len(sys.argv) > 1 else 1300)
