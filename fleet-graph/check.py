"""Check the numbers fleet-graph prints against the same formulas in Python (f64).

Reads the program's output on stdin. The model counts, the cost of six layouts and the layout of
every placement in the schedule are worked out again here from the architectures and the
formulas of cost.vx, written out a second time, and must agree to 1e-9.
"""

import sys

GIB = 1073741824.0
TERA, GIGA = 1e12, 1e9

# name: (hbm, hbm_bw, bf16, fp8, nvlink, nic)
SKU = {
    "A100-80": (80 * GIB, 2.039 * TERA, 312 * TERA, 0.0, 300 * GIGA, 25 * GIGA),
    "H100": (80 * GIB, 3.35 * TERA, 989 * TERA, 1979 * TERA, 450 * GIGA, 50 * GIGA),
    "H200": (141 * GIB, 4.8 * TERA, 989 * TERA, 1979 * TERA, 450 * GIGA, 50 * GIGA),
    "B200": (183359 * 1048576.0, 7.7 * TERA, 2250 * TERA, 4500 * TERA, 900 * GIGA, 50 * GIGA),
    "toy": (1e30, 1e12, 1e30, 0.0, 1e30, 1e30),
    "toy-flops": (1e30, 1e30, 1e15, 0.0, 1e30, 1e30),
}

MFU, MEM_EFF, COMM_EFF, LAYER_OVERHEAD, USABLE = 0.4, 0.75, 0.7, 0.00003, 0.9


class Model:
    def __init__(self, **kw):
        for name in ("lin_layers", "lin_heads", "lin_dim", "lin_conv", "topk_pos", "idx_heads",
                     "idx_dim", "gate", "latent", "ewb", "state_b"):
            kw.setdefault(name, 0)
        self.__dict__.update(kw)
        self.moe_layers = self.layers - self.dense_layers
        self.full = self.layers - self.lin_layers
        self.moe_dim = self.latent or self.hidden

    def attn(self):
        h = self.hidden
        if self.kind == "mla":
            p = (h * self.q_lora + self.q_lora * self.heads * (self.nope + self.rope)
                 + h * (self.kv_lora + self.rope) + self.kv_lora * self.heads * (self.nope + self.v)
                 + self.heads * self.v * h)
        else:
            p = h * self.heads * self.hd + 2 * h * self.kv_heads * self.hd + self.heads * self.hd * h
        if self.gate:
            p += self.heads * self.out_dim() * h
        if self.idx_heads:
            p += self.q_lora * self.idx_heads * self.idx_dim + h * self.idx_dim + h * self.idx_heads
        return p

    def lin(self):
        h, width = self.hidden, self.lin_heads * self.lin_dim
        return 5 * h * width + h * self.lin_heads + h * self.lin_dim + width * self.lin_dim

    def expert(self):
        return 3 * self.moe_dim * self.moe_inter

    def routed(self):
        return self.moe_layers * self.experts * self.expert()

    def per_moe(self):
        latent = 2 * self.hidden * self.latent if self.latent else 0
        return self.shared * 3 * self.hidden * self.moe_inter + self.hidden * self.experts + latent

    def attention(self):
        return self.full * self.attn() + self.lin_layers * self.lin()

    def total(self):
        dense = self.dense_layers * 3 * self.hidden * self.dense_inter
        return (self.attention() + dense + self.routed() + self.moe_layers * self.per_moe()
                + 2 * self.vocab * self.hidden)

    def layer_active(self):
        dense = self.dense_layers * 3 * self.hidden * self.dense_inter
        return self.attention() + dense + self.moe_layers * (self.topk * self.expert() + self.per_moe())

    def active(self):
        return self.layer_active() + self.vocab * self.hidden

    def active_routed(self):
        return self.moe_layers * self.topk * self.expert()

    def resident(self):
        return self.total() - self.routed() - self.vocab * self.hidden

    def dense_part(self):
        return self.total() - self.routed()

    def kv_elems(self):
        if self.kind == "mla":
            return self.full * (self.kv_lora + self.rope + self.idx_dim)
        return self.full * 2 * self.kv_heads * self.hd

    def index_elems(self):
        return self.full * self.idx_dim

    def state_bytes(self):
        d = self.lin_dim
        return self.lin_layers * self.lin_heads * (d * d + 3 * d * (self.lin_conv - 1)) * self.state_b

    def read_positions(self, s):
        return min(s, self.topk_pos) if self.topk_pos else s

    def causal_pairs(self, old, n):
        if not self.topk_pos:
            fresh = n - old
            return fresh * old + fresh * fresh / 2.0
        k = self.topk_pos

        def to(x):
            return x * x / 2.0 if x <= k else k * k / 2.0 + k * (x - k)
        return to(n) - to(old)

    def lin_flops(self, decode):
        d = self.lin_dim
        return self.lin_heads * (8.0 * d * d + (0.0 if decode else 4.0 * 64.0 * d))

    def index_flops(self):
        return 2.0 * self.idx_heads * self.idx_dim

    def pair(self, decode):
        if self.kind == "mla":
            if decode:
                return 2 * self.heads * (2 * self.kv_lora + self.rope)
            return 2 * self.heads * (self.nope + self.rope + self.v)
        return 4 * self.heads * self.hd

    def out_dim(self):
        return self.v if self.kind == "mla" else self.hd


DS = Model(kind="mla", layers=61, dense_layers=3, hidden=7168, vocab=129280, heads=128, q_lora=1536,
           kv_lora=512, nope=128, rope=64, v=128, dense_inter=18432, experts=256, topk=8, shared=1, moe_inter=2048)
GLM = Model(kind="gqa", layers=92, dense_layers=3, hidden=5120, vocab=151552, heads=96, kv_heads=8, hd=128,
            dense_inter=12288, experts=160, topk=8, shared=1, moe_inter=1536)
# From moonshotai/Kimi-K3.1-Pro: config.json and the tensor shapes of the checkpoint.
KIMI = Model(kind="mla", layers=93, dense_layers=1, hidden=7168, vocab=163840, heads=96, q_lora=1536,
             kv_lora=512, nope=128, rope=64, v=128, dense_inter=33792, experts=896, topk=16, shared=2,
             moe_inter=3072, lin_layers=69, lin_heads=96, lin_dim=128, lin_conv=4, topk_pos=2048,
             idx_heads=32, idx_dim=128, gate=1, latent=3584, ewb=17 / 32, state_b=4.0)
# Not a real model: a small one with no experts.
DENSE = Model(kind="gqa", layers=32, dense_layers=32, hidden=4096, vocab=32000, heads=32, kv_heads=8, hd=128,
              dense_inter=14336, experts=0, topk=0, shared=0, moe_inter=0)


class Dep:
    def __init__(self, sku, domains, gpd, dp, cp, wb, kb, cross, lat, tp=1):
        self.hbm, self.bw, self.bf16, self.fp8, self.nvl, self.nic = SKU[sku]
        self.domains, self.gpd, self.dp, self.cp, self.wb, self.kb = domains, gpd, dp, cp, wb, kb
        self.cross, self.lat, self.tp = cross, lat, tp
        self.g = domains * gpd
        self.att = tp if dp == 1 else self.g

    def peak(self):
        return self.fp8 if self.wb <= 1.0 and self.fp8 > 0 else self.bf16

    def group_bw(self):
        return self.nvl * COMM_EFF if self.domains == 1 else min(self.nvl, self.cross) * COMM_EFF


def expert_wb(m, d):
    return m.ewb if m.ewb > 0 else d.wb


def expert_peak(m, d):
    return d.fp8 if expert_wb(m, d) <= 1.0 and d.fp8 > 0 else d.bf16


def compute_time(m, d, active, tokens, attn):
    if m.ewb == 0:
        return (2.0 * active * tokens / d.g + attn) / (d.peak() * MFU)
    routed = 2.0 * m.active_routed() * tokens / d.g
    rest = 2.0 * (active - m.active_routed()) * tokens / d.g + attn
    return rest / (d.peak() * MFU) + routed / (expert_peak(m, d) * MFU)


def seqs_per_group(d, b):
    if d.dp == 1:
        groups = d.g // (d.cp * d.tp)
        return (b + groups - 1) // groups
    return b


def split(d):
    return d.tp if d.dp == 1 else d.g // d.cp


def kv_shard(m, d):
    if m.kind == "mla":
        return d.cp
    return d.cp * min(split(d), m.kv_heads)


def state_per_gpu(m, d):
    if not m.lin_layers:
        return 0.0
    return m.state_bytes() / (d.cp * min(split(d), m.lin_heads))


def weight_bytes(m, d):
    return m.routed() * expert_wb(m, d) / d.g + m.dense_part() * d.wb / d.att


def kv_bytes(m, d, b, s):
    return seqs_per_group(d, b) * (s * m.kv_elems() * d.kb / kv_shard(m, d) + state_per_gpu(m, d))


def kv_read(m, d, b, s):
    idx = m.index_elems()
    cache = (m.read_positions(s) * (m.kv_elems() - idx) + s * idx) * d.kb / kv_shard(m, d)
    return seqs_per_group(d, b) * (cache + 2.0 * state_per_gpu(m, d))


def touched(m, tokens):
    if m.experts == 0:
        return 0.0
    return m.experts * (1.0 - (1.0 - m.topk / m.experts) ** tokens)


def all_to_all(m, d, tokens):
    per_gpu = tokens / d.g
    dispatch = 1.0 if expert_wb(m, d) <= 1.0 else 2.0
    nbytes = per_gpu * m.topk * m.moe_dim * (dispatch + 2.0)
    local = nbytes * (d.gpd - 1) / d.g / (d.nvl * COMM_EFF)
    if d.domains == 1:
        return local
    remote = nbytes * (d.g - d.gpd) / d.g / (d.cross * COMM_EFF)
    return max(local, remote) + 2.0 * d.lat


def all_reduce(d, nbytes):
    t = 2.0 * (d.g - 1.0) / d.g * nbytes / d.group_bw()
    return t + 2.0 * d.lat if d.domains > 1 else t


def group_all_reduce(d, nbytes):
    ring = 2.0 * (d.tp - 1.0) / d.tp * nbytes
    if d.tp <= d.gpd:
        return ring / (d.nvl * COMM_EFF)
    return ring / d.group_bw() + 2.0 * d.lat


def attn_flops(m, s):
    full = m.full * (m.read_positions(s) * m.pair(True) + s * m.index_flops())
    return full + m.lin_layers * m.lin_flops(True)


def decode_step(m, d, b, s, t=1.0):
    tok = b * t
    routed_read = m.moe_layers * touched(m, tok) / d.g * m.expert() * expert_wb(m, d)
    resident = m.resident() * d.wb / d.att
    read = kv_read(m, d, b, s) if (m.topk_pos or m.lin_layers) else kv_bytes(m, d, b, s)
    mem = (routed_read + resident + read) / (d.bw * MEM_EFF)
    if d.dp == 1:
        attn = seqs_per_group(d, b) * t * attn_flops(m, s) / d.cp / d.tp
    else:
        attn = tok * attn_flops(m, s) / d.g
    comp = compute_time(m, d, m.active(), tok, attn)
    comm = m.moe_layers * all_to_all(m, d, tok)
    if d.dp == 0:
        comm += m.layers * all_reduce(d, tok * m.hidden * 2.0)
    if d.dp == 1 and d.tp > 1:
        comm += m.layers * group_all_reduce(d, seqs_per_group(d, b) * t * m.hidden * 2.0)
    if d.cp > 1:
        partial = seqs_per_group(d, b) * t * m.heads * (m.out_dim() + 2) * 4.0
        comm += m.full * ((d.cp - 1) / d.cp * partial / d.group_bw() + 2.0 * d.lat)
    return max(mem, comp) + comm + m.layers * LAYER_OVERHEAD


def prefill_time(m, d, n, hit=0.0):
    fresh = n * (1.0 - hit)
    old = n - fresh
    full = m.causal_pairs(old, n) * m.pair(False) + (fresh * old + fresh * fresh / 2.0) * m.index_flops()
    attn = (m.full * full + fresh * m.lin_layers * m.lin_flops(False)) / d.g
    comp = compute_time(m, d, m.layer_active(), fresh, attn)
    mem = (m.routed() * expert_wb(m, d) / d.g + m.resident() * d.wb / d.att) / (d.bw * MEM_EFF)
    comm = m.moe_layers * all_to_all(m, d, fresh)
    if d.dp == 0:
        comm += m.layers * all_reduce(d, fresh * m.hidden * 2.0)
    if d.dp == 1 and d.tp > 1:
        comm += m.layers * group_all_reduce(d, fresh * d.tp / d.g * m.hidden * 2.0)
    kv_layer = fresh * m.kv_elems() / m.full * d.kb
    comm += m.full * ((d.g - 1.0) / d.g * kv_layer / d.group_bw() + 2.0 * d.lat)
    return max(mem, comp) + comm + m.layers * LAYER_OVERHEAD


# The services of the test, by the tag of the placement lines: model, prompt, output, the target
# for a token and for the first token. All have a largest batch of 1024.
SERVICES = {
    "placed": {0: (DS, 8192, 1024, 0.05, 5.0, 1.0, 1.0, 0.0), 1: (GLM, 32768, 512, 0.05, 10.0, 1.0, 1.0, 0.0)},
    "pooled": {0: (DS, 32768, 512, 0.06, 0.5, 1.0, 1.0, 0.0)},
    # speculative decoding (2 tokens a step, 1.8 given) and half of each prompt cached
    "spec0": {0: (DS, 8192, 1024, 0.03, 5.0, 2.0, 1.8, 0.5)},
    "spec1": {0: (DS, 8192, 1024, 0.03, 5.0, 2.0, 1.8, 0.5)},
    # the chat and coding calls of examples/campus.vx
    "campus": {0: (KIMI, 1300, 572, 0.03, 0.9, 1.0, 1.0, 0.3), 1: (KIMI, 32768, 4000, 0.1, 30.0, 1.0, 1.0, 0.635)},
}
BMAX = {"campus": 4096}

want = {
    "models": [DS.total(), DS.active(), GLM.total()],
    "models_glm": [GLM.active(), DS.kv_elems(), GLM.kv_elems()],
}
toy = Dep("toy", 1, 8, 1, 1, 1.0, 1.0, 0.0, 0.0)
toyf = Dep("toy-flops", 1, 8, 1, 1, 2.0, 2.0, 0.0, 0.0)
want["cost_toy"] = [decode_step(DS, toy, 1, 1000), prefill_time(DS, toyf, 1000), prefill_time(DS, toyf, 1000)]
n72 = Dep("B200", 1, 72, 1, 1, 1.0, 1.0, 0.0, 0.0)
want["cost_nvl72"] = [weight_bytes(DS, n72), decode_step(DS, n72, 512, 8192), prefill_time(DS, n72, 8192)]
two = Dep("H200", 2, 8, 1, 1, 1.0, 1.0, 50e9, 2e-6)
want["cost_two_nodes"] = [weight_bytes(DS, two), decode_step(DS, two, 256, 8192), prefill_time(DS, two, 8192)]
tg = Dep("H200", 1, 8, 0, 1, 2.0, 2.0, 0.0, 0.0)
want["cost_tp_glm"] = [weight_bytes(GLM, tg), decode_step(GLM, tg, 32, 8192), prefill_time(GLM, tg, 8192)]
d8 = Dep("H100", 1, 8, 0, 1, 2.0, 2.0, 0.0, 0.0)
want["cost_dense"] = [weight_bytes(DENSE, d8), decode_step(DENSE, d8, 1, 1000), prefill_time(DENSE, d8, 1000)]
cut = Dep("B200", 1, 72, 1, 8, 1.0, 1.0, 0.0, 0.0)
want["cost_cp8"] = [kv_bytes(DS, cut, 18, 1000000), decode_step(DS, cut, 18, 200000), prefill_time(DS, cut, 200000)]


kd = Dep("B200", 1, 32, 1, 1, 2.0, 1.0, 0.0, 0.0, tp=8)
want["models_kimi"] = [KIMI.total(), KIMI.active(), KIMI.kv_elems()]
want["kimi_layers"] = [KIMI.attn(), KIMI.lin(), KIMI.state_bytes()]
want["kimi_reads"] = [kv_read(KIMI, kd, 4, 1000), kv_read(KIMI, kd, 4, 100000), kv_bytes(KIMI, kd, 4, 100000)]
want["cost_kimi_slice"] = [weight_bytes(KIMI, kd), decode_step(KIMI, kd, 256, 34768), prefill_time(KIMI, kd, 32768, 0.635)]
kt = Dep("B200", 1, 72, 0, 1, 2.0, 2.0, 0.0, 0.0)
want["cost_kimi_tp"] = [weight_bytes(KIMI, kt), decode_step(KIMI, kt, 64, 2000), prefill_time(KIMI, kt, 1300, 0.3)]
kr = Dep("B200", 2, 72, 1, 1, 2.0, 1.0, 50e9, 4e-6, tp=2)
want["cost_kimi_racks"] = [kv_read(KIMI, kr, 3000, 34768), decode_step(KIMI, kr, 3000, 34768), prefill_time(KIMI, kr, 32768, 0.635)]


want["cost_spec"] = [decode_step(GLM, tg, 32, 8192, 2.0), decode_step(DS, cut, 18, 200000, 2.0), prefill_time(GLM, tg, 8192, 0.25)]


def pp_send(m, d, mb, t):
    return mb * t * m.hidden * 2.0 / d.g / (d.cross * COMM_EFF) + d.lat


def pp_tpot(m, d, pp, micro, b, s, t=1.0):
    mb = -(-b // micro)
    return max(micro, pp) * (decode_step(m, d, mb, s, t) / pp + pp_send(m, d, mb, t))


h200n = Dep("H200", 1, 8, 1, 1, 1.0, 1.0, 50e9, 6e-6)
h100n = Dep("H100", 1, 8, 1, 1, 1.0, 1.0, 50e9, 6e-6)
want["pipeline"] = [pp_tpot(DS, h200n, 2, 4, 1024, 8192), pp_tpot(DS, h100n, 4, 2, 512, 32768, 2.0), pp_send(DS, h100n, 33, 2.0)]


def close(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300)


failed = 0
seen = set()
fmt_seen = False
placed = 0
for line in sys.stdin:
    name, _, rest = line.partition(": ")
    if name in SERVICES:
        f = rest.split()
        svc, role, sku = int(f[0]), int(f[1]), f[2]
        domains, gpd, dp, cp = (int(v) for v in f[3:7])
        wb, kb, cross, lat = (float(v) for v in f[7:11])
        batch, step, ttft, xfer, xnic, xs, xlat = int(f[11]), float(f[12]), float(f[13]), float(f[14]), float(f[15]), int(f[16]), float(f[17])
        tp = int(f[18]) if len(f) > 18 else 1
        m, prompt, out, slo_tpot, slo_ttft, spec_t, spec_acc, hit = SERVICES[name][svc]
        bmax = BMAX.get(name, 1024)
        dep = Dep(sku, domains, gpd, dp, cp, wb, kb, cross, lat, tp)
        placed += 1
        ctx = prompt + out

        def ok(b):
            return (weight_bytes(m, dep) + kv_bytes(m, dep, b, ctx) <= USABLE * dep.hbm
                    and decode_step(m, dep, b, prompt + out // 2, spec_t) / spec_acc <= slo_tpot)

        if role in (0, 2):
            # The step is priced again, and the batch is the largest that fits and meets the target.
            want_step = decode_step(m, dep, batch, prompt + out // 2, spec_t) / spec_acc
            if not close(step, want_step):
                print(f"FAIL: decode step {step} of {line.strip()} is {want_step} in Python")
                failed += 1
            if not ok(batch) or (batch < bmax and ok(batch + 1)):
                print(f"FAIL: batch {batch} is not the largest that fits and meets the target ({line.strip()})")
                failed += 1
        if role == 0:
            want_ttft = prefill_time(m, dep, prompt, hit)
            if not close(ttft, want_ttft):
                print(f"FAIL: first token {ttft} of {line.strip()} is {want_ttft} in Python")
                failed += 1
        if role == 1:
            # Prefill plus the transfer of the prompt's cache over the slower NIC of the two sides, as
            # many GPUs in parallel as the smaller side has.
            nic = min(dep.nic, xnic)
            streams = min(dep.g, xs)
            want_xfer = (prompt * m.kv_elems() * dep.kb + m.state_bytes()) / (nic * streams) + xlat
            want_ttft = prefill_time(m, dep, prompt, hit) + want_xfer
            if not (close(xfer, want_xfer) and close(ttft, want_ttft)):
                print(f"FAIL: prefill replica {line.strip()} is priced {want_xfer} and {want_ttft} in Python")
                failed += 1
            if weight_bytes(m, dep) + kv_bytes(m, dep, 1, prompt) > USABLE * dep.hbm or want_ttft > slo_ttft:
                print(f"FAIL: prefill replica {line.strip()} does not fit or is late")
                failed += 1
        continue
    if name == "fmt":
        got = rest.split()
        want_fmt = [f"{3.14159:.2f}", f"{2.5:.1f}", f"{0.0004:.2f}", f"{123456.789:.2f}", f"{7.0:.0f}", f"{-1.234:.1f}", f"{99.6:.0f}"]
        formatted = got
        if got != want_fmt:
            print(f"FAIL: print_f printed {got}, Python formats {want_fmt}")
            failed += 1
        fmt_seen = True
        continue
    if name not in want:
        continue
    seen.add(name)
    got = [float(v) for v in rest.split()]
    if len(got) != 3 or not all(close(a, b) for a, b in zip(got, want[name])):
        print(f"FAIL: {name} printed {got}, Python gives {want[name]}")
        failed += 1
for name in want.keys() - seen:
    print(f"FAIL: no {name} line")
    failed += 1
if not fmt_seen:
    print("FAIL: no fmt line")
    failed += 1
if placed == 0:
    print("FAIL: no placements printed")
    failed += 1
if failed:
    sys.exit(1)
print("ok: Python prices the same layouts and placements")
