"""Adversarial evaluation: unconstrained FGSM / multi-start PGD (mathematical upper bound) and the
Protocol-Semantic Constrained Attack (PSCA) driven by a machine-readable feature-semantic contract."""
import json, os
import numpy as np, torch

# ----------------------------------------------------------------------------- feature-semantic contract
# class: immutable | mutable_continuous | mutable_count | derived ; direction: +1 increase only, 0 both
CONTRACT_SPEC = {
    "Header_Length":   dict(cls="mutable_continuous", unit="bytes (window mean)", lo="original", hi=60, direction=+1, weight=2.0,
                            note="IP/TCP options can only add header bytes"),
    "Protocol Type":   dict(cls="immutable", unit="IANA protocol number", note="defines the attack transport"),
    "Time_To_Live":    dict(cls="mutable_continuous", unit="hops (window mean)", lo=1, hi=255, direction=0, weight=1.0,
                            note="initial TTL is sender-controlled; immutable when no IP header (TTL = 0)"),
    "Rate":            dict(cls="derived", unit="packets/s", parents=["IAT"], repair="Rate' = Rate * IAT / IAT' (uniform time dilation)"),
    "fin_flag_number": dict(cls="immutable", unit="fraction of packets", note="attack-defining TCP flag"),
    "syn_flag_number": dict(cls="immutable", unit="fraction of packets", note="attack-defining TCP flag"),
    "rst_flag_number": dict(cls="immutable", unit="fraction of packets", note="attack-defining TCP flag"),
    "psh_flag_number": dict(cls="mutable_count", unit="packets with PSH / window size", lo=0, hi="TCP packets in window", direction=0, weight=3.0,
                            note="integer packet count; fraction recomputed as count / window size"),
    "ack_flag_number": dict(cls="mutable_count", unit="packets with ACK / window size", lo=0, hi="TCP packets in window", direction=0, weight=3.0,
                            note="integer packet count; fraction recomputed as count / window size"),
    "Min":             dict(cls="mutable_continuous", unit="bytes", lo="original", hi="AVG'", direction=+1, weight=1.5, note="payload padding only"),
    "Max":             dict(cls="mutable_continuous", unit="bytes", lo="original", hi="training maximum", direction=+1, weight=1.5, note="payload padding only"),
    "AVG":             dict(cls="mutable_continuous", unit="bytes", lo="original", hi="Max'", direction=+1, weight=1.5, note="payload padding only"),
    "Std":             dict(cls="mutable_continuous", unit="bytes", lo=0, hi="Bhatia-Davis bound sqrt((Max'-AVG')(AVG'-Min') n/(n-1))", direction=0, weight=2.0,
                            note="must remain attainable given Min', AVG', Max'"),
    "Tot size":        dict(cls="derived", unit="bytes", parents=["AVG"], repair="Tot size' = AVG'"),
    "IAT":             dict(cls="mutable_continuous", unit="seconds (window mean)", lo="0.5 x original", hi="2 x original", direction=0, weight=1.0,
                            note="send timing is attacker-controlled; bounded to preserve attack intensity; immutable when IAT = 0"),
    "Variance":        dict(cls="derived", unit="bytes^2", parents=["Std"], repair="Variance' = Std'^2"),
}
for _f in ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC",
           "ece_flag_number", "cwr_flag_number"]:
    CONTRACT_SPEC[_f] = dict(cls="immutable", unit="fraction of packets", note="protocol/application context of the attack")
for _f in ["Number", "Tot sum", "ack_count", "syn_count", "fin_count", "rst_count"]:
    CONTRACT_SPEC[_f] = dict(cls="excluded_leakage", unit="-", note="encodes the capture-processing window size (10 vs 100 packets)")

BASE = ["Header_Length", "Time_To_Live", "IAT", "Min", "Max", "AVG", "Std", "psh_flag_number", "ack_flag_number"]
DERIVED = ["Rate", "Tot size", "Variance"]


class Contract:
    def __init__(self, panel, prep):
        self.panel = list(panel); self.ix = {f: i for i, f in enumerate(panel)}
        self.base = [f for f in BASE if f in self.ix]; self.bidx = torch.tensor([self.ix[f] for f in self.base])
        self.mn = torch.tensor(prep.mn, dtype=torch.float64); self.rg = torch.tensor(prep.rg, dtype=torch.float64)
        self.w_expert = torch.tensor([CONTRACT_SPEC[f]["weight"] for f in self.base], dtype=torch.float64)
        self.w_equal = torch.ones(len(self.base), dtype=torch.float64)
        self.inc_only = torch.tensor([CONTRACT_SPEC[f]["direction"] == 1 for f in self.base])
        self.bpos = {f: j for j, f in enumerate(self.base)}
        self.hi_max = float(prep.mn[self.ix["Max"]] + prep.rg[self.ix["Max"]])

    def raw(self, x, f): return x[:, self.ix[f]] * self.rg[self.ix[f]] + self.mn[self.ix[f]]
    def scl(self, r, f): return (r - self.mn[self.ix[f]]) / self.rg[self.ix[f]]

    def mutable_mask(self, x0, num):
        """Per-record mutability of each base feature (context-dependent immutability)."""
        m = torch.ones(len(x0), len(self.base), dtype=torch.bool)
        tcp = torch.round(self.raw(x0, "TCP") * num)
        m[:, self.bpos["Time_To_Live"]] = self.raw(x0, "Time_To_Live") > 0
        m[:, self.bpos["Header_Length"]] = self.raw(x0, "Header_Length") > 0
        m[:, self.bpos["IAT"]] = self.raw(x0, "IAT") > 0
        m[:, self.bpos["Std"]] = num >= 2
        m[:, self.bpos["psh_flag_number"]] = tcp > 0
        m[:, self.bpos["ack_flag_number"]] = tcp > 0
        return m

    def build(self, x0, delta, num, eps, support=None):
        """Type / range / direction / sparsity / dependency projection followed by deterministic repair.
        x0: (N,d) scaled float64; delta: (N,|base|) proposed change of base features in scaled units."""
        mm = self.mutable_mask(x0, num)
        d = torch.clamp(delta, -eps, eps)
        d = torch.where(self.inc_only.unsqueeze(0), torch.clamp(d, min=0.0), d)
        d = d * mm
        if support is not None: d = d * support
        R0 = lambda f: self.raw(x0, f)
        dr = lambda f: d[:, self.bpos[f]] * self.rg[self.ix[f]]
        new = {}
        hl0 = R0("Header_Length"); new["Header_Length"] = torch.minimum(hl0 + dr("Header_Length"), torch.clamp(hl0, min=60.0))
        ttl0 = R0("Time_To_Live")
        new["Time_To_Live"] = torch.where(ttl0 > 0, torch.clamp(ttl0 + dr("Time_To_Live"), 1.0, 255.0), ttl0)
        iat0 = R0("IAT"); iat = torch.maximum(torch.minimum(iat0 + dr("IAT"), 2 * iat0), 0.5 * iat0); new["IAT"] = iat
        mx0, av0, mi0 = R0("Max"), R0("AVG"), R0("Min")
        mx = torch.minimum(mx0 + dr("Max"), torch.clamp(mx0, min=self.hi_max))
        av = torch.minimum(av0 + dr("AVG"), mx); mi = torch.minimum(mi0 + dr("Min"), av)
        new["Max"], new["AVG"], new["Min"] = mx, av, mi
        n = torch.clamp(num, min=2.0)
        bound = torch.sqrt(torch.clamp((mx - av) * (av - mi), min=0.0) * n / (n - 1))
        sd0 = R0("Std"); sd = torch.maximum(torch.minimum(sd0 + dr("Std"), torch.maximum(bound, sd0 * 0)), sd0 * 0)
        sd = torch.where(dr("Std") == 0, sd0, sd); new["Std"] = sd          # untouched unless selected
        tcp = torch.round(R0("TCP") * num)
        for f in ("psh_flag_number", "ack_flag_number"):
            c0 = torch.round(R0(f) * num); raw_dc = dr(f) * num
            dc = raw_dc + (torch.trunc(raw_dc) - raw_dc).detach()            # integer step, straight-through
            c = torch.maximum(torch.minimum(c0 + dc, torch.maximum(tcp, c0)), c0 * 0)
            new[f] = torch.where(dc == 0, R0(f), c / num)
        x = x0.clone()
        for f, r in new.items(): x[:, self.ix[f]] = torch.where(r == R0(f), x0[:, self.ix[f]], self.scl(r, f))
        if "Rate" in self.ix:
            rate0 = R0("Rate"); rate = torch.where(iat0 > 0, rate0 * iat0 / torch.clamp(iat, min=1e-300), rate0)
            x[:, self.ix["Rate"]] = torch.where(iat == iat0, x0[:, self.ix["Rate"]], self.scl(rate, "Rate"))
        if "Variance" in self.ix:
            x[:, self.ix["Variance"]] = torch.where(sd == sd0, x0[:, self.ix["Variance"]], self.scl(sd ** 2, "Variance"))
        if "Tot size" in self.ix:
            x[:, self.ix["Tot size"]] = torch.where(av == av0, x0[:, self.ix["Tot size"]], self.scl(av, "Tot size"))
        return x

    def cost(self, x0, x1, w=None):
        w = self.w_expert if w is None else w
        return ((x1[:, self.bidx] - x0[:, self.bidx]).abs() * w).sum(1)

    # ---- independent semantic validator (label-independent) -------------------------------------------
    def validate(self, x0, x1, num, eps, k, tol=1e-7, detail=False):
        """Returns per-record validity (and per-rule violation flags). k=None disables the sparsity rule."""
        x0 = torch.as_tensor(x0, dtype=torch.float64); x1 = torch.as_tensor(x1, dtype=torch.float64)
        num = torch.as_tensor(num, dtype=torch.float64)
        R0 = lambda f: self.raw(x0, f); R1 = lambda f: self.raw(x1, f)
        rel = lambda a, b: (a - b).abs() <= 1e-6 * torch.clamp(b.abs(), min=1.0) + 1e-9
        ch = (x1 - x0).abs() > 0
        mut = set(self.base) | set(f for f in DERIVED if f in self.ix)
        imm = torch.tensor([f not in mut for f in self.panel])
        mm = self.mutable_mask(x0, num)
        v = {}
        v["immutability"] = (ch & imm.unsqueeze(0)).any(1) | (ch[:, self.bidx] & ~mm).any(1)
        v["linf"] = (x1 - x0).abs().max(1).values > eps + tol
        v["nonnegativity"] = ((x1 * self.rg + self.mn) < -1e-9).any(1)
        n = torch.clamp(num, min=2.0)
        rng_bad = (R1("Time_To_Live") > 255 + 1e-6) | ((R0("Time_To_Live") > 0) & (R1("Time_To_Live") < 1 - 1e-6))
        rng_bad |= R1("Header_Length") > torch.clamp(R0("Header_Length"), min=60.0) + 1e-6
        rng_bad |= (R1("IAT") > 2 * R0("IAT") * (1 + 1e-6) + 1e-12) | (R1("IAT") < 0.5 * R0("IAT") * (1 - 1e-6) - 1e-12)
        rng_bad |= R1("Max") > torch.clamp(R0("Max"), min=self.hi_max) + 1e-6
        v["range"] = rng_bad
        dirn = torch.zeros(len(x0), dtype=torch.bool)
        for f in self.base:
            if CONTRACT_SPEC[f]["direction"] == 1: dirn |= R1(f) < R0(f) - 1e-6 * torch.clamp(R0(f).abs(), min=1.0)
        v["direction"] = dirn
        integ = torch.zeros(len(x0), dtype=torch.bool); tcp = torch.round(R0("TCP") * num)
        for f in ("psh_flag_number", "ack_flag_number"):
            c = R1(f) * num; integ |= (c - torch.round(c)).abs() > 1e-6
        v["integer_type"] = integ
        dep = (R1("Min") > R1("AVG") + 1e-6) | (R1("AVG") > R1("Max") + 1e-6)
        bound = torch.sqrt(torch.clamp((R1("Max") - R1("AVG")) * (R1("AVG") - R1("Min")), min=0.0) * n / (n - 1))
        touched = torch.zeros(len(x0), dtype=torch.bool)
        for f in ("Min", "AVG", "Max", "Std"): touched |= ch[:, self.ix[f]]
        dep |= touched & (R1("Std") > bound * (1 + 1e-6) + 1e-6)
        for f in ("psh_flag_number", "ack_flag_number"):
            dep |= torch.round(R1(f) * num) > torch.maximum(tcp, torch.round(R0(f) * num)) + 1e-6
        if "Variance" in self.ix: dep |= ~rel(R1("Variance"), R1("Std") ** 2)
        if "Tot size" in self.ix: dep |= ~rel(R1("Tot size"), R1("AVG"))
        if "Rate" in self.ix:
            ok = R0("IAT") > 0
            dep |= ok & ~rel(R1("Rate") * R1("IAT"), R0("Rate") * R0("IAT"))
            dep |= ~ok & (R1("Rate") != R0("Rate"))
        v["dependency"] = dep
        nb = ch[:, self.bidx].sum(1)
        v["sparsity"] = (nb > k) if k is not None else torch.zeros(len(x0), dtype=torch.bool)
        valid = ~torch.stack(list(v.values())).any(0)
        return (valid, v) if detail else valid

    def to_json(self, path):
        spec = {f: dict(CONTRACT_SPEC[f], in_model_panel=f in self.ix) for f in CONTRACT_SPEC}
        json.dump(dict(version="1.0-provisional (single analyst; independent dual expert review pending)",
                       base_features=self.base, derived=DERIVED, features=spec), open(path, "w"), indent=1)


# ----------------------------------------------------------------------------- unconstrained attacks
def _grad(model, x):
    x = x.clone().requires_grad_(True); z = model(x); g, = torch.autograd.grad(z.sum(), x)
    return g, z.detach()


def fgsm(model, x, eps):
    """Single-step targeted attack toward the benign class (equivalent to the untargeted attack for a binary logit)."""
    g, _ = _grad(model, x)
    return (x - eps * g.sign()).detach()


def pgd(model, x, eps, steps=40, restarts=5, seed=0):
    """Multi-start L_inf PGD (step = eps/5). Returns lowest-logit iterate overall and after the first start."""
    gen = torch.Generator().manual_seed(seed)
    best_z = torch.full((len(x),), np.inf); best_x = x.clone(); first_z = None
    for r in range(restarts):
        xa = x + (torch.rand(x.shape, generator=gen) * 2 - 1) * eps
        for _ in range(steps):
            g, z = _grad(model, xa)
            imp = z < best_z; best_z[imp] = z[imp]; best_x[imp] = xa[imp]
            xa = torch.minimum(torch.maximum(xa - (eps / 5) * g.sign(), x - eps), x + eps).detach()
        with torch.no_grad(): z = model(xa)
        imp = z < best_z; best_z[imp] = z[imp]; best_x[imp] = xa[imp]
        if r == 0: first_z = best_z.clone()
    return best_x, best_z, first_z


# ----------------------------------------------------------------------------- PSCA
def _topk_mask(score, k):
    if k >= score.shape[1]: return torch.ones_like(score, dtype=torch.bool)
    idx = score.topk(k, dim=1).indices; m = torch.zeros_like(score, dtype=torch.bool); m.scatter_(1, idx, True)
    return m


def psca_fast(model, C, x, num, eps, k=8, steps=5):
    """Lightweight constrained PGD used inside adversarial training (single start, no search)."""
    x0 = x.double(); num = num.double(); delta = torch.zeros(len(x), len(C.base), dtype=torch.float64)
    for _ in range(steps):
        delta.requires_grad_(True)
        z = model(C.build(x0, delta, num, eps).float()); g, = torch.autograd.grad(z.sum(), delta)
        delta = torch.clamp(delta.detach() - (eps / 2) * g.sign(), -eps, eps)
        delta = delta * _topk_mask(g.abs() * delta.abs(), k)
    xa = C.build(x0, delta, num, eps)
    ok = C.validate(x0, xa, num, eps, k)
    return torch.where(ok.unsqueeze(1), xa, x0).float().detach()


class Tracker:
    """Keeps, per record, the valid lowest-score candidate and the valid evading candidate of lowest semantic cost."""
    def __init__(self, C, x0, num, eps, k, thr, score_fn):
        self.C, self.x0, self.num, self.eps, self.k, self.thr, self.f = C, x0, num, eps, k, thr, score_fn
        n = len(x0)
        self.best_s = score_fn(x0); self.best_x = x0.clone()
        self.mc_cost = torch.full((n,), np.inf, dtype=torch.float64); self.mc_x = x0.clone()
        self.mc_delta = torch.zeros(n, len(C.base), dtype=torch.float64); self.n_cand = 0; self.n_invalid = 0
    def offer(self, delta, support=None, rows=None):
        C = self.C; rows = torch.arange(len(self.x0)) if rows is None else rows
        x0, num = self.x0[rows], self.num[rows]
        x = C.build(x0, delta, num, self.eps, support)
        ok = C.validate(x0, x, num, self.eps, self.k)
        for a in (0.5, 0.25):                                   # back-tracking for rejected candidates
            if ok.all(): break
            bad = ~ok
            xb = C.build(x0[bad], a * delta[bad], num[bad], self.eps, None if support is None else support[bad])
            okb = C.validate(x0[bad], xb, num[bad], self.eps, self.k)
            x[bad] = torch.where(okb.unsqueeze(1), xb, x[bad]); ok[bad] = okb
        self.n_cand += len(rows); self.n_invalid += int((~ok).sum())
        s = self.f(x); s = torch.where(ok, s, torch.full_like(s, np.inf))
        imp = s < self.best_s[rows]; r = rows[imp]; self.best_s[r] = s[imp]; self.best_x[r] = x[imp]
        cost = C.cost(x0, x); win = (s < self.thr) & (cost < self.mc_cost[rows]); r = rows[win]
        self.mc_cost[r] = cost[win]; self.mc_x[r] = x[win]
        self.mc_delta[r] = (x[win][:, C.bidx] - x0[win][:, C.bidx])
        return s
    @property
    def success(self): return torch.isfinite(self.mc_cost)


def psca(C, x, num, eps, k, thr, model=None, score_fn=None, steps=40, restarts=5, seed=0, search_all=False):
    """Protocol-Semantic Constrained Attack. With a differentiable `model` it runs projected-gradient proposals
    on mutable base features followed by bounded coordinate search; with only `score_fn` (query access) it runs
    the bounded coordinate search alone. `thr` is the raw-score value below which a record is classified benign."""
    x0 = torch.as_tensor(x, dtype=torch.float64); num = torch.as_tensor(num, dtype=torch.float64)
    if model is not None:
        def f(xx):
            with torch.no_grad(): return model(xx.float()).double()
    else:
        f = lambda xx: torch.as_tensor(score_fn(xx.numpy().astype(np.float32)), dtype=torch.float64)
    T = Tracker(C, x0, num, eps, k, thr, f); nb = len(C.base); gen = torch.Generator().manual_seed(seed)
    mm = C.mutable_mask(x0, num)
    if model is not None:
        for r in range(restarts):
            delta = torch.zeros(len(x0), nb, dtype=torch.float64) if r == 0 else \
                (torch.rand(len(x0), nb, generator=gen, dtype=torch.float64) * 2 - 1) * eps
            support = None
            for _ in range(steps):
                delta.requires_grad_(True)
                z = model(C.build(x0, delta, num, eps, support).float()); g, = torch.autograd.grad(z.sum(), delta)
                g = g * mm                                              # zero gradient of immutable predictors
                delta = torch.clamp(delta.detach() - (eps / 5) * g.sign(), -eps, eps)
                support = _topk_mask(g.abs() * delta.abs() + 1e-30 * delta.abs(), k)
                delta = delta * support
                T.offer(delta, support)
    # bounded coordinate search (when gradient progress stalled, or as the only engine for query access)
    rows = torch.arange(len(x0)) if (model is None or search_all) else torch.nonzero(~T.success).squeeze(1)
    if len(rows):
        delta = torch.zeros(len(rows), nb, dtype=torch.float64); used = torch.zeros(len(rows), nb, dtype=torch.bool)
        cur = f(x0[rows])
        for _ in range(min(k, nb)):
            best_s = cur.clone(); best_j = torch.full((len(rows),), -1); best_v = torch.zeros(len(rows), dtype=torch.float64)
            for j in range(nb):
                for v in (eps, -eps, eps / 2, -eps / 2):
                    if v < 0 and bool(C.inc_only[j]): continue
                    d = delta.clone(); d[:, j] = v
                    s = T.offer(d, None, rows)
                    s = torch.where(used[:, j], torch.full_like(s, np.inf), s)
                    imp = s < best_s; best_s[imp] = s[imp]; best_j[imp] = j; best_v[imp] = v
            upd = best_j >= 0
            if not upd.any(): break
            ii = torch.nonzero(upd).squeeze(1)
            delta[ii, best_j[ii]] = best_v[ii]; used[ii, best_j[ii]] = True; cur = torch.minimum(cur, best_s)
    # shrink successful perturbations along their ray to the lowest-cost valid evading point
    rows = torch.nonzero(T.success).squeeze(1)
    if len(rows):
        d = T.mc_delta[rows].clone(); lo = torch.zeros(len(rows), dtype=torch.float64); hi = torch.ones(len(rows), dtype=torch.float64)
        for _ in range(8):
            mid = (lo + hi) / 2
            before = T.mc_cost[rows].clone(); T.offer(d * mid.unsqueeze(1), None, rows)
            ok = T.mc_cost[rows] < before
            hi = torch.where(ok, mid, hi); lo = torch.where(ok, lo, mid)
    valid_mc, det = C.validate(x0, T.mc_x, num, eps, k, detail=True)
    valid_best = C.validate(x0, T.best_x, num, eps, k)
    dm = T.mc_x - x0
    return dict(success=(T.success & valid_mc).numpy(), x_mc=T.mc_x.numpy().astype(np.float32),
                x_best=T.best_x.numpy().astype(np.float32), s_best=T.best_s.numpy(),
                cost_expert=C.cost(x0, T.mc_x).numpy(), cost_equal=C.cost(x0, T.mc_x, C.w_equal).numpy(),
                l0_base=(dm[:, C.bidx].abs() > 0).sum(1).numpy(), l0_all=(dm.abs() > 0).sum(1).numpy(),
                l1=dm.abs().sum(1).numpy(), linf=dm.abs().max(1).values.numpy(),
                valid_best=valid_best.numpy(), n_cand=T.n_cand, n_invalid=T.n_invalid)
