# V2b (Entwurf, privat, mit Claude, 30.11.2026): BPreCap in einem Standard-ResNet-18 mit BatchNorm und Residuen auf CIFAR-10,
# 4-Bit-PTQ (BN gefaltet, Gewichte int8 je Ausgangskanal, Aktivierungen 4 Bit je Tensor, beste von fuenf Kalibrierungen),
# gegen ReLU6, ReLU und GELU. Dazu CIFAR-10.1 (neue Testbilder) und CIFAR-10-C (Stoerungen). PyTorch, Ziel: Aarons RTX 4070.
# PreCap, BPreCap, Huelle und Rezept: Ideen Aarons. BPreCap hier unveraendert in der veroeffentlichten v0.4-Form (studien/v2a2/kL2B_d50.json, M = 3).
# Aufruf: python v2b_run.py --selfcheck | --smoke | --worker 0 --workers 1 [--device cuda|mps|cpu]
import argparse, csv, json, math, os, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = Path(__file__).resolve().parent
DATA = Path(os.environ.get('PRECAP_DATA', str(H.parent.parent / 'data')))
ACTS = ('bprecap', 'relu6', 'relu', 'gelu')
LRS = (0.05, 0.1, 0.2)                                   # Tuning-Gitter (Spitzen-LR, SGD Nesterov)
TUNE_SEEDS = (42900, 42901); SEEDS = tuple(range(42910, 42918))
EPOCHS, BATCH, WARM, WD, MOM = 30, 256, 2, 5e-4, 0.9
NVAL, NCAL, NSUB = 5000, 1000, 2_000_000
CALS4 = ('max', 'p999', 'p9999', 'p99999', 'mse4'); MODES = ('fp32', 'w8a8') + tuple(f'w8a4a_{k}' for k in CALS4)
QS = {'p999': 0.0005, 'p9999': 0.00005, 'p99999': 0.000005}
KC = dict(lam=1.7524206867535228, alpha=1.6813138724568801, b=0.4647301472997325)   # studien/v2a2/kL2B_d50.json (v0.4, unveraendert)
S_, C_, RHO, M_ = 1.5, 1.0, 0.8, 3.0
MEAN = (0.4914, 0.4822, 0.4465); STD = (0.2470, 0.2435, 0.2616)
C15 = ('gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
       'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression')   # die 15 Standard-Stoerungen (Hendrycks und Dietterich 2019)
DEV = 'cpu'; _C = {}

# ---------- BPreCap (eigene Ableitung, spart Speicher: nur x wird gespeichert) ----------
def bprecap_ref(x):   # Referenz, wie c7_run.act_fn('bprecap')
    lam, al, b = KC['lam'], KC['alpha'], KC['b']; ec = math.exp(C_)
    w = S_ * torch.tanh(b * x / S_); ce = torch.where(w <= C_, torch.exp(torch.clamp(w, max=C_)) - 1, ec - 1 + ec * (w - C_))
    y = lam * torch.where(x > 0, ce, al * ce); u = y / M_; a = torch.abs(u)
    return M_ * torch.where(a <= RHO, u, torch.sign(u) * (RHO + (1 - RHO) * torch.tanh((a - RHO) / (1 - RHO))))

class _BP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return bprecap_ref(x)
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors; lam, al, b = KC['lam'], KC['alpha'], KC['b']; ec = math.exp(C_)
        t = torch.tanh(b * x / S_); w = S_ * t; dw = b * (1 - t * t)
        ce = torch.where(w <= C_, torch.exp(torch.clamp(w, max=C_)) - 1, ec - 1 + ec * (w - C_)); dce = torch.where(w <= C_, torch.exp(torch.clamp(w, max=C_)), torch.full_like(w, ec))
        s = torch.where(x > 0, torch.ones_like(x), torch.full_like(x, al)); y = lam * s * ce; dy = lam * s * dce * dw
        a = torch.abs(y / M_); th = torch.tanh((a - RHO) / (1 - RHO)); dh = torch.where(a <= RHO, torch.ones_like(a), 1 - th * th)
        return g * dh * dy

def bprecap(x):
    return _BP.apply(x.float()).to(x.dtype)   # in float32 rechnen, auch unter bf16-autocast

def act_fn(name):
    return {'bprecap': bprecap, 'relu6': F.relu6, 'relu': F.relu, 'gelu': F.gelu}[name]

# ---------- ResNet-18 (CIFAR-Variante: 3x3-Stamm, kein Max-Pool) ----------
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout: self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

class ResNet18(nn.Module):
    def __init__(self, act):
        super().__init__(); self.act = act_fn(act); self.name = act
        self.c0 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); self.b0 = nn.BatchNorm2d(64)
        cfg = [(64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 512, 2), (512, 512, 1)]
        self.blocks = nn.ModuleList([Block(*c) for c in cfg]); self.fc = nn.Linear(512, 10)
    def forward(self, x, q=None):
        # q(h, i): Quantisierer fuer den i-ten Eingang einer Faltung bzw. der Linearschicht (None = fp32). 0 = Bild, 1..17 = Aktivierungen, 18 = Pool
        Q = (lambda h, i: h) if q is None else q
        h = self.act(self.b0(self.c0(Q(x, 0)))); i = 1; h = Q(h, i)
        for bl in self.blocks:
            o = self.act(bl.b1(bl.c1(h))); i += 1; o = Q(o, i)
            o = bl.b2(bl.c2(o)) + (h if bl.sc is None else bl.sc(h)); h = self.act(o); i += 1; h = Q(h, i)
        return self.fc(Q(h.mean(dim=(2, 3)), i + 1))
NQ = 19   # Quantisierungspunkte: Bild, 17 Aktivierungen, Pool

def falten(m):
    # BN in die vorangehende Faltung falten (Eval-Statistik). Ergibt ein Modell ohne BN mit Bias, das in fp32 dasselbe rechnet.
    import copy
    f = copy.deepcopy(m).eval()
    def fold(conv, bn):
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps); c = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=True).to(conv.weight.device)
        with torch.no_grad(): c.weight.copy_(conv.weight * s[:, None, None, None]); c.bias.copy_(bn.bias - bn.running_mean * s)
        return c
    f.c0 = fold(m.c0, m.b0); f.b0 = nn.Identity()
    for fb, bl in zip(f.blocks, m.blocks):
        fb.c1 = fold(bl.c1, bl.b1); fb.b1 = nn.Identity(); fb.c2 = fold(bl.c2, bl.b2); fb.b2 = nn.Identity()
        if bl.sc is not None: fb.sc = nn.Sequential(fold(bl.sc[0], bl.sc[1]))
    return f

# ---------- Daten ----------
def load():
    if 'd' in _C: return _C['d']
    D = DATA / 'cifar10' / 'cifar-10-batches-bin'
    def rd(fs):
        a = np.concatenate([np.fromfile(D / f, dtype=np.uint8).reshape(-1, 3073) for f in fs]); return a[:, 1:].reshape(-1, 3, 32, 32), a[:, 0].astype(np.int64)
    xtr, ytr = rd([f'data_batch_{i}.bin' for i in range(1, 6)]); xte, yte = rd(['test_batch.bin'])
    xv, yv = xtr[-NVAL:], ytr[-NVAL:]; xtr, ytr = xtr[:-NVAL], ytr[:-NVAL]
    _C['d'] = (xtr, ytr, xv, yv, xte, yte); return _C['d']

def load_101():
    x = np.load(DATA / 'cifar10_1' / 'cifar10.1_v6_data.npy', allow_pickle=False).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(x), np.load(DATA / 'cifar10_1' / 'cifar10.1_v6_labels.npy', allow_pickle=False).astype(np.int64)

def norm(xu8):   # uint8 NCHW (Tensor auf DEV) -> float normiert
    m = torch.tensor(MEAN, device=xu8.device)[None, :, None, None]; s = torch.tensor(STD, device=xu8.device)[None, :, None, None]
    return (xu8.float() / 255 - m) / s

@torch.no_grad()
def err(f, x, y, bs=1000):
    n = 0
    for i in range(0, len(x), bs):
        xb = norm(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(DEV)); n += int((f(xb).argmax(1).cpu() != torch.from_numpy(y[i:i + bs])).sum())
    return n / len(x)

# ---------- Training ----------
def augment(xb, r):   # Zufallsausschnitt mit Rand 4 (Nullen nach Normierung) und waagerechtes Spiegeln, Zufall aus numpy (geraeteunabhaengig)
    B = xb.shape[0]; p = F.pad(xb, (4, 4, 4, 4)); oy = torch.from_numpy(r.integers(0, 9, B)).to(DEV); ox = torch.from_numpy(r.integers(0, 9, B)).to(DEV)
    ar = torch.arange(32, device=DEV); iy = (oy[:, None] + ar)[:, :, None]; ix = (ox[:, None] + ar)[:, None, :]
    out = p[torch.arange(B, device=DEV)[:, None, None], :, iy, ix].permute(0, 3, 1, 2)
    fl = torch.from_numpy(r.random(B) < 0.5).to(DEV)[:, None, None, None]; return torch.where(fl, out.flip(3), out)

def lr_at(peak, k, steps, warm):   # k = 0..steps-1: linearer Anlauf, dann Kosinus auf 0
    if k < warm: return peak * (k + 1) / warm
    return peak * 0.5 * (1 + math.cos(math.pi * (k - warm) / max(steps - warm, 1)))

def train(act, lr, seed, epochs=EPOCHS, ntrain=None):
    xtr, ytr, xv, yv, _, _ = load()
    if ntrain: xtr, ytr = xtr[:ntrain], ytr[:ntrain]
    torch.manual_seed(seed); m = ResNet18(act).to(DEV); r = np.random.default_rng(seed + 7)
    dec = [p for n_, p in m.named_parameters() if p.ndim > 1]; nod = [p for n_, p in m.named_parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([dict(params=dec, weight_decay=WD), dict(params=nod, weight_decay=0.0)], lr=lr, momentum=MOM, nesterov=True)
    X = torch.from_numpy(xtr).to(DEV); Y = torch.from_numpy(ytr).to(DEV); spe = len(xtr) // BATCH; steps = epochs * spe; warm = WARM * spe
    amp = DEV == 'cuda'; ok = True; tl = []; k = 0; kurve = []
    for ep in range(epochs):
        m.train(); perm = torch.from_numpy(r.permutation(len(xtr))).to(DEV)
        for j in range(spe):
            idx = perm[j * BATCH:(j + 1) * BATCH]; xb = augment(norm(X[idx]), r)
            for g in opt.param_groups: g['lr'] = lr_at(lr, k, steps, warm)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(m(xb), Y[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); k += 1
            lf = float(loss.detach()) if j % 25 == 0 or j == spe - 1 else None
            if lf is not None:
                tl.append(lf)
                if not math.isfinite(lf): ok = False; break
        if not ok: break
        if ep % 5 == 4 or ep == epochs - 1:
            m.eval(); kurve.append((ep + 1, err(m, xv, yv)))
    m.eval(); return m, ok, (float(np.mean(tl[-10:])) if tl else float('nan')), kurve

# ---------- PTQ ----------
def qw(W):
    am = torch.clamp(W.abs().amax(dim=tuple(range(1, W.ndim)), keepdim=True), min=1e-12); sc = am / 127
    return torch.clamp(torch.round(W / sc), -127, 127) * sc
def qa_sym(a, bits, rng):
    qm = 2 ** (bits - 1) - 1; sc = max(rng, 1e-12) / qm; return torch.clamp(torch.round(a / sc), -qm, qm) * sc
def qa_asym(a, bits, lohi):
    lo, hi = lohi; lo = min(lo, 0.0); hi = max(hi, 0.0); n = 2 ** bits - 1; sc = max(hi - lo, 1e-12) / n; zp = round(-lo / sc)
    return (torch.clamp(torch.round(a / sc) + zp, 0, n) - zp) * sc
def mse_asym(s, lohi, bits=4):   # wie c7_run.mse_asym: (lo, hi) = k/100 * (min, max), k = 1..100, kleinster MSE
    lo, hi = min(lohi[0], 0.0), max(lohi[1], 0.0); x = torch.from_numpy(s.astype(np.float32)).to(DEV); n = 2 ** bits - 1; E = []
    for ks in (range(1, 26), range(26, 51), range(51, 76), range(76, 101)):
        k = np.array(list(ks), dtype=np.float64) / 100; sc = np.maximum((hi - lo) * k, 1e-12) / n; zp = np.round(-lo * k / sc)
        scm = torch.from_numpy(sc.astype(np.float32))[:, None].to(DEV); zpm = torch.from_numpy(zp.astype(np.float32))[:, None].to(DEV)
        q = (torch.clamp(torch.round(x[None, :] / scm) + zpm, 0, n) - zpm) * scm; E.append(((q - x[None, :]) ** 2).mean(dim=1).cpu())
    E = torch.cat(E).numpy(); k = (int(np.argmin(E)) + 1) / 100; return (lo * k, hi * k)

@torch.no_grad()
def calib(f, xc, seed):
    # Statistik aller 19 Quantisierungspunkte am gefalteten fp32-Modell, 1000 Trainingsbilder ohne Augmentierung, Stichprobe je Tensor (eigener Generator je Punkt)
    parts = {i: [] for i in range(NQ)}
    def rec(h, i): parts[i].append(h.permute(*((0, 2, 3, 1) if h.ndim == 4 else (0, 1))).reshape(-1).cpu()); return h
    for i in range(0, len(xc), 250): f(norm(torch.from_numpy(np.ascontiguousarray(xc[i:i + 250])).to(DEV)), q=rec)
    R = {'max_abs': [], 'max': [], 'p999': [], 'p9999': [], 'p99999': [], 'mse4': []}
    for i in range(NQ):
        a = torch.cat(parts[i]).numpy(); r = np.random.default_rng(seed * 100 + i)
        R['max_abs'].append(float(np.abs(a).max())); R['max'].append((float(a.min()), float(a.max())))
        s = a if len(a) <= NSUB else a[r.choice(len(a), NSUB, replace=False)]
        for k, q in QS.items(): R[k].append((float(np.quantile(s, q)), float(np.quantile(s, 1 - q))))
        R['mse4'].append(mse_asym(s, R['max'][-1]))
    return R

def qmodel(f, mode, R):
    # gefaltetes Modell mit quantisierten Gewichten (int8 je Ausgangskanal, alle Faltungen und fc) und Aktivierungs-Quantisierern.
    # Bild (Punkt 0) immer 8 Bit symmetrisch; Aktivierungen und Pool je nach Modus.
    import copy
    g = copy.deepcopy(f)
    if mode != 'fp32':
        with torch.no_grad():
            for mod in g.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)): mod.weight.copy_(qw(mod.weight))
    def q(h, i):
        if mode == 'fp32': return h
        if i == 0 or mode == 'w8a8': return qa_sym(h, 8, R['max_abs'][i])
        return qa_asym(h, 4, R[mode.split('_')[1]][i])
    return lambda x: g(x, q=q)

def ptq(m, seed, cifar_c=True):
    xtr, ytr, _, _, xte, yte = load(); f = falten(m); R = calib(f, xtr[:NCAL], seed); o = {}
    fm = {k: qmodel(f, k, R) for k in MODES}
    o['fold_abw'] = float((m(norm(torch.from_numpy(xte[:500]).to(DEV))) - f(norm(torch.from_numpy(xte[:500]).to(DEV)))).abs().max())
    for k in MODES: o[f'test_err_{k}'] = err(fm[k], xte, yte)
    ce = {c: err(fm[f'w8a4a_{c}'], xtr[:NCAL], ytr[:NCAL]) for c in CALS4}
    bc = min(CALS4, key=lambda c: (ce[c], CALS4.index(c))); o['w8a4a_best_cal'] = bc; o['test_err_w8a4a_best'] = o[f'test_err_w8a4a_{bc}']
    x1, y1 = load_101(); o['c101_err_fp32'] = err(fm['fp32'], x1, y1); o['c101_err_w8a4a_best'] = err(fm[f'w8a4a_{bc}'], x1, y1)
    if cifar_c:
        cd = DATA / 'cifar10_c' / 'CIFAR-10-C'; yc = np.load(cd / 'labels.npy', allow_pickle=False).astype(np.int64); E = {}
        for c in C15:
            xc = np.load(cd / f'{c}.npy', mmap_mode='r', allow_pickle=False)
            for k in ('fp32', 'w8a4a_best'):
                fk = fm['fp32'] if k == 'fp32' else fm[f'w8a4a_{bc}']; E[(c, k)] = err(lambda x: fk(x), xc.transpose(0, 3, 1, 2), yc)   # 5 Schweregrade x 10 000
        for k in ('fp32', 'w8a4a_best'): o[f'cc_err_{k}'] = float(np.mean([E[(c, k)] for c in C15]))
        o['cc_einzeln'] = ';'.join(f"{c}:{E[(c, 'fp32')]:.4f}:{E[(c, 'w8a4a_best')]:.4f}" for c in C15)
    mid = slice(1, NQ - 1)
    o['act_lo_max_median'] = float(np.median([l_ for l_, _ in R['max'][mid]])); o['act_hi_max_median'] = float(np.median([h for _, h in R['max'][mid]]))
    o['act_absmax_max'] = float(max(R['max_abs'][mid])); return o

# ---------- Ablauf ----------
PT = ['fold_abw'] + ['test_err_' + k for k in MODES + ('w8a4a_best',)] + ['w8a4a_best_cal', 'c101_err_fp32', 'c101_err_w8a4a_best', 'cc_err_fp32', 'cc_err_w8a4a_best', 'cc_einzeln',
                       'act_lo_max_median', 'act_hi_max_median', 'act_absmax_max']
COLS = ['run_id', 'phase', 'act', 'lr', 'seed', 'epochs', 'status', 'device', 'torch', 'train_loss_end', 'val_err_end', 'val_kurve'] + PT + ['sec', 'timestamp']
def rid(c): return f"v2b_{c['phase']}_{c['act']}_lr{c['lr']:g}_s{c['seed']}"
def run_one(c, epochs=EPOCHS, ntrain=None, cifar_c=None):
    t0 = time.time(); m, ok, tl, kurve = train(c['act'], c['lr'], c['seed'], epochs, ntrain)
    o = dict(run_id=rid(c), phase=c['phase'], act=c['act'], lr=c['lr'], seed=c['seed'], epochs=epochs, status='ok' if ok else 'fail', device=DEV,
             torch=torch.__version__, train_loss_end=tl, val_kurve=';'.join(f'{e}:{v:.4f}' for e, v in kurve))
    if ok:
        o['val_err_end'] = kurve[-1][1]
        if c['phase'] == 'confirm': o.update(ptq(m, c['seed'], cifar_c=True if cifar_c is None else cifar_c))
    o['sec'] = round(time.time() - t0); o['timestamp'] = datetime.now().isoformat(timespec='seconds'); return o

def tune_cfgs(): return [dict(phase='tune', act=a, lr=lr, seed=s) for s in TUNE_SEEDS for lr in LRS for a in ACTS]
def select(rows):
    # je Form die LR mit dem kleinsten mittleren fp32-Val-Fehler ueber die Tuning-Seeds; Ausfall zaehlt als 1,0; Gleichstand -> kleinere LR
    sel = {}
    for a in ACTS:
        def v(lr): return float(np.mean([float(r['val_err_end']) if r and r['status'] == 'ok' else 1.0 for r in [rows.get(rid(dict(phase='tune', act=a, lr=lr, seed=s))) for s in TUNE_SEEDS]]))
        sel[a] = min(LRS, key=lambda lr: (v(lr), lr)); sel[f'{a}_val'] = {str(lr): v(lr) for lr in LRS}
    return sel
def confirm_cfgs(sel): return [dict(phase='confirm', act=a, lr=sel[a], seed=s) for s in SEEDS for a in ACTS]

def write(p, o):
    p.parent.mkdir(parents=True, exist_ok=True); neu = not p.exists()
    with open(p, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS, restval='', extrasaction='raise')
        if neu: w.writeheader()
        w.writerow(o)
def lesen(p): return {r['run_id']: r for r in csv.DictReader(open(p, encoding='utf-8'))} if p.exists() else {}

def setup(device):
    global DEV; DEV = device
    if device == 'cuda': torch.backends.cudnn.benchmark = True

def selfcheck():
    c = {}
    x = torch.linspace(-8, 8, 20001, dtype=torch.float64, requires_grad=True)
    y = _BP.apply(x); y.sum().backward(); g1 = x.grad.clone(); x.grad = None
    bprecap_ref(x).sum().backward(); g2 = x.grad.clone()
    c['bp_vorwaerts_gleich'] = bool(torch.equal(y.detach(), bprecap_ref(x.detach())))
    c['bp_grad_max_abw'] = float((g1 - g2).abs().max()); c['bp_grad_ok'] = c['bp_grad_max_abw'] < 1e-9
    z = torch.randn(4_000_000, generator=torch.Generator().manual_seed(1), dtype=torch.float64); fz = bprecap_ref(z)
    c['bp_moment_E'] = float(fz.mean()); c['bp_moment_E2'] = float((fz ** 2).mean()); c['bp_bereich'] = (float(bprecap_ref(torch.tensor(-50.0))), float(bprecap_ref(torch.tensor(50.0))))
    c['bp_wie_v04'] = abs(c['bp_bereich'][0] - (-2.2889453771080137)) < 1e-3 and abs(c['bp_bereich'][1] - 2.9999442252431514) < 1e-3
    torch.manual_seed(0); m = ResNet18('bprecap').to(DEV)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            with torch.no_grad(): mod.running_mean.uniform_(-0.5, 0.5); mod.running_var.uniform_(0.5, 2); mod.weight.uniform_(0.5, 1.5); mod.bias.uniform_(-0.3, 0.3)
    m.eval(); xb = torch.randn(8, 3, 32, 32, device=DEV); f = falten(m)
    with torch.no_grad(): c['falten_abw'] = float((m(xb) - f(xb)).abs().max())
    c['falten_ok'] = c['falten_abw'] < 1e-3
    npts = []; m(xb, q=lambda h, i: (npts.append(i), h)[1]); c['quantpunkte'] = npts == list(range(NQ))
    c['parameter'] = sum(p.numel() for p in m.parameters()); c['param_ok'] = 11_100_000 < c['parameter'] < 11_200_000
    r = np.random.default_rng(0); xa = torch.randn(4, 3, 32, 32, device=DEV); xa2 = augment(xa, r)
    c['augment_form'] = list(xa2.shape) == [4, 3, 32, 32]
    c['lr_plan'] = [round(lr_at(0.1, k, 100, 10), 5) for k in (0, 9, 10, 55, 99)]
    c['lr_ok'] = abs(c['lr_plan'][0] - 0.01) < 1e-9 and abs(c['lr_plan'][1] - 0.1) < 1e-9 and c['lr_plan'][4] < 1e-3
    c['n_tune'] = len(tune_cfgs()); c['n_confirm'] = len(confirm_cfgs({a: 0.1 for a in ACTS}))
    c['seeds_disjunkt'] = not (set(TUNE_SEEDS) & set(SEEDS))
    ids = [rid(k) for k in tune_cfgs() + confirm_cfgs({a: 0.1 for a in ACTS})]; c['ids_eindeutig'] = len(ids) == len(set(ids))
    # Daten
    xtr, ytr, xv, yv, xte, yte = load(); c['daten'] = [len(xtr), len(xv), len(xte)]; x1, y1 = load_101(); c['c101'] = [len(x1), int(np.bincount(y1).min())]
    cd = DATA / 'cifar10_c' / 'CIFAR-10-C'; c['cc_vorhanden'] = all((cd / f'{k}.npy').exists() for k in C15) and (cd / 'labels.npy').exists()
    # Kurztraining und PTQ (klein, ohne CIFAR-10-C)
    for a in ('bprecap', 'relu6'):
        o = run_one(dict(phase='confirm', act=a, lr=0.1, seed=1), epochs=1, ntrain=2048, cifar_c=False)
        c[f'kurz_{a}'] = {k: o.get(k) for k in ('status', 'val_err_end', 'fold_abw', 'test_err_fp32', 'test_err_w8a8', 'test_err_w8a4a_best', 'w8a4a_best_cal', 'c101_err_fp32', 'sec')}
    c['kurz_ok'] = all(c[f'kurz_{a}']['status'] == 'ok' and math.isfinite(c[f'kurz_{a}']['test_err_w8a4a_best']) for a in ('bprecap', 'relu6'))
    c['ok'] = all(c[k] for k in ('bp_vorwaerts_gleich', 'bp_grad_ok', 'bp_wie_v04', 'falten_ok', 'quantpunkte', 'param_ok', 'augment_form', 'lr_ok', 'seeds_disjunkt', 'ids_eindeutig', 'cc_vorhanden', 'kurz_ok')) \
        and c['n_tune'] == 24 and c['n_confirm'] == 32 and c['daten'] == [45000, 5000, 10000] and c['c101'] == [2000, 200]
    print(json.dumps(c, indent=1)); return c['ok']

def main():
    p = argparse.ArgumentParser(); p.add_argument('--selfcheck', action='store_true'); p.add_argument('--smoke', action='store_true')
    p.add_argument('--worker', type=int); p.add_argument('--workers', type=int, default=1); p.add_argument('--device', default='cuda'); a = p.parse_args()
    setup(a.device)
    if a.selfcheck: raise SystemExit(0 if selfcheck() else 1)
    if a.smoke:   # je Form ein Lauf mit 1 Epoche auf allen Trainingsbildern und voller Messung inkl. CIFAR-10-C: misst das Tempo
        for act in ACTS:
            o = run_one(dict(phase='confirm', act=act, lr=0.1, seed=7), epochs=1); write(H / 'smoke' / 'workers' / 'w0.csv', o)
            print('smoke', o['run_id'], o['status'], o.get('test_err_w8a4a_best'), o.get('cc_err_fp32'), o['sec'], flush=True)
        return
    tp, cp = H / 'tune' / 'workers' / f'w{a.worker}.csv', H / 'workers' / f'w{a.worker}.csv'
    for c in tune_cfgs()[a.worker::a.workers]:
        if rid(c) in lesen(tp): continue
        print(f"{datetime.now():%H:%M} Start {rid(c)}", flush=True); o = run_one(c); write(tp, o); print(json.dumps(o), flush=True)
    rows = {}
    for f in sorted((H / 'tune' / 'workers').glob('w*.csv')): rows.update(lesen(f))
    if len([r for r in rows.values() if r['phase'] == 'tune']) < 24: print('Tuning unvollstaendig, warte auf andere Worker - Ende', flush=True); return
    sel = select(rows); (H / 'tune' / 'hp_sel.json').write_text(json.dumps(sel, indent=1)); print('Auswahl', json.dumps(sel), flush=True)
    for c in confirm_cfgs(sel)[a.worker::a.workers]:
        if rid(c) in lesen(cp): continue
        print(f"{datetime.now():%H:%M} Start {rid(c)}", flush=True); o = run_one(c); write(cp, o); print(json.dumps({k: v for k, v in o.items() if k != 'cc_einzeln'}), flush=True)
    print('fertig', datetime.now().strftime('%H:%M'), flush=True)

if __name__ == '__main__': main()
