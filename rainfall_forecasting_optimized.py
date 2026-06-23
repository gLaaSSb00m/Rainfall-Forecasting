"""
FEDERATED PROBABILISTIC RAINFALL FORECASTING — Optimized
==========================================================
- Federated Learning with RL-weighted aggregation
- ProbabilisticRainLSTM (bidirectional LSTM + Gaussian NLL)
- ADWIN concept drift detection
- 7-day ahead rainfall probability forecasting
"""
import os, random, math
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    brier_score_loss, roc_auc_score, log_loss,
    accuracy_score, f1_score, mean_absolute_error
)

# ============================================================
# CONFIG
# ============================================================
SEED = 42
LOOKBACK = 30
FORECAST_HORIZON = 7
TARGET_COL = 'PRECTOTCORR'
RAIN_THRESHOLD = 0.1
MAX_MISSING_PCT = 50
BATCH_SIZE = 128
NUM_ROUNDS = 20
LOCAL_EPOCHS = 3
LR = 5e-4
L2_LAMBDA = 1e-4
DATA_PATH = "climate_data"
SKIP_FILES = ['all_divisions_climate_final.csv', 'all_climate.csv']

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================
# 1. DATA LOADING
# ============================================================
client_data = {}
for fname in os.listdir(DATA_PATH):
    if not fname.lower().endswith('.csv') or fname.lower() in SKIP_FILES:
        continue
    try:
        df = pd.read_csv(os.path.join(DATA_PATH, fname))
    except Exception as e:
        print(f"Skipping {fname}: {e}")
        continue
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'].astype(str), format='%Y%m%d', errors='coerce')
    loc = fname.replace('.csv', '').split('_')[0].lower()
    client_data[loc] = {'climate': df}
print("Loaded locations:", list(client_data.keys()))

# ============================================================
# 2. MERGE & INDEX BY TIMESTAMP
# ============================================================
ts_candidates = ['Timestamp_UTC [DD/MM/YYYY hh:mm]', 'Timestamp', 'Date', 'date', 'datetime']
merged_data = {}

for loc, types in client_data.items():
    if loc == 'all':
        continue
    dfs = list(types.values()) if isinstance(types, dict) else [types]
    if not dfs:
        continue
    merged = dfs[0].copy()
    for other in dfs[1:]:
        common = set(merged.columns) & set(other.columns)
        key = None
        for c in ts_candidates:
            if c in merged.columns and c in other.columns:
                key = c
                break
        if key is None and common:
            key = list(common)[0]
        if key:
            merged = pd.merge(merged, other, on=key, how='outer')
        else:
            merged = pd.concat([merged, other], ignore_index=True)
    ts_col = next((c for c in ts_candidates if c in merged.columns), None)
    if ts_col is None:
        ts_col = next((c for c in merged.columns if 'date' in c.lower() or 'time' in c.lower()), None)
    if ts_col:
        merged[ts_col] = pd.to_datetime(merged[ts_col], errors='coerce')
        merged = merged.set_index(ts_col)
    else:
        merged.index = pd.RangeIndex(len(merged))
    merged_data[loc] = merged
print("Locations ready:", list(merged_data.keys()))

# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================
def preprocess(df: pd.DataFrame) -> (pd.DataFrame, list):
    df = df.copy().sort_index().dropna(axis=1, how='all')
    miss = (df.isnull().sum() / len(df)) * 100
    df = df.drop(columns=miss[miss > MAX_MISSING_PCT].index)
    meta = ['Timestamp_Local', 'Timestamp_UNIX', 'Hour_UTC', 'Hour_Local',
            'Division', 'Station', 'Name', 'ID']
    df = df.drop(columns=[c for c in df.columns if any(k in c for k in meta)], errors='ignore')

    # target: 7-day binary rain flags
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")
    df[TARGET_COL] = df[TARGET_COL].clip(lower=0)
    tcols = [f'rain_{k}d' for k in range(1, FORECAST_HORIZON + 1)]
    for k in range(1, FORECAST_HORIZON + 1):
        df[f'rain_{k}d'] = (df[TARGET_COL].shift(-k) > RAIN_THRESHOLD).astype(float)
    df = df.dropna(subset=tcols)

    # sensor clipping
    clips = {'Tmax_C': (-10, 60), 'Tmin_C': (-10, 60), 'Humidity_pct': (0, 100),
             'Pressure_kPa': (95, 105), 'WindSpeed_mps': (0, 60),
             'DewPoint_C': (-30, 40), 'SolarRadiation_Wm2': (0, 1500)}
    for col, (lo, hi) in clips.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    # impute
    num = df.select_dtypes(np.number).columns
    df[num] = df[num].interpolate('linear', limit_direction='both').ffill().bfill().fillna(df[num].mean())

    # time features
    df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
    df['doy_sin'] = np.sin(2 * np.pi * df.index.dayofyear / 366)
    df['doy_cos'] = np.cos(2 * np.pi * df.index.dayofyear / 366)

    # rain lags / rolling
    df['rain_lag1'] = df[TARGET_COL].shift(1).fillna(0)
    df['rain_lag3'] = df[TARGET_COL].shift(3).fillna(0)
    df['rain_lag7'] = df[TARGET_COL].shift(7).fillna(0)
    df['rain_roll7'] = df[TARGET_COL].rolling(7).mean().fillna(0)
    df['rain_roll30'] = df[TARGET_COL].rolling(30).mean().fillna(0)

    return df.select_dtypes(np.number).copy(), tcols

prep_data, prep_targets = {}, {}
for loc, df in merged_data.items():
    p, t = preprocess(df)
    prep_data[loc] = p
    prep_targets[loc] = t
    print(f"{loc}: {p.shape}")

# ============================================================
# 4. SEQUENTIAL SPLIT & SEQUENCING
# ============================================================
def create_sequences(X, y, lb):
    Xs, ys = [], []
    for i in range(len(X) - lb):
        Xs.append(X[i:i+lb])
        ys.append(y[i+lb])
    return np.array(Xs), np.array(ys)

final_data = {}
for loc, df in prep_data.items():
    tcols = prep_targets[loc]
    fcols = [c for c in df.columns if c not in tcols]
    X_arr, y_arr = df[fcols].values, df[tcols].values.astype(np.float32)
    n = len(df)
    tr_end, va_end = int(0.7 * n), int(0.85 * n)
    scaler = MinMaxScaler()
    Xs = scaler.fit_transform(X_arr)
    Xtr, ytr = create_sequences(Xs[:tr_end], y_arr[:tr_end], LOOKBACK)
    Xva, yva = create_sequences(Xs[tr_end-LOOKBACK:va_end], y_arr[tr_end-LOOKBACK:va_end], LOOKBACK)
    Xte, yte = create_sequences(Xs[va_end-LOOKBACK:], y_arr[va_end-LOOKBACK:], LOOKBACK)
    final_data[loc] = dict(X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva,
                           X_test=Xte, y_test=yte, scaler=scaler)
    print(f"{loc:12s}  Xtr={Xtr.shape}  Xva={Xva.shape}  Xte={Xte.shape}")

sample_loc = list(final_data.keys())[0]
input_size = final_data[sample_loc]['X_train'].shape[2]
print(f"\nInput features: {input_size}")

# ============================================================
# 5. DATALOADERS
# ============================================================
dl_data = {}
def to_t(x): return torch.as_tensor(x, dtype=torch.float32)
for loc, d in final_data.items():
    ds = lambda k: TensorDataset(to_t(d[k]), to_t(f'y_{k.split("_")[0].lower()}' if 'train' in k else d[k.replace('X_','y_')]))
    # manual construction to avoid lambda closure issues
    ds_tr = TensorDataset(to_t(d['X_train']), to_t(d['y_train']))
    ds_va = TensorDataset(to_t(d['X_val']), to_t(d['y_val']))
    ds_te = TensorDataset(to_t(d['X_test']), to_t(d['y_test']))
    dl_data[loc] = {
        'train': DataLoader(ds_tr, BATCH_SIZE, shuffle=True),
        'val':   DataLoader(ds_va, BATCH_SIZE, shuffle=False),
        'test':  DataLoader(ds_te, BATCH_SIZE, shuffle=False),
    }
    print(f"{loc:12s}  train={len(ds_tr)}  val={len(ds_va)}  test={len(ds_te)}")

# ============================================================
# 6. RL AGGREGATION AGENT
# ============================================================
class RLAggregationAgent(nn.Module):
    def __init__(self, num_clients, state_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_clients * state_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, num_clients), nn.Softmax(dim=-1)
        )
        self.opt = optim.Adam(self.parameters(), lr=1e-3)

    def get_weights(self, state):
        self.eval()
        with torch.no_grad():
            return self.net(state)

    def update_policy(self, state, action_weights, reward):
        if math.isinf(reward) or math.isnan(reward):
            return
        self.train()
        pred = self.net(state)
        target = action_weights.clone().view_as(pred)
        if reward < 0:
            target = 1.0 - target
        loss = F.mse_loss(pred, target) * (1.0 / (1.0 + abs(reward)))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

# ============================================================
# 7. ADWIN DRIFT DETECTOR
# ============================================================
class ADWIN:
    def __init__(self, delta=0.002, max_win=2000, min_win=200, cd=2):
        self.delta, self.max_win, self.min_win, self.cd = delta, max_win, min_win, cd
        self.window = deque(maxlen=max_win)
        self.last = -cd
        self.round = 0

    def _prefix(self, w):
        ps, ps2 = [0.], [0.]
        for v in w:
            ps.append(ps[-1] + v)
            ps2.append(ps2[-1] + v*v)
        return ps, ps2

    def detect(self, errors):
        for e in errors:
            self.window.append(float(e))
        self.round += 1
        if self.round - self.last <= self.cd or len(self.window) < 2 * self.min_win:
            return False, 0.
        w = list(self.window)
        ps, ps2 = self._prefix(w)
        n = len(w)
        best = (0., None)
        for cut in range(self.min_win, n - self.min_win):
            n0, n1 = cut, n - cut
            m0 = (ps[cut] - ps[0]) / n0
            m1 = (ps[n] - ps[cut]) / n1
            v0 = max((ps2[cut] - ps2[0]) / n0 - m0*m0, 0.)
            v1 = max((ps2[n] - ps2[cut]) / n1 - m1*m1, 0.)
            pool = (n0*v0 + n1*v1) / (n0 + n1) + 1e-8
            eps = math.sqrt(math.log(2./self.delta) / (2*min(n0, n1)))
            score = abs(m0 - m1) / math.sqrt(pool)
            if abs(m0 - m1) > eps and score > best[0]:
                best = (score, cut)
        if best[1] is not None and best[0] > 1.5:
            self.window = deque(w[best[1]:], maxlen=self.max_win)
            self.last = self.round
            return True, best[0]
        return False, best[0]

class DriftMonitor:
    def __init__(self, **kw):
        self.kw = kw
        self.det = {}
    def fit(self, cid):
        self.det[cid] = ADWIN(**self.kw)
    def detect(self, cid, errs):
        d = self.det.get(cid)
        return d.detect(np.asarray(errs).flatten()) if d else (False, 0.)

monitor = DriftMonitor(delta=0.002, max_win=2000, min_win=200)
for loc in dl_data:
    monitor.fit(loc)
print("ADWIN monitors ready")

# ============================================================
# 8. PROBABILISTIC RAIN LSTM
# ============================================================
class ProbabilisticRainLSTM(nn.Module):
    def __init__(self, input_size, hidden=64, layers=2, horizon=7, dropout=0.1):
        super().__init__()
        self.horizon = horizon
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.ln = nn.LayerNorm(hidden * 2)
        self.fc = nn.Linear(hidden * 2, 64)
        self.bn = nn.BatchNorm1d(64)
        self.drop = nn.Dropout(dropout)
        self.mean_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(64, horizon))
        self.logvar_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(),
                                         nn.Dropout(dropout), nn.Linear(64, horizon))
        self._init_weights()

    def _init_weights(self):
        for n, p in self.named_parameters():
            if 'weight' in n and p.ndim > 1: nn.init.xavier_uniform_(p)
            elif 'bias' in n: nn.init.constant_(p, 0)

    def forward(self, x):
        out, _ = self.lstm(x)
        h = self.ln(out[:, -1, :])
        h = self.drop(self.bn(F.relu(self.fc(h))))
        return torch.sigmoid(self.mean_head(h)), torch.clamp(self.logvar_head(h), -6, 2)

# ============================================================
# 9. LOSS
# ============================================================
def gaussian_nll(mean, logvar, target):
    inv = torch.exp(-logvar)
    return 0.5 * (logvar + (target - mean)**2 * inv).mean()

# ============================================================
# 10. TRAINING LOOP
# ============================================================
history = {'global_train': [], 'global_val': [],
           'client_train': {loc: [] for loc in final_data},
           'client_val': {loc: [] for loc in final_data}}

def client_train(model, tr_ld, va_ld, opt, epochs, device, l2=1e-4, patience=2):
    best_sd, best_val, pat = None, float('inf'), 0
    for _ in range(epochs):
        model.train()
        tot = 0.
        for X, y in tr_ld:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            m, lv = model(X)
            loss = gaussian_nll(m, lv, y) + l2 * sum((p**2).sum() for p in model.parameters())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tot += loss.item()
        model.eval()
        vt, n = 0., 0
        with torch.no_grad():
            for X, y in va_ld:
                X, y = X.to(device), y.to(device)
                m, lv = model(X)
                vt += gaussian_nll(m, lv, y).item() * X.size(0)
                n += X.size(0)
        v = vt / max(n, 1)
        if v < best_val:
            best_val, pat, best_sd = v, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= patience: break
    if best_sd:
        model.load_state_dict(best_sd)
    return model.state_dict(), tot / max(len(tr_ld), 1), best_val

global_model = ProbabilisticRainLSTM(input_size).to(device)
num_clients = len(dl_data)
rl_agent = RLAggregationAgent(num_clients).to(device)
prev_val = float('inf')

for r in range(NUM_ROUNDS):
    print(f"\n{'='*60}\n  ROUND {r+1}/{NUM_ROUNDS}\n{'='*60}")
    sds, tls, vls, states = [], [], [], []

    for loc, ld in dl_data.items():
        cm = ProbabilisticRainLSTM(input_size).to(device)
        cm.load_state_dict(global_model.state_dict())
        opt = optim.Adam(cm.parameters(), lr=LR, weight_decay=L2_LAMBDA)
        sd, tl, vl = client_train(cm, ld['train'], ld['val'], opt, LOCAL_EPOCHS, device)

        errs = []
        cm.eval()
        with torch.no_grad():
            for X, y in ld['val']:
                X, y = X.to(device), y.to(device)
                m, lv = cm(X)
                errs.append(((m - y)**2).mean(1).cpu().numpy())
        errs = np.concatenate(errs) if errs else np.array([0.])
        drift, score = monitor.detect(loc, errs)

        states.append([vl, score])
        sds.append(sd); tls.append(tl); vls.append(vl)
        history['client_train'][loc].append(tl)
        history['client_val'][loc].append(vl)
        print(f"  {loc:12s}  train={tl:.4f}  val={vl:.4f}  drift={drift}  score={score:.3f}")

    state_t = torch.tensor(states, dtype=torch.float32).to(device).flatten().unsqueeze(0)
    weights = rl_agent.get_weights(state_t).squeeze(0)
    print("  Weights:", {loc: round(weights[i].item(), 3) for i, loc in enumerate(dl_data)})

    agg = {}
    for k in sds[0]:
        if torch.is_floating_point(sds[0][k]):
            wp = torch.zeros_like(sds[0][k])
            for i in range(num_clients):
                wp += weights[i] * sds[i][k]
            agg[k] = wp
        else:
            agg[k] = sds[0][k].clone()
    global_model.load_state_dict(agg)

    curr_val = float(np.mean(vls))
    reward = prev_val - curr_val
    prev_val = curr_val
    rl_agent.update_policy(state_t, weights, reward)

    gt = float(np.mean(tls))
    history['global_train'].append(gt)
    history['global_val'].append(curr_val)
    print(f"  -> global train={gt:.4f}  val={curr_val:.4f}  reward={reward:.4f}")

torch.save(global_model.state_dict(), "federated_rl_prob_rainfall.pth")
torch.save(rl_agent.state_dict(), "rl_aggregation_agent.pth")
print("\nTraining complete - models saved.")

# ============================================================
# 11. EVALUATION
# ============================================================
@torch.no_grad()
def collect(model, ld, device):
    model.eval()
    M, L, Y = [], [], []
    for X, y in ld:
        X = X.to(device)
        m, lv = model(X)
        M.append(m.cpu().numpy()); L.append(lv.cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(M), np.concatenate(L), np.concatenate(Y)

def ece(probs, labels, bins=10):
    b = np.linspace(0, 1, bins+1)
    e = 0.
    for i in range(bins):
        m = (probs > b[i]) & (probs <= b[i+1])
        if not m.any(): continue
        e += m.mean() * abs(labels[m].mean() - probs[m].mean())
    return float(e)

def evaluate(model, ld, device, H):
    M, L, Y = collect(model, ld, device)
    r = {}
    r['brier'] = [brier_score_loss(Y[:,k], M[:,k]) for k in range(H)]
    r['auc'] = [roc_auc_score(Y[:,k], M[:,k]) for k in range(H)]
    r['acc'] = [accuracy_score(Y[:,k], (M[:,k] > 0.5).astype(int)) for k in range(H)]
    r['f1'] = [f1_score(Y[:,k], (M[:,k] > 0.5).astype(int), zero_division=0) for k in range(H)]
    r['logloss'] = [log_loss(Y[:,k], np.clip(M[:,k], 1e-7, 1-1e-7)) for k in range(H)]
    r['ece'] = [ece(M[:,k], Y[:,k]) for k in range(H)]
    r['mae'] = [mean_absolute_error(Y[:,k], M[:,k]) for k in range(H)]
    r['mean_var'] = [float(np.exp(L[:,k]).mean()) for k in range(H)]
    return r, M, L, Y

print(f"\n{'='*60}\n  TEST EVALUATION\n{'='*60}")
for loc, ld in dl_data.items():
    res, _, _, _ = evaluate(global_model, ld['test'], device, FORECAST_HORIZON)
    print(f"\n{loc.upper()}")
    print(f"  Brier: {[round(b,4) for b in res['brier']]}")
    print(f"  AUC:   {[round(a,4) for a in res['auc']]}")
    print(f"  Acc:   {[round(a,4) for a in res['acc']]}")
    print(f"  ECE:   {np.mean(res['ece']):.4f}")

# ============================================================
# 12. MC DROPOUT UNCERTAINTY
# ============================================================
@torch.no_grad()
def mc_dropout(model, ld, device, T=100):
    model.train()
    samples, ys = [], []
    for X, y in ld:
        X = X.to(device)
        preds = []
        for _ in range(T):
            m, lv = model(X)
            preds.append((m + torch.exp(0.5*lv) * torch.randn_like(m)).cpu().numpy())
        samples.append(np.stack(preds, 0))
        ys.append(y.numpy())
    return np.concatenate(samples, 1), np.concatenate(ys, 0)

mc, ys = mc_dropout(global_model, dl_data['dhaka']['test'], device, T=100)
mean, std = mc.mean(0), mc.std(0)
p10, p90 = np.quantile(mc, 0.1, 0), np.quantile(mc, 0.9, 0)
print(f"\nMC Dropout: {mc.shape} -> mean={mean.shape}")

# ============================================================
# 13. RELIABILITY DIAGRAM + PICP/PINAW
# ============================================================
def plot_reliability(probs, labels, title='', save=None):
    bins = np.linspace(0, 1, 11)
    confs, accs = [], []
    for i in range(10):
        m = (probs > bins[i]) & (probs <= bins[i+1])
        if m.any():
            confs.append(probs[m].mean()); accs.append(labels[m].mean())
    plt.figure(figsize=(6,6))
    plt.plot([0,1],[0,1],'k--',label='Perfect')
    plt.plot(confs, accs, 'o-', label='Model')
    plt.xlabel('Predicted probability'); plt.ylabel('Observed frequency')
    plt.title(title); plt.legend(); plt.grid()
    if save: plt.savefig(save, dpi=300, bbox_inches='tight')
    plt.show()

def plot_picp_pinaw(mc, ys, H=7, save=None):
    picps, pinaws = [], []
    for ql, qh in [(0.05,0.95),(0.10,0.90),(0.25,0.75)]:
        lo = np.quantile(mc, ql, 0); hi = np.quantile(mc, qh, 0)
        picps.append(((ys >= lo) & (ys <= hi)).mean(0))
        pinaws.append((hi - lo).mean(0))
    fig, ax = plt.subplots(1,2,figsize=(14,5))
    for i, (ql,qh) in enumerate([(0.05,0.95),(0.10,0.90),(0.25,0.75)]):
        ax[0].plot(range(1,H+1), picps[i], 'o-', label=f'{int(ql*100)}-{int(qh*100)}% PI')
        ax[1].plot(range(1,H+1), pinaws[i], 'o-', label=f'{int(ql*100)}-{int(qh*100)}% PI')
    ax[0].axhline(0.9, color='k', ls='--', label='Target 90%')
    ax[0].set_title('PICP per horizon'); ax[0].set_xlabel('Day'); ax[0].set_ylabel('Coverage')
    ax[1].set_title('PINAW per horizon'); ax[1].set_xlabel('Day'); ax[1].set_ylabel('Width')
    ax[0].legend(); ax[1].legend(); ax[0].grid(); ax[1].grid()
    if save: plt.savefig(save, dpi=300, bbox_inches='tight')
    plt.show()

M, L, Y = collect(global_model, dl_data['dhaka']['test'], device)
for k in [0, 3, 6]:
    plot_reliability(M[:,k], Y[:,k], title=f'Dhaka Day +{k+1} Reliability')
plot_picp_pinaw(mc, ys, H=FORECAST_HORIZON)

# ============================================================
# 14. LOSS CURVES
# ============================================================
comm = np.arange(1, len(history['global_train'])+1)
plt.figure(figsize=(10,6))
plt.plot(comm, history['global_train'], 'o-', label='Global Train')
plt.plot(comm, history['global_val'], 's-', label='Global Val')
plt.xlabel('Round'); plt.ylabel('Gaussian NLL')
plt.title('Federated Training - 7-day Rainfall')
plt.grid(); plt.legend()
plt.savefig('loss_curves.png', dpi=300, bbox_inches='tight')
plt.show()

for kind in ['client_train', 'client_val']:
    plt.figure(figsize=(10,6))
    for loc, ls in history[kind].items():
        plt.plot(np.arange(1, len(ls)+1), ls, 'o-', label=loc)
    plt.xlabel('Round'); plt.ylabel('Loss')
    plt.title(kind.replace('_',' ').title())
    plt.grid(); plt.legend()
    plt.savefig(f'{kind}.png', dpi=300, bbox_inches='tight')
    plt.show()
