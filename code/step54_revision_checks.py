# ============================================================
# Step 54 — revision checks added November 2026 (all exploratory,
# not registered; the registered analysis in step 27 is unchanged)
#   Part A  season-specific first stages (instruments x season)
#   Part B  block wild restricted efficient bootstrap (5/10/20 days)
#   Part C  threshold and persistence analysis after Wu, Huang and
#           Weng (2025), plus a 10-day instrumented version
# Reported in Sections 8.3, 8.6 and 10. Uses ar_inference.py from
# this folder. Set DATA to the folder holding ah_premium_clean.csv
# and shanghai_first_stage_fullyear.csv.
# ============================================================
# ============================================================
# A-H revision, cell 1 — Deryugina check (exploratory, not registered)
# Let each instrument's first stage differ by season: the four
# instruments are interacted with Dec-Feb / Mar-May / Jun-Aug / Sep-Nov
# indicators (16 instruments). Season main effects are already inside
# the month fixed effects. Nothing in the registered analysis changes.
# ============================================================
import os, sys
import numpy as np
import pandas as pd

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

DATA = '/content/drive/MyDrive/bilateral/data'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, DATA)
import ar_inference as ari

START, END = '2014-05-13', '2019-12-31'
LAGS, SESOI_BP = 7, 25.0
INST = ['log_blh', 'u', 'v', 'surface_pressure']
CONTROLS = ['temperature_2m', 'precipitation', 'wind_speed_10m',
            'cloud_cover', 'shortwave_radiation']
SEASONS = ['Dec-Feb', 'Mar-May', 'Jun-Aug', 'Sep-Nov']
SEASON_OF = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
             6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}


def _dk(S, lags):
    om = S.T @ S
    for j in range(1, int(lags) + 1):
        if j >= len(S):
            break
        w = 1.0 - j / (lags + 1.0)
        G = S[j:].T @ S[:-j]
        om += w * (G + G.T)
    return om


def tsls(y, x, Z, W, codes, n_clusters, lags=LAGS):
    n = len(y)
    Zf = np.column_stack([np.ones(n), Z, W])
    Xf = np.column_stack([x, np.ones(n), W])
    P, *_ = np.linalg.lstsq(Zf, Xf, rcond=None)
    Xh = Zf @ P
    A = Xh.T @ Xf
    b = np.linalg.solve(A, Xh.T @ y)
    e = y - Xf @ b
    S = np.zeros((n_clusters, Xh.shape[1]))
    np.add.at(S, codes, Xh * e[:, None])
    Ai = np.linalg.inv(A)
    V = (Ai @ _dk(S, lags) @ Ai.T
         * (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - Xf.shape[1])))
    return float(b[0]), float(np.sqrt(V[0, 0]))


def fe_matrix(s):
    fe = pd.get_dummies(s[['month', 'year', 'dow']].astype(str),
                        drop_first=True).astype(float)
    return np.column_stack([s[CONTROLS].values, fe.values])


def eff_f(x, Z, W):
    """Montiel Olea-Pflueger effective F, day-level first stage."""
    Wc = np.column_stack([np.ones(len(x)), W])
    M = lambda A: A - Wc @ np.linalg.lstsq(Wc, A, rcond=None)[0]
    xt, Zt = M(x), M(Z)
    ZtZ = Zt.T @ Zt
    pi = np.linalg.solve(ZtZ, Zt.T @ xt)
    e = xt - Zt @ pi
    n, k = Zt.shape
    br = np.linalg.inv(ZtZ)
    V = br @ (Zt.T @ (Zt * (e ** 2)[:, None])) @ br * (n / max(n - k - Wc.shape[1], 1))
    return float(pi @ ZtZ @ pi / np.trace(ZtZ @ V))


def seasonal(Zbase, season_idx):
    return np.column_stack([Zbase * (season_idx == k)[:, None] for k in range(4)])


def ar_bp(y, x, Z, W, codes, alpha):
    r = ari.ar_confidence_set(y, x, Z, W, codes, alpha=alpha, lags=LAGS)
    if r['unbounded'] or r.get('empty'):
        return None, None, ari.report(r)
    return r['lo'] * BP, r['hi'] * BP, ('DISJOINT' if r['disjoint'] else '')


# ---------------- load (identical to step 27) ----------------
prem = pd.read_csv(os.path.join(DATA, 'ah_premium_clean.csv'), parse_dates=['date'],
                   usecols=['date', 'h_code', 'd_prem_raw', 'd_logA', 'd_logH', 'hkd_cny'])
fs = pd.read_csv(os.path.join(DATA, 'shanghai_first_stage_fullyear.csv'), parse_dates=['date'])
d = prem.merge(fs, on='date', how='inner')
d = d[(d['date'] >= START) & (d['date'] <= END)].sort_values(['h_code', 'date']).copy()
BP = 10000.0 * d.groupby('date')['log_pm25'].first().std()

s = d.dropna(subset=INST + CONTROLS + ['d_prem_raw', 'log_pm25']).copy()
W = fe_matrix(s)
_, codes = np.unique(s['date'].values, return_inverse=True)
G = codes.max() + 1
y, x = s['d_prem_raw'].values, s['log_pm25'].values
sidx = s['date'].dt.month.map(SEASON_OF).values

day = s.drop_duplicates('date').copy()
Wd = fe_matrix(day)
didx = day['date'].dt.month.map(SEASON_OF).values

print('sample: %s firm-days, %d days, %d firms' % (format(len(s), ','), G, s['h_code'].nunique()))

# ---------------- 1. registered primary, reproduced ----------------
b0, se0 = tsls(y, x, s[INST].values, W, codes, G)
print('\nA. Registered primary (must reproduce +0.73 bp):  %+.2f bp  (se %.2f bp)' % (b0 * BP, se0 * BP))

# ---------------- 2. season-interacted instruments ----------------
Zs = seasonal(s[INST].values, sidx)
b1, se1 = tsls(y, x, Zs, W, codes, G)
F1 = eff_f(day['log_pm25'].values, seasonal(day[INST].values, didx), Wd)
lo95, hi95, n95 = ar_bp(y, x, Zs, W, codes, 0.05)
lo90, hi90, n90 = ar_bp(y, x, Zs, W, codes, 0.10)
print('\nB. Instruments x season (16 instruments)')
print('   effect of 1 sd:  %+.2f bp   se %.2f bp   t %+.2f   effective F %.1f'
      % (b1 * BP, se1 * BP, b1 / se1, F1))
print('   95%% AR set: %s %s' % ('[%+.1f, %+.1f] bp' % (lo95, hi95) if lo95 is not None else '', n95))
print('   90%% AR set: %s %s' % ('[%+.1f, %+.1f] bp' % (lo90, hi90) if lo90 is not None else '', n90))
if lo90 is not None and abs(lo90) < SESOI_BP and abs(hi90) < SESOI_BP:
    print('   -> still EQUIVALENT inside +/-25 bp')
else:
    print('   -> NOT equivalent inside +/-25 bp')

# ---------------- 3. first stage by season (day level) ----------------
print('\nC. First stage by season (day level; coefficient and t on each instrument)')
print('   %-9s %5s %8s   ' % ('season', 'days', 'eff F') + '  '.join('%18s' % c for c in INST))
for k, name in enumerate(SEASONS):
    sub = day[didx == k]
    Wk = fe_matrix(sub)
    Wc = np.column_stack([np.ones(len(sub)), sub[INST].values, Wk])
    coef, *_ = np.linalg.lstsq(Wc, sub['log_pm25'].values, rcond=None)
    e = sub['log_pm25'].values - Wc @ coef
    XtXi = np.linalg.pinv(Wc.T @ Wc)
    V = XtXi @ (Wc.T @ (Wc * (e ** 2)[:, None])) @ XtXi
    cells = ['%+9.4f (t %+5.1f)' % (coef[1 + j], coef[1 + j] / np.sqrt(V[1 + j, 1 + j]))
             for j in range(len(INST))]
    Fk = eff_f(sub['log_pm25'].values, sub[INST].values, Wk)
    print('   %-9s %5d %8.1f   ' % (name, len(sub), Fk) + '  '.join('%18s' % c for c in cells))



# ---------------- Part B ----------------
# ============================================================
# A-H revision, cell 2 — MacKinnon check (exploratory, not registered)
# Block wild restricted efficient (WRE) bootstrap, Davidson-MacKinnon
# (2010), with Rademacher weights drawn per block of consecutive
# trading days, so serial correlation within a block is preserved.
# Block lengths 5, 10 and 20 trading days.
# Tests: H0 beta = 0 (two-sided) and the equivalence test at +/-25 bp
# (two one-sided tests, each with the null imposed at the bound).
# Runs after cell 1 (reuses s, W, y, x, BP, INST).
# ============================================================
import numpy as np

B_TEST = 9999      # replications per test
B_GRID = 999       # replications per grid point for the interval
BATCH = 250
rng = np.random.default_rng(20261126)

# work in the space residualised on [1, W]
Qw, _ = np.linalg.qr(np.column_stack([np.ones(len(y)), W]))
resW = lambda M: M - Qw @ (Qw.T @ M)
yt, xt, Zt = resW(y), resW(x), resW(s[INST].values)
Qz, _ = np.linalg.qr(Zt)

dates = s['date'].values
_, dcode = np.unique(dates, return_inverse=True)      # 0..G-1 in time order


def tstat(ys, xs, bcode, nb, b0):
    xh = Qz @ (Qz.T @ xs)
    den = (xh * xs).sum(0)
    b = (xh * ys).sum(0) / den
    e = ys - xs * b
    S = np.zeros((nb,) + np.shape(b))
    np.add.at(S, bcode, xh * e)
    se = np.sqrt((S ** 2).sum(0) * nb / (nb - 1)) / np.abs(den)
    return (b - b0) / se, b, se


def boot_t(b0, bcode, nb, W_draws):
    """Bootstrap t statistics under H0: beta = b0 (WRE)."""
    u = yt - b0 * xt                       # restricted residuals
    A = np.column_stack([Zt, u])
    coef, *_ = np.linalg.lstsq(A, xt, rcond=None)
    xfit = Zt @ coef[:Zt.shape[1]]
    v = xt - xfit                          # efficient first-stage residuals
    out = []
    for i in range(0, W_draws.shape[1], BATCH):
        w = W_draws[:, i:i + BATCH][bcode]          # n x batch
        xs = resW(xfit[:, None] + v[:, None] * w)
        ys = resW(b0 * xs + u[:, None] * w)
        t, _, _ = tstat(ys, xs, bcode, nb, b0)
        out.append(t)
    return np.concatenate(out)


bound = 25.0 / BP
print('%-8s %6s %10s %8s %10s %12s %12s  %s'
      % ('block', 'blocks', 'beta (bp)', 't', 'p(b=0)', 'p(b>=+25)', 'p(b<=-25)', 'equivalence'))
results = {}
for L in (5, 10, 20):
    bcode = dcode // L
    nb = bcode.max() + 1
    draws = rng.choice([-1.0, 1.0], size=(nb, B_TEST))
    t0, bhat, sehat = tstat(yt, xt, bcode, nb, 0.0)
    p0 = np.mean(np.abs(boot_t(0.0, bcode, nb, draws)) >= abs(t0))
    tu = (bhat - bound) / sehat
    pu = np.mean(boot_t(bound, bcode, nb, draws) <= tu)      # H0: beta >= +25
    tl = (bhat + bound) / sehat
    pl = np.mean(boot_t(-bound, bcode, nb, draws) >= tl)     # H0: beta <= -25
    eq = (pu < 0.05) and (pl < 0.05)
    results[L] = (bhat, sehat, nb)
    print('%-8s %6d %+10.2f %8.2f %10.3f %12.4f %12.4f  %s'
          % ('%d days' % L, nb, bhat * BP, t0, p0, pu, pl,
             'EQUIVALENT' if eq else 'not equivalent'))

# 95% and 90% intervals by inverting the bootstrap test, 10-day blocks
L = 10
bcode = dcode // L
nb = bcode.max() + 1
draws = rng.choice([-1.0, 1.0], size=(nb, B_GRID))
bhat, sehat, _ = results[L]
grid_bp = np.arange(-40.0, 40.5, 1.0)
pv = []
for g in grid_bp:
    b0 = g / BP
    tg = (bhat - b0) / sehat
    pv.append(np.mean(np.abs(boot_t(b0, bcode, nb, draws)) >= abs(tg)))
pv = np.array(pv)
for lev, a in (('95%', 0.05), ('90%', 0.10)):
    keep = grid_bp[pv > a]
    if len(keep) == 0:
        print('%s bootstrap interval (10-day blocks): empty on the grid' % lev)
    elif keep.min() <= grid_bp[0] or keep.max() >= grid_bp[-1]:
        print('%s bootstrap interval (10-day blocks): reaches the grid edge [%+.0f, %+.0f] bp'
              % (lev, keep.min(), keep.max()))
    else:
        print('%s bootstrap interval (10-day blocks): [%+.0f, %+.0f] bp  (1 bp grid)'
              % (lev, keep.min(), keep.max()))


# ---------------- Part C ----------------
# ============================================================
# A-H revision, cell 3 — Weng check (exploratory, not registered)
# Wu, Huang and Weng (2025) find the premium rises only when AQI is
# 151-200, plus an extra effect when the preceding ten days all had
# AQI above 100. Shanghai PM2.5 is mapped to China's PM2.5 sub-index:
#   AQI 100 = 75 ug/m3, 150 = 115, 200 = 150 (24-hour breakpoints).
# The PM2.5 sub-index is a lower bound on the overall AQI.
#   Part 1  how often those conditions occur in Shanghai, 2014-2019
#   Part 2  their specification (OLS, threshold dummies) in this sample
#   Part 3  accumulated exposure, instrumented: cumulative 10-day change
#           in the premium on mean log PM2.5 over the same 10 trading
#           days, instrumented by the 10-day means of the instruments
# Runs after cell 1 (reuses s, d, tsls, fe_matrix, eff_f, ari, BP, INST,
# CONTROLS).
# ============================================================
import numpy as np
import pandas as pd

K = 10
day = s.drop_duplicates('date').sort_values('date').copy()
day['pm'] = np.exp(day['log_pm25'])
print('check units: mean %.1f, median %.1f, max %.0f ug/m3 (expect tens, not single digits)'
      % (day['pm'].mean(), day['pm'].median(), day['pm'].max()))

day['light'] = ((day['pm'] > 75) & (day['pm'] <= 115)).astype(float)    # AQI 101-150
day['moderate'] = ((day['pm'] > 115) & (day['pm'] <= 150)).astype(float)  # AQI 151-200
day['heavy'] = (day['pm'] > 150).astype(float)                          # AQI > 200
above = (day['pm'] > 75).astype(int)
day['run10'] = (above.shift(1).rolling(K).sum() == K).astype(float)     # all of t-10..t-1

# ---------------- Part 1 ----------------
n = len(day)
print('\nPart 1. Trading days, %d in total' % n)
for c, lab in [('light', 'AQI 101-150 (PM2.5 75-115)'),
               ('moderate', 'AQI 151-200 (PM2.5 115-150)  <- their band'),
               ('heavy', 'AQI above 200 (PM2.5 > 150)'),
               ('run10', 'previous 10 trading days all above AQI 100')]:
    print('   %-46s %5d days  (%.1f%%)' % (lab, day[c].sum(), 100 * day[c].mean()))

# ---------------- Part 2 ----------------
print('\nPart 2. Their specification in this sample (OLS, Driscoll-Kraay 7)')
dd = s.merge(day[['date', 'light', 'moderate', 'heavy', 'run10']], on='date', how='left')
fe = pd.get_dummies(dd[['month', 'year', 'dow']].astype(str), drop_first=True).astype(float)
cols = [c for c in ['light', 'moderate', 'heavy', 'run10'] if day[c].sum() >= 5]
for c in ['light', 'moderate', 'heavy', 'run10']:
    if c not in cols:
        print('   %-46s not estimable: %d days' % (c, day[c].sum()))
X = np.column_stack([np.ones(len(dd)), dd[cols].values, dd[CONTROLS].values, fe.values])
yv = dd['d_prem_raw'].values
coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
e = yv - X @ coef
_, cc = np.unique(dd['date'].values, return_inverse=True)
Gc = cc.max() + 1
Sc = np.zeros((Gc, X.shape[1]))
np.add.at(Sc, cc, X * e[:, None])
XtXi = np.linalg.pinv(X.T @ X)
V = XtXi @ _dk(Sc, 7) @ XtXi * (Gc / (Gc - 1))
print('   %-46s %10s %8s %6s' % ('', 'bp', 't', 'days'))
for j, c in enumerate(cols, start=1):
    print('   %-46s %+10.2f %8.2f %6d'
          % (c, coef[j] * 1e4, coef[j] / np.sqrt(V[j, j]), day[c].sum()))
print('   (bp = change in the daily premium change on such days, relative to days at or below AQI 100)')

# ---------------- Part 3 ----------------
print('\nPart 3. Accumulated exposure over %d trading days, instrumented' % K)
w = s.sort_values(['h_code', 'date']).copy()
g = w.groupby('h_code')
w['span'] = (w['date'] - g['date'].shift(K - 1)).dt.days                 # calendar span of the window
w['y10'] = g['d_prem_raw'].transform(lambda z: z.rolling(K).sum())
for c in ['log_pm25'] + INST + CONTROLS:
    w[c + '_m'] = g[c].transform(lambda z: z.rolling(K).mean())
w = w[(w['span'] <= 16)].dropna(subset=['y10', 'log_pm25_m'])
INST_M = [c + '_m' for c in INST]
CTRL_M = [c + '_m' for c in CONTROLS]
fe = pd.get_dummies(w[['month', 'year', 'dow']].astype(str), drop_first=True).astype(float)
Wm = np.column_stack([w[CTRL_M].values, fe.values])
_, cm = np.unique(w['date'].values, return_inverse=True)
Gm = cm.max() + 1
LAGS_M = 7 + K
ym, xm, Zm = w['y10'].values, w['log_pm25_m'].values, w[INST_M].values
bm, sem = tsls(ym, xm, Zm, Wm, cm, Gm, LAGS_M)
dm = w.drop_duplicates('date')
fem = pd.get_dummies(dm[['month', 'year', 'dow']].astype(str), drop_first=True).astype(float)
Fm = eff_f(dm['log_pm25_m'].values, dm[INST_M].values,
           np.column_stack([dm[CTRL_M].values, fem.values]))
BPm = 1e4 * dm['log_pm25_m'].std()
print('   sample: %s firm-windows, %d dates; effective F %.1f; Driscoll-Kraay bandwidth %d'
      % (format(len(w), ','), Gm, Fm, LAGS_M))
print('   1 sd rise in 10-day mean PM2.5 -> cumulative 10-day premium change %+.2f bp (se %.2f, t %+.2f)'
      % (bm * BPm, sem * BPm, bm / sem))
print('   95%% Wald interval: [%+.1f, %+.1f] bp' % ((bm - 1.96 * sem) * BPm, (bm + 1.96 * sem) * BPm))
for lev, a in (('95%', 0.05), ('90%', 0.10)):
    r = ari.ar_confidence_set(ym, xm, Zm, Wm, cm, alpha=a, lags=LAGS_M)
    if r['unbounded'] or r.get('empty'):
        print('   %s AR set: %s' % (lev, ari.report(r)))
    else:
        print('   %s AR set: [%+.1f, %+.1f] bp%s'
              % (lev, r['lo'] * BPm, r['hi'] * BPm, '  DISJOINT' if r['disjoint'] else ''))

