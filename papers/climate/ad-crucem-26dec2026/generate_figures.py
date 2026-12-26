"""Reproducible verification script and figure generator for the methodological
critique of the December 2026 Clintel / Ad Crucem News audit of MBH98/MBH99.

Environment variables required to rerun from raw public archives:
  MBH98_ROOT      Path to unpacked Penn State MBH98 archive
  MBH99_ROOT      Path to unpacked Penn State MBH99 archive
  MBH99_CA_PROXY  Path to Climate Audit proxy.txt (supplying morc014)
  AUDIT_CODE_DIR  Path to unpacked mbh-hockey-stick-audit/code directory
  WORK_DIR        Optional working directory for intermediate caches (Si.npy, anom.npy)
"""
import os
import sys
import json
import re
import numpy as np
from scipy.linalg import toeplitz, cholesky
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

WORK_DIR = os.environ.get('WORK_DIR', os.path.join(OUT_DIR, '.cache'))
os.makedirs(WORK_DIR, exist_ok=True)
os.chdir(WORK_DIR)

AUDIT_CODE_DIR = os.environ.get('AUDIT_CODE_DIR', 'mbh-hockey-stick-audit/code')
sys.path.insert(0, os.path.abspath(AUDIT_CODE_DIR))

import mbh, net, verif, temp

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Computer Modern Roman'],
    'mathtext.fontset': 'cm',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.35,
    'figure.dpi': 300,
})

C_BLUE = '#26547C'
C_RED = '#B83A2D'
C_AMBER = '#C87D28'
C_GREEN = '#2E7D5B'
C_GRAY = '#6E757C'
C_LIGHT = '#B8C2CC'

# Build Si.npy cache if absent
I = mbh.Instr()
if not os.path.exists('Si.npy'):
    G_raw = temp.load_grid()
    S_grid = np.column_stack([temp.series(I.lon[j], I.lat[j], G_raw) for j in range(1082)]) / 100.
    Si = np.column_stack([temp.interp(S_grid[:, j]) for j in range(1082)])
    np.save('Si.npy', Si)

D = net.load_all()
V = verif.Verif(I)
metrics = {}

# ---------------------------------------------------------------------------
# 1. Vectorized N=1000 Monte Carlo red-noise audit
# ---------------------------------------------------------------------------
rng = np.random.default_rng(1998)
NS = 1000
M, y, nm = net.network(D, 'NOAMER', 1400)
yrs, Xpub, nms = mbh.step_matrix(1400, D)
single = [i for i, n0 in enumerate(nms) if not n0.startswith('NOAMER')]
Xs_single = Xpub[:, single]
n = len(y)
cal = (y >= 1902)

U_real_s, S_real_s, _, _ = net.pca(M, y, 'mbh')
U_real_c, S_real_c, _, _ = net.pca(M, y, 'centred_corr')
real_hsi_s = float(abs((U_real_s[cal, 0].mean() - U_real_s[:, 0].mean()) / U_real_s[:, 0].std()))
real_hsi_c = float(abs((U_real_c[cal, 0].mean() - U_real_c[:, 0].mean()) / U_real_c[:, 0].std()))
real_ev1_s = float(S_real_s[0]**2 / np.sum(S_real_s**2))
real_ev1_c = float(S_real_c[0]**2 / np.sum(S_real_c**2))

def acf_raw(x):
    x = (x - x.mean()) / x.std()
    return np.array([np.dot(x[:n-k], x[k:]) / n for k in range(n)])

def acf_detr(x):
    t = np.arange(n)
    xd = x - np.polyval(np.polyfit(t, x, 1), t)
    xd = (xd - xd.mean()) / xd.std()
    return np.array([np.dot(xd[:n-k], xd[k:]) / n for k in range(n)])

def acf_pre1902(x):
    xp = x[:502]
    xp = (xp - xp.mean()) / xp.std()
    m = len(xp)
    out = np.zeros(n)
    for k in range(min(m, n)):
        out[k] = np.dot(xp[:m-k], xp[k:]) / m
    return out

def ar1_detr(x):
    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    x = x - x.mean()
    return np.dot(x[1:], x[:-1]) / np.dot(x, x)

def make_chol(a):
    C = toeplitz(a) + 1e-8 * np.eye(n)
    try:
        return cholesky(C, lower=True)
    except Exception:
        w, v = np.linalg.eigh(C)
        w = np.clip(w, 1e-8, None)
        return cholesky((v * w) @ v.T, lower=True)

def sim_ar1_batch(rhos, ns):
    p = len(rhos)
    e = rng.standard_normal((ns, n + 200, p))
    out = np.empty_like(e)
    out[:, 0, :] = e[:, 0, :]
    scale = np.sqrt(1.0 - rhos**2)
    for t in range(1, n + 200):
        out[:, t, :] = rhos * out[:, t-1, :] + scale * e[:, t, :]
    return out[:, 200:, :]

def sim_chol_batch(Ls, ns):
    p = len(Ls)
    out = np.empty((ns, n, p))
    for j, L in enumerate(Ls):
        E = rng.standard_normal((n, ns))
        out[:, :, j] = (L @ E).T
    return out

rho_na_detr = np.array([ar1_detr(M[:, j]) for j in range(M.shape[1])])
rho_s_detr = np.array([ar1_detr(Xs_single[:, j]) for j in range(len(single))])
Lna_raw = [make_chol(acf_raw(M[:, j])) for j in range(M.shape[1])]
Ls_raw = [make_chol(acf_raw(Xs_single[:, j])) for j in range(len(single))]
Lna_detr = [make_chol(acf_detr(M[:, j])) for j in range(M.shape[1])]
Ls_detr = [make_chol(acf_detr(Xs_single[:, j])) for j in range(len(single))]
Lna_pre = [make_chol(acf_pre1902(M[:, j])) for j in range(M.shape[1])]
Ls_pre = [make_chol(acf_pre1902(Xs_single[:, j])) for j in range(len(single))]

cal_idx = (yrs >= 1902) & (yrs <= 1980)
ver_idx = (yrs >= 1854) & (yrs <= 1901)
t_cal = np.arange(1, 80, dtype=float)
t_cal_c = t_cal - t_cal.mean()
t_cal_ss = np.dot(t_cal_c, t_cal_c)
A1 = I.anew[I.cal, 0] * I.weight0[0]
A1_ss = np.dot(A1, A1)
tpc1_rms = np.sqrt(np.mean(I.pcs[I.cal, 0]**2))
v_ver = V.sparse_nh[(V.years >= 1854) & (V.years <= 1901)]
v_ver_ss = np.sum(v_ver**2)
svec0 = V.sparse_vec[0]
sd0_w0 = I.sd[0] / I.weight0[0]
datave0 = I.datave[0]

def fast_ad1400_re(X22):
    Xc = X22 - X22[cal_idx].mean(0)
    Ycal = Xc[cal_idx]
    slope = (t_cal_c @ Ycal) / t_cal_ss
    resid = Ycal - np.outer(t_cal_c, slope)
    dsd = np.sqrt(np.mean(resid**2, axis=0))
    Xs = Xc / dsd
    beta = (A1 @ Xs[cal_idx]) / A1_ss
    x1 = (Xs @ beta) / np.dot(beta, beta)
    rpc = x1 * sd0_w0 + datave0
    s2 = np.sqrt(np.mean(rpc[cal_idx]**2))
    rpc_s = rpc * (tpc1_rms / s2)
    c = rpc_s[ver_idx] * svec0
    return 1.0 - np.sum((v_ver - c)**2) / v_ver_ss

assert abs(fast_ad1400_re(Xpub) - V.stats(mbh.run_matrix(I, yrs, Xpub, [1]))['RE']) < 1e-12

def hsi_val(x):
    return abs((x[cal].mean() - x.mean()) / x.std())

mc_results = {}
mc_arrays = {}
model_specs = [
    ('white', 'White noise'),
    ('ar1_detr', 'Detrended AR(1)'),
    ('acf_pre1902', 'Pre-1902 ACF'),
    ('acf_detr', 'Detrended ACF'),
    ('acf_raw', 'Raw ACF (audit)'),
]

for key, label in model_specs:
    if key == 'white':
        Z_all = rng.standard_normal((NS, n, 70))
        Zs_all = rng.standard_normal((NS, n, len(single)))
    elif key == 'ar1_detr':
        Z_all = sim_ar1_batch(rho_na_detr, NS)
        Zs_all = sim_ar1_batch(rho_s_detr, NS)
    elif key == 'acf_pre1902':
        Z_all = sim_chol_batch(Lna_pre, NS)
        Zs_all = sim_chol_batch(Ls_pre, NS)
    elif key == 'acf_detr':
        Z_all = sim_chol_batch(Lna_detr, NS)
        Zs_all = sim_chol_batch(Ls_detr, NS)
    else:
        Z_all = sim_chol_batch(Lna_raw, NS)
        Zs_all = sim_chol_batch(Ls_raw, NS)

    Hs = np.empty(NS); Hc = np.empty(NS)
    ev1s = np.empty(NS); ev1c = np.empty(NS)
    REs = np.empty(NS); REc = np.empty(NS)
    for s in range(NS):
        Z = Z_all[s]; Zs = Zs_all[s]
        Zm = (Z - Z[cal].mean(0)) / Z[cal].std(0)
        Ycal = Zm[cal]
        slope = (t_cal_c @ Ycal) / t_cal_ss
        resid = Ycal - np.outer(t_cal_c, slope)
        Zm = Zm / np.sqrt(np.mean(resid**2, axis=0))
        U, Sv, _ = np.linalg.svd(Zm, full_matrices=False)
        Zc = (Z - Z.mean(0)) / Z.std(0)
        Uc, Svc, _ = np.linalg.svd(Zc, full_matrices=False)

        Hs[s] = hsi_val(U[:, 0])
        Hc[s] = hsi_val(Uc[:, 0])
        ev1s[s] = Sv[0]**2 / np.sum(Sv**2)
        ev1c[s] = Svc[0]**2 / np.sum(Svc**2)
        REs[s] = fast_ad1400_re(np.column_stack([Zs, U[:, :6]]))
        REc[s] = fast_ad1400_re(np.column_stack([Zs, Uc[:, :6]]))

    mc_arrays[key] = dict(Hs=Hs, Hc=Hc, ev1s=ev1s, ev1c=ev1c, REs=REs, REc=REc)
    mc_results[key] = dict(
        label=label,
        hsi_s_med=float(np.median(Hs)),
        hsi_c_med=float(np.median(Hc)),
        frac_hsi_s_gt1=float((Hs > 1.0).mean()),
        frac_hsi_s_ge_real=float((Hs >= real_hsi_s).mean()),
        frac_hsi_c_gt1=float((Hc > 1.0).mean()),
        ev1_s_mean=float(ev1s.mean()),
        ev1_s_max=float(ev1s.max()),
        ev1_c_mean=float(ev1c.mean()),
        re_s_gt0=float((REs > 0).mean()),
        re_s_p99=float(np.percentile(REs, 99)),
        re_s_ge050=float((REs >= 0.50).mean()),
        re_c_gt0=float((REc > 0).mean()),
        re_c_p99=float(np.percentile(REc, 99)),
        re_c_ge050=float((REc >= 0.50).mean()),
    )

metrics['real_pca'] = dict(hsi_s=real_hsi_s, hsi_c=real_hsi_c, ev1_s=real_ev1_s, ev1_c=real_ev1_c)
metrics['mc'] = mc_results

# Figure 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={'width_ratios': [1.05, 1.15]})
keys = [k for k, _ in model_specs]
labels = [lbl for _, lbl in model_specs]
y_pos = np.arange(len(keys))

data_ev1 = [100 * mc_arrays[k]['ev1s'] for k in keys]
bp = ax1.boxplot(data_ev1, positions=y_pos, vert=False, widths=0.52, patch_artist=True,
                 showfliers=False, whis=[1, 99],
                 medianprops=dict(color='#111111', linewidth=1.3),
                 whiskerprops=dict(color=C_GRAY, linewidth=0.9),
                 capprops=dict(color=C_GRAY, linewidth=0.9))
for patch, k in zip(bp['boxes'], keys):
    patch.set_facecolor(C_RED if k == 'acf_raw' else C_BLUE)
    patch.set_alpha(0.75 if k == 'acf_raw' else 0.55)
    patch.set_edgecolor('#222222')
    patch.set_linewidth(0.7)
for i, k in enumerate(keys):
    ax1.plot(100 * mc_arrays[k]['ev1s'].max(), i, 'd', color='#444444', markersize=3.5, zorder=4)

ax1.axvline(100 * real_ev1_s, color=C_RED, linestyle='--', linewidth=1.3)
ax1.text(100 * real_ev1_s - 0.8, 3.7, f'Observed MBH98\nshort-centred\n({100*real_ev1_s:.1f}%)',
         color=C_RED, fontsize=7.8, ha='right', va='top', fontweight='bold')
ax1.axvline(100 * real_ev1_c, color=C_GREEN, linestyle=':', linewidth=1.2)
ax1.text(100 * real_ev1_c + 0.7, 0.05, f'Observed\nfull-centred\n({100*real_ev1_c:.1f}%)',
         color=C_GREEN, fontsize=7.5, ha='left', va='bottom')
ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels)
ax1.set_xlabel('Variance explained by North American PC1 (%)')
ax1.set_xlim(0, 42)
ax1.grid(axis='x')
ax1.set_title('(a) Leading-component variance fraction', loc='left', fontweight='bold')

x = np.arange(len(keys))
w = 0.26
p_hsi = [100 * mc_results[k]['frac_hsi_s_ge_real'] for k in keys]
p_res = [100 * mc_results[k]['re_s_ge050'] for k in keys]
p_rec = [100 * mc_results[k]['re_c_ge050'] for k in keys]
ax2.bar(x - w, p_hsi, width=w, color=C_AMBER, edgecolor='#222222', linewidth=0.5, label=r'PC1 $\mathrm{HSI} \geq 1.62$ (short-c.)')
ax2.bar(x,     p_res, width=w, color=C_BLUE,  edgecolor='#222222', linewidth=0.5, label=r'22-proxy $\mathrm{RE} \geq 0.50$ (short-c.)')
ax2.bar(x + w, p_rec, width=w, color=C_GREEN, edgecolor='#222222', linewidth=0.5, label=r'22-proxy $\mathrm{RE} \geq 0.50$ (full-c.)')
for i in range(len(keys)):
    if p_hsi[i] >= 0.5:
        ax2.text(x[i] - w, p_hsi[i] + 1.0, f'{p_hsi[i]:.1f}', ha='center', va='bottom', fontsize=6.8)
    if p_res[i] >= 0.5:
        ax2.text(x[i], p_res[i] + 1.0, f'{p_res[i]:.1f}', ha='center', va='bottom', fontsize=6.8)
    if p_rec[i] >= 0.5:
        ax2.text(x[i] + w, p_rec[i] + 1.0, f'{p_rec[i]:.1f}', ha='center', va='bottom', fontsize=6.8)
ax2.set_xticks(x)
ax2.set_xticklabels(['White\nnoise', 'Detrended\nAR(1)', 'Pre-1902\nACF', 'Detrended\nACF', 'Raw ACF\n(audit)'], fontsize=7.8)
ax2.set_ylabel('Share of 1,000 null trials (%)')
ax2.set_ylim(0, 62)
ax2.grid(axis='y')
ax2.legend(frameon=False, loc='upper left')
ax2.set_title('(b) Null exceedance of observed MBH98 benchmarks', loc='left', fontweight='bold')
fig.tight_layout(w_pad=1.8)
fig.savefig(os.path.join(FIG_DIR, 'fig1_mc_controls.pdf'), bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. AD 1400 weights vs contributions & stepwise 1400-1600 RE
# ---------------------------------------------------------------------------
r1400 = mbh.run_matrix(I, yrs, Xpub, [1])
Xs = r1400['Xs']
beta = r1400['beta'][:, 0]
x1 = (Xs @ beta) / np.dot(beta, beta)
rpc_u = x1 * I.sd[0] / I.weight0[0] + I.datave[0]
sc = np.sqrt((I.pcs[I.cal, 0]**2).mean()) / np.sqrt((rpc_u[cal_idx]**2).mean())
w_exact = (beta / np.dot(beta, beta)) * (I.sd[0] / I.weight0[0]) * sc * I.nhvec[0]
pre = yrs < 1902

weight_rows = []
for j, name in enumerate(nms):
    dx = float(Xs[~pre, j].mean() - Xs[pre, j].mean())
    weight_rows.append(dict(name=name, w=float(w_exact[j]), abs_w=float(abs(w_exact[j])), dx=dx, contrib=float(w_exact[j] * dx)))
weight_rows.sort(key=lambda d: -d['abs_w'])
metrics['ad1400_weights'] = weight_rows

lines = open(os.path.join(mbh.ROOT, 'PROXY', 'mbh98datasummary.txt')).read().splitlines()
gray = set()
for l in lines:
    p = l.split()
    if len(p) >= 6 and 'GRAYBILL' in l.upper() and re.match(r'^[A-Za-z]+\d+[A-Za-z]?$', p[0]):
        gray.add(p[0].lower())
na = D['names'][D['region'] == 'NOAMER']
GR = [str(n0) for n0 in na if n0.replace('.txt', '') in gray or n0.replace('.txt', '').rstrip('x') in gray]

step_sens = {}
for s in [1400, 1450, 1500, 1600]:
    step_sens[str(s)] = {}
    for lab, drop, excl in [
        ('pub', [], []),
        ('nogray', [], GR),
        ('nogaspe', ['treeline11.dat'], ['cana036.txt']),
        ('neither', ['treeline11.dat'], GR + ['cana036.txt']),
    ]:
        ys, Xm, nm_s = mbh.step_matrix(s, D, exclude_series=excl)
        keep = [i for i, nn in enumerate(nm_s) if nn not in drop]
        r = mbh.run_matrix(I, ys, Xm[:, keep], mbh.EVS[s])
        st = V.stats(r); c = V.cal_stats(r)
        p_m = ys < 1902
        step_sens[str(s)][lab] = dict(
            n=len(keep), blade=float(r['nh'][~p_m].mean() - r['nh'][p_m].mean()),
            calRE=float(c['RE']), verRE=float(st['RE']), verCE=float(st['CE']), ver_r2=float(st['r2'])
        )
metrics['step_sensitivity'] = step_sens

# Figure 2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={'width_ratios': [1.18, 1.0]})
top_show = [
    ('treeline11.dat', 'Gaspé cedar'),
    ('NOAMER:pc06', 'NOAMER PC6'),
    ('NOAMER:pc01', 'NOAMER PC1'),
    ('tasmania.dat', 'Tasmania'),
    ('quelc2-o18.dat', 'Quelccaya 2 $\\delta^{18}$O'),
    ('quelc1-o18.dat', 'Quelccaya 1 $\\delta^{18}$O'),
    ('fenno-new.dat', 'Fennoscandia'),
    ('svalbard.dat', 'Svalbard'),
    ('urals-new.dat', 'Northern Urals'),
]
w_map = {d['name']: d for d in weight_rows}
y2 = np.arange(len(top_show))[::-1]
abs_ws = [w_map[k]['abs_w'] for k, _ in top_show]
contribs = [w_map[k]['contrib'] for k, _ in top_show]
lbls = [l for _, l in top_show]
h = 0.36
ax1.barh(y2 + h/2, abs_ws, height=h, color=C_BLUE, edgecolor='#222222', linewidth=0.5, label=r'Calibration weight $|w_j|$ ($^\circ$C / SD)')
ax1.barh(y2 - h/2, contribs, height=h, color=C_AMBER, edgecolor='#222222', linewidth=0.5, label=r'Mean-shift contrib. $w_j \Delta \bar{X}_j$ ($^\circ$C)')
ax1.axvline(0, color='#333333', linewidth=0.8)
ax1.set_yticks(y2)
ax1.set_yticklabels(lbls, fontsize=8.0)
ax1.set_xlabel(r'Magnitude ($^\circ$C / SD  or  $^\circ$C)')
ax1.set_xlim(-0.018, 0.105)
ax1.grid(axis='x')
ax1.legend(frameon=False, loc='lower right', fontsize=7.5)
ax1.set_title('(a) AD 1400 calibration weights vs. rise shares', loc='left', fontweight='bold')

steps_plot = ['1400', '1450', '1500', '1600']
xp = np.arange(len(steps_plot))
bw = 0.19
ax2.bar(xp - 1.5*bw, [step_sens[s]['pub']['verRE'] for s in steps_plot], width=bw, color=C_GRAY, edgecolor='#222222', linewidth=0.5, label='Published')
ax2.bar(xp - 0.5*bw, [step_sens[s]['nogray']['verRE'] for s in steps_plot], width=bw, color=C_BLUE, edgecolor='#222222', linewidth=0.5, label='No Graybill (26)')
ax2.bar(xp + 0.5*bw, [step_sens[s]['nogaspe']['verRE'] for s in steps_plot], width=bw, color=C_AMBER, edgecolor='#222222', linewidth=0.5, label='No Gaspé')
ax2.bar(xp + 1.5*bw, [step_sens[s]['neither']['verRE'] for s in steps_plot], width=bw, color=C_RED, edgecolor='#222222', linewidth=0.5, label='Neither')
ax2.axhline(0, color='#222222', linewidth=0.9)
ax2.text(0 + 1.5*bw, -0.68, '−0.65', ha='center', va='top', fontsize=7.0, color=C_RED, fontweight='bold')
for idx, s in enumerate(steps_plot[1:], start=1):
    val = step_sens[s]['neither']['verRE']
    ax2.text(idx + 1.5*bw, val + 0.02, f'+{val:.2f}', ha='center', va='bottom', fontsize=6.7, color=C_RED, fontweight='bold')
ax2.set_xticks(xp)
ax2.set_xticklabels(['AD 1400\n(1400–49)', 'AD 1450\n(1450–99)', 'AD 1500\n(1500–99)', 'AD 1600\n(1600–49)'], fontsize=8.0)
ax2.set_ylabel('Verification RE (1854–1901)')
ax2.set_ylim(-0.82, 0.66)
ax2.grid(axis='y')
ax2.legend(frameon=False, loc='lower right', bbox_to_anchor=(1.0, 0.05), fontsize=7.6, ncol=1)
ax2.set_title('(b) Stepwise RE after excluding disputed proxies', loc='left', fontweight='bold')
fig.tight_layout(w_pad=1.6)
fig.savefig(os.path.join(FIG_DIR, 'fig2_weights_and_steps.pdf'), bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Step 1820 regional verification & Section 7 local temperature bug fixes
# ---------------------------------------------------------------------------
y18, X18, nm18 = mbh.step_matrix(1820, D)
drop_inst = ['temp-', 'prec-', 'england', 'europe']
keep_pr = [i for i, nn in enumerate(nm18) if not any(nn.startswith(d) for d in drop_inst)]
keep_in = [i for i, nn in enumerate(nm18) if any(nn.startswith(d) for d in drop_inst)]

lons = I.lon[V.nhidx]; lats = I.lat[V.nhidx]
lons_w = np.where(lons > 180, lons - 360, lons)
eur_mask = (lons_w >= -15) & (lons_w <= 45) & (lats >= 35) & (lats <= 72)

def eval_region(r, mask):
    sub = V.nhidx[mask]
    w_sub = I.cs[sub] / I.cs[sub].sum()
    v_sub = V.ann[:48, sub] @ w_sub
    k_all = np.arange(16)
    svec_sub = I.S[k_all] * (I.sigma[sub, None] * I.eof[sub][:, k_all]).sum(0) / I.cs[sub].sum()
    kk = [e - 1 for e in r['evs']]
    c_sub = (r['rpc'][(r['yrs'] >= 1854) & (r['yrs'] <= 1901)]) @ svec_sub[kk]
    re_v = 1 - ((v_sub - c_sub)**2).sum() / (v_sub**2).sum()
    ce_v = 1 - ((v_sub - c_sub)**2).sum() / ((v_sub - v_sub.mean())**2).sum()
    r2_v = np.corrcoef(v_sub, c_sub)[0, 1]**2
    return dict(RE=float(re_v), CE=float(ce_v), r2=float(r2_v))

reg1820 = {}
for key, idxs, evs in [
    ('ALL', list(range(len(nm18))), mbh.EVS[1820]),
    ('PR', keep_pr, mbh.EVS[1820]),
    ('IN', keep_in, [1, 2]),
]:
    r = mbh.run_matrix(I, y18, X18[:, idxs], evs)
    st = V.stats(r); c = V.cal_stats(r)
    reg1820[key] = dict(
        cal_detr=float(c['r2_detr']),
        all_RE=float(st['RE']), all_CE=float(st['CE']), all_r2=float(st['r2']),
        eur=eval_region(r, eur_mask),
        noneur=eval_region(r, ~eur_mask),
    )
metrics['step1820_regional'] = reg1820

G = temp.load_grid() / 100.
yr_g = 1854 + np.arange(1680) // 12; mon_g = np.arange(1680) % 12
def cell(lat, lon):
    lon = lon % 360; i = int(np.floor(lon/5)); k = int(np.floor((90-lat)/5)); return G[:, k, i]
def season(s, months, lo=1902, hi=1980):
    out = []
    for y0 in range(lo, hi+1):
        if months == [11, 0, 1]:
            m = ((yr_g == y0-1) & (mon_g == 11)) | ((yr_g == y0) & np.isin(mon_g, [0, 1]))
        else:
            m = (yr_g == y0) if months is None else ((yr_g == y0) & np.isin(mon_g, months))
        v = s[m]
        out.append(np.nanmean(v) if (~np.isnan(v)).sum() == len(v) else np.nan)
    return np.array(out)
def detr_nan(x):
    t = np.arange(len(x)); ok = ~np.isnan(x); p = np.polyfit(t[ok], x[ok], 1); return x - np.polyval(p, t)
def cor_nan(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b); return float(np.corrcoef(a[ok], b[ok])[0, 1])

local_fix = {}
j = nms.index('westgreen-o18.dat')
ta = season(cell(66, -45), None); tj = season(cell(66, -45), [5, 6, 7])
local_fix['westgreen'] = dict(audit=0.0, fixed_ann=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(ta)),
                              fixed_jja=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(tj)))
j = nms.index('npatagonia.dat')
tj = season(cell(-38, -68), [5, 6, 7]); td = season(cell(-38, -68), [11, 0, 1])
local_fix['npatagonia'] = dict(audit=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(tj)),
                               fixed_djf=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(td)))
j = nms.index('tasmania.dat')
tj = season(cell(-43, 148), [5, 6, 7]); td = season(cell(-43, 148), [11, 0, 1]); ta = season(cell(-43, 148), None)
local_fix['tasmania'] = dict(audit=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(tj)),
                             fixed_djf=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(td)),
                             fixed_ann=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(ta)))
j = nms.index('treeline11.dat')
tj = season(cell(48.58, -65.92), [5, 6, 7])
sm11 = lambda a: np.convolve(a, np.ones(11)/11, 'valid')
local_fix['gaspe'] = dict(audit=cor_nan(detr_nan(Xpub[cal_idx, j]), detr_nan(tj)),
                          smooth11_detr=cor_nan(detr_nan(sm11(Xpub[cal_idx, j])), detr_nan(sm11(tj))),
                          smooth11_raw=cor_nan(sm11(Xpub[cal_idx, j]), sm11(tj)))
metrics['local_fix'] = local_fix

# Figure 3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={'width_ratios': [1.14, 1.02]})
cats = ['Full-NH cal.\ndetrended $r^2$', 'Europe verif.\n$r^2$ (64 cells)', 'Non-Europe\nverif. RE (108)', 'Non-Europe\nverif. CE (108)']
x3 = np.arange(len(cats))
w3 = 0.25
v_all = [reg1820['ALL']['cal_detr'], reg1820['ALL']['eur']['r2'], reg1820['ALL']['noneur']['RE'], reg1820['ALL']['noneur']['CE']]
v_pr  = [reg1820['PR']['cal_detr'],  reg1820['PR']['eur']['r2'],  reg1820['PR']['noneur']['RE'],  reg1820['PR']['noneur']['CE']]
v_in  = [reg1820['IN']['cal_detr'],  reg1820['IN']['eur']['r2'],  reg1820['IN']['noneur']['RE'],  reg1820['IN']['noneur']['CE']]
ax1.bar(x3 - w3, v_all, width=w3, color=C_GRAY, edgecolor='#222222', linewidth=0.5, label='1820 All (112)')
ax1.bar(x3,      v_pr,  width=w3, color=C_BLUE, edgecolor='#222222', linewidth=0.5, label='1820 Pure Proxies (88)')
ax1.bar(x3 + w3, v_in,  width=w3, color=C_RED,  edgecolor='#222222', linewidth=0.5, label='1820 Inst. Only (24)')
ax1.axhline(0, color='#222222', linewidth=0.8)
ax1.text(3 + w3, v_in[3] - 0.04, '−1.21', ha='center', va='top', fontsize=6.9, color=C_RED, fontweight='bold')
ax1.set_xticks(x3)
ax1.set_xticklabels(cats, fontsize=7.5)
ax1.set_ylabel('Skill statistic')
ax1.set_ylim(-1.42, 0.98)
ax1.grid(axis='y')
ax1.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.01, 0.02), fontsize=7.4)
ax1.set_title('(a) Step 1820 geographic & calibration skill', loc='left', fontweight='bold')

loc_labels = ['West Greenland\n(key typo)', 'N. Patagonia\n(JJA → DJF)', 'Tasmania\n(JJA → DJF)', 'Gaspé cedar\n(annual → 11-yr)']
y_loc = np.arange(len(loc_labels))[::-1]
aud_vals = [0.0, local_fix['npatagonia']['audit'], local_fix['tasmania']['audit'], local_fix['gaspe']['audit']]
fix_vals = [local_fix['westgreen']['fixed_ann'], local_fix['npatagonia']['fixed_djf'], local_fix['tasmania']['fixed_djf'], local_fix['gaspe']['smooth11_detr']]
h3 = 0.34
ax2.barh(y_loc + h3/2, aud_vals, height=h3, color=C_LIGHT, edgecolor='#222222', linewidth=0.5, label='Reported by audit')
ax2.barh(y_loc - h3/2, fix_vals, height=h3, color=C_GREEN, edgecolor='#222222', linewidth=0.5, label='Corrected / decadal')
ax2.axvline(0, color='#222222', linewidth=0.8)
ax2.axvline(0.22, color=C_GRAY, linestyle=':', linewidth=1.0)
ax2.text(0.24, 3.44, '95% ($n=79$)', fontsize=6.9, color=C_GRAY, va='top')
ax2.text(0.012, 3 + h3/2, 'dropped (NaN)', fontsize=6.3, color=C_RED, va='center', style='italic')
for i, v in enumerate(fix_vals):
    ax2.text(v + 0.015, y_loc[i] - h3/2, f'+{v:.2f}', fontsize=7.3, va='center', color='#111111', fontweight='bold')
ax2.set_yticks(y_loc)
ax2.set_yticklabels(loc_labels, fontsize=7.8)
ax2.set_xlabel('Detrended local temperature correlation ($r$)')
ax2.set_xlim(-0.11, 0.85)
ax2.set_ylim(-0.55, 3.60)
ax2.grid(axis='x')
ax2.legend(frameon=False, loc='center right', bbox_to_anchor=(1.02, 0.38), fontsize=7.3)
ax2.set_title('(b) Corrections to local-temperature audit', loc='left', fontweight='bold')
fig.tight_layout(w_pad=1.6)
fig.savefig(os.path.join(FIG_DIR, 'fig3_verif_and_local.pdf'), bbox_inches='tight')
plt.close(fig)

with open(os.path.join(OUT_DIR, 'audit_verification_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)
print('Completed verification and figure generation.')
