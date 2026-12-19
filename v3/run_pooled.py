"""Pooled, decayed fit: 2026-27 (1.0), 2025-26 (0.5), 2024-25 (0.25), 2023-24 (0.125)."""
import sys, time, resource, numpy as np, pandas as pd, pickle
sys.path.insert(0, '/home/claude/v3'); from fit import *
kind = int(sys.argv[1]); lam = float(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else 'pooled'
S = ['20232024', '20242025', '20252026', '20262027']; dec = {'20232024': 0.125, '20242025': 0.25, '20252026': 0.5, '20262027': 1.0}
if tag == 'pooled3': S = ['20242025', '20252026', '20262027']; dec = {'20242025': 0.25, '20252026': 0.5, '20262027': 1.0}
elif tag == 'w2326': S = ['20232024', '20242025', '20252026']; dec = {'20232024': 0.25, '20242025': 0.5, '20252026': 1.0}
elif tag != 'pooled': S = [tag]; dec = {tag: 1.0}
D = load(S, dec, kind); I, W, Y, pen, blocks = build(D)
for k in ('P', 'co', 'cd', 'venue', 'G'): D.pop(k)
print('rows', len(W), 'MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
t = time.time(); b = fit(I, W, Y, pen, lam, verbose=True); print('fit', round(time.time() - t), 's', flush=True)
R = ratings(D, I, W, Y, b, blocks)
# seasons/teams per player for labeling
p0 = np.sum(W * Y) / np.sum(W)
R.to_csv(f'/home/claude/out/v3/ratings_kind{kind}_{tag}.csv', index=False)
block_table(b, blocks, ['period_x_score', 'home', 'zone_duration', 'since_faceoff', 'faceoff_flags', 'fatigue_off', 'fatigue_def', 'coach_off', 'coach_def', 'venue']).to_csv(
    f'/home/claude/out/v3/context_kind{kind}_{tag}.csv', index=False)
pickle.dump(dict(b=b, blocks=[(n, o, s, p) for n, o, s, p, _ in blocks], p0=p0), open(f'/home/claude/v3/coef_kind{kind}_{tag}.pkl', 'wb'))
print('done p0', p0, 'peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
