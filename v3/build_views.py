import sys, json, glob, os, numpy as np, pandas as pd
from scipy.stats import percentileofscore as pos
sys.path.insert(0, '/home/claude/v3'); import markov as mk
O = 'out/v3'; R = 0.0018426269856712928 / 1.0037843174898304
cur = json.load(open('v3/current_team.json')); PT = json.load(open('v3/player_teams.json')); CHR = json.load(open('v3/season_teams_chrono.json'))
LAB = {'20232024': '2023-24', '20242025': '2024-25', '20252026': '2025-26', '20262027': '2026-27'}
posn = {int(k): v for k, v in json.load(open('v3/positions.json')).items()}
def season_team(p, s):
    d = {k.split('|')[1]: n for k, n in PT.get(str(int(p)), {}).items() if k.split('|')[0] == LAB[s]}
    return max(d, key=d.get) if d else ''
def build(view, terr_file, comp_tag, team_fn):
    T = pd.read_csv(f'{O}/{terr_file}')
    C = mk.convert(comp_tag)[0]
    sec = 'terr_secs_w' if 'terr_secs_w' in T else 'terr_secs'
    A = T[['player_id', 'name', 'grp', sec, 'oz_min60_for', 'oz_min60_against', 'oz_min60_net'] + [c for c in ('oz_min60_net_sd',) if c in T]].rename(columns={sec: 'secs'})
    A['x'] = A.oz_min60_net * 60 * R; A['f'] = A.oz_min60_for * 60 * R; A['a'] = A.oz_min60_against * 60 * R
    A = A.merge(C[['player_id', 'exit_off_xg60', 'exit_def_xg60', 'entry_off_xg60', 'entry_def_xg60']], on='player_id', how='left')
    for col, out in [('x', 'tp'), ('exit_off_xg60', 'eop'), ('exit_def_xg60', 'edp'), ('entry_off_xg60', 'nop'), ('entry_def_xg60', 'ndp')]:
        v = np.full(len(A), np.nan)
        for g in ('F', 'D'):
            k = (A.grp == g).values; ref = A.loc[k & (A.secs >= 15000), col].dropna().values
            v[k] = [pos(ref, z, kind='strict') if pd.notna(z) else np.nan for z in A.loc[k, col]]
        A[out] = v
    A = A[(A.secs >= 600) & A.eop.notna()]
    rec = []
    for _, r in A.iterrows():
        t, off, ts = team_fn(r.player_id)
        sd = {'sd': round(r.oz_min60_net_sd * 60 * R, 4)} if 'oz_min60_net_sd' in A else {}      # of x, for the card's 90% range; single seasons only
        rec.append(dict(i=int(r.player_id), n=r['name'], t=t, ts=ts, o=int(off), g=r.grp, p=posn.get(r.player_id, r.grp), m=round(r.secs / 60),
                        x=round(r.x, 4), **sd, f=round(r.f, 4), a=round(r.a, 4), tp=round(r.tp, 1), eop=round(r.eop, 1), edp=round(r.edp, 1), nop=round(r.nop, 1), ndp=round(r.ndp, 1),
                        eo=round(r.exit_off_xg60, 4), ed=round(r.exit_def_xg60, 4), no=round(r.entry_off_xg60, 4), nd=round(r.entry_def_xg60, 4)))   # the parts' own values, for the card's beeswarms
    with open(f'site/data_{view}.json', 'w') as fo: fo.write('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in rec) + '\n]\n')
    print(view, len(rec), sum(x['m'] >= 250 for x in rec))
def current(p):
    t = cur['roster'].get(str(int(p)))
    if t: return t, 0, [t]
    l = cur['last_game'].get(str(int(p)), ''); return l, 1, [l] if l else []
which = sys.argv[1:] or ['2324', '2425', '2526', '2627']
for v in which:
    if v in ('2324', '2425', '2526', '2627'):
        s = '20' + v[:2] + '20' + v[2:]
        build(v, f'territory_rapm_season_{s}.csv', s, (lambda s: (lambda p: (lambda ts: (', '.join(ts), 0, ts))(CHR[s].get(str(int(p)), [season_team(p, s)] if season_team(p, s) else []))))(s))
    if v == 'w2326': build('w2326', 'territory_rapm_w2326.csv', 'w2326', lambda p: (lambda t: (t, 0, [t] if t else []))(season_team(p, '20252026')))
    if v == 'cur': build('cur', 'territory_rapm_pooled3_v8.csv', 'pooled3', current)
