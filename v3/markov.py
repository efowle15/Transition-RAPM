"""Convert the four per-second transition effects into expected goals per 60 via a 3-state Markov chain.
States for team A: A's D zone, neutral zone, A's O zone. Per second:
  A's D zone -> neutral at x_A (A's exit rate);   neutral -> A's O zone at e_A;  neutral -> A's D zone at e_B;
  A's O zone -> neutral at x_B (opponent's exit rate).
Stationary shares give O-zone minus D-zone time; times league 5v5 xG per O-zone second = transition xG/60.
A player's four (position-centered) logit effects shift the matching rates while he is on the ice; all else league average.
usage: python markov.py TAG   (reads out/v3/ratings_kind{0,1}_TAG.csv and v3/coef_kind{0,1}_TAG.pkl)"""
import sys, pickle, numpy as np, pandas as pd
R_OZ = 0.0018426269856712928      # league 5v5 xG per second of O-zone time (v4 zone model; xG fit 2023-24..2025-26)
sig = lambda z: 1 / (1 + np.exp(-z)); logit = lambda p: np.log(p / (1 - p))

def net_xg60(xA, eA, eB, xB):
    """vectorized stationary distribution of the 3-state chain; returns 3600 * R_OZ * (pi_O - pi_D)."""
    # balance: pi_D * xA = pi_N * eB ; pi_O * xB = pi_N * eA  -> pi_D = pi_N eB / xA, pi_O = pi_N eA / xB
    pD = eB / xA; pO = eA / xB; s = pD + 1 + pO
    return 3600 * R_OZ * (pO - pD) / s, pD / s, 1 / s, pO / s

def convert(tag, out=None):
    ex = pd.read_csv(f'/home/claude/out/v3/ratings_kind0_{tag}.csv'); en = pd.read_csv(f'/home/claude/out/v3/ratings_kind1_{tag}.csv')
    p_x = pickle.load(open(f'/home/claude/v3/coef_kind0_{tag}.pkl', 'rb'))['p0']; p_e = pickle.load(open(f'/home/claude/v3/coef_kind1_{tag}.pkl', 'rb'))['p0']
    M = ex.rename(columns={'off_secs_w': 'exit_off_secs_w', 'def_secs_w': 'exit_def_secs_w', 'off_secs': 'exit_off_secs', 'def_secs': 'exit_def_secs',
                           'off_logit': 'exit_off_logit', 'def_logit': 'exit_def_logit'}).merge(
        en[['player_id', 'off_secs_w', 'def_secs_w', 'off_secs', 'def_secs', 'off_logit', 'def_logit']].rename(columns={
            'off_secs_w': 'entry_off_secs_w', 'def_secs_w': 'entry_def_secs_w', 'off_secs': 'entry_off_secs', 'def_secs': 'entry_def_secs',
            'off_logit': 'entry_off_logit', 'entry_def_logit': 'x', 'def_logit': 'entry_def_logit'}), on='player_id', how='outer').fillna(
        {c: 0 for c in ['exit_off_logit', 'exit_def_logit', 'entry_off_logit', 'entry_def_logit', 'exit_off_secs', 'exit_def_secs', 'entry_off_secs', 'entry_def_secs']})
    bx, be = logit(p_x), logit(p_e)
    base = net_xg60(p_x, p_e, p_e, p_x)[0]
    d = {}
    d['exit_off_xg60'] = net_xg60(sig(bx + M.exit_off_logit), p_e, p_e, p_x)[0] - base       # own exits
    d['exit_def_xg60'] = net_xg60(p_x, p_e, p_e, sig(bx + M.exit_def_logit))[0] - base       # opponents' exits (forecheck)
    d['entry_off_xg60'] = net_xg60(p_x, sig(be + M.entry_off_logit), p_e, p_x)[0] - base     # own entries
    d['entry_def_xg60'] = net_xg60(p_x, p_e, sig(be + M.entry_def_logit), p_x)[0] - base     # opponents' entries (NZ defense)
    tot, pD, pN, pO = net_xg60(sig(bx + M.exit_off_logit), sig(be + M.entry_off_logit), sig(be + M.entry_def_logit), sig(bx + M.exit_def_logit))
    for k, v in d.items(): M[k] = v
    M['transition_xg60'] = tot - base
    M['oz_share'] = pO; M['dz_share'] = pD; M['nz_share'] = pN
    # 5v5 TOI proxy: live seconds on ice (exit rows as either team + NZ seconds)
    M['live_5v5_secs_w'] = M.exit_off_secs_w.fillna(0) + M.exit_def_secs_w.fillna(0) + M.entry_off_secs_w.fillna(0)
    M['live_5v5_secs'] = M.exit_off_secs + M.exit_def_secs + M.entry_off_secs
    M['transition_xg_total_est'] = M.transition_xg60 * M.live_5v5_secs / 3600
    base_shares = net_xg60(p_x, p_e, p_e, p_x)
    if out: M.to_csv(out, index=False)
    return M, dict(p_exit=p_x, p_entry=p_e, base_shares=base_shares[1:])

if __name__ == '__main__':
    tag = sys.argv[1]; M, info = convert(tag, f'/home/claude/out/v3/transition_rapm_{tag}.csv'); print(info)
    for g in ('F', 'D'):
        print(M[(M.grp == g) & (M.live_5v5_secs_w > 20000)].sort_values('transition_xg60', ascending=False)[['name', 'transition_xg60', 'exit_off_xg60', 'exit_def_xg60', 'entry_off_xg60', 'entry_def_xg60', 'live_5v5_secs']].head(8).round(3).to_string())
