"""Batched zone HMM with optional line-change emissions, Baum-Welch fit, and masked-event calibration.
States (actual frame): 0 home D zone, 1 neutral, 2 away D zone.
Line-change emission: each team independently makes an on-the-fly change in a second with probability c[rel zone],
rel zone = that team's D zone / neutral / O zone. use_changes=False -> c is the same in every zone (no information)."""
import numpy as np, collections
BINS = np.array([1, 2, 3, 5, 8, 13, 21]); NB = len(BINS); GMAX = 150
def kbin(k): return np.searchsorted(BINS, k, side='right') - 1

class HMM2:
    def __init__(self, p=None, use_changes=True):
        p = p or {}
        self.pDN = np.array(p.get('pDN', [0.07] * NB)); self.pDD = np.array(p.get('pDD', [0.006] * NB)); self.pN = np.array(p.get('pN', [0.15] * NB))
        self.rD = np.array(p.get('rD', [0.07] * NB)); self.rN = np.array(p.get('rN', [0.017] * NB))
        self.c = np.array(p.get('c', [0.03, 0.03, 0.03])); self.use_changes = use_changes; self.tau = p.get('tau', 1.0); self.eps = p.get('eps', 0.0); self.ep = p.get('ep', 1.0); self.eps_type = p.get('eps_type')
    def mats(self):
        M = np.zeros((NB, 3, 3))
        for b in range(NB):
            a, d, n = self.pDN[b], self.pDD[b], self.pN[b]; M[b] = [[1 - a - d, a, d], [n / 2, 1 - n, n / 2], [d, a, 1 - a - d]]
        e1 = np.stack([self.rD, self.rN, self.rD], 1); return M, e1, 1 - e1
    def cvec(self):
        c = self.c if self.use_changes else np.full(3, self.c.mean())
        return np.array([c[0], c[1], c[2]]), np.array([c[2], c[1], c[0]])   # home team, away team by state
    def emissions(self, grp, g, hidden=None, eps1=None):
        """grp: list of gap tuples sharing length g. returns em (n,g,3), start (n,), plus arrays."""
        M, e1, e0 = self.mats(); n = len(grp); bi = kbin(np.arange(1, g + 1))
        em = np.repeat(e0[bi][None], n, 0).copy()
        typ = np.array([x[4] for x in grp]); z1 = np.array([x[6] for x in grp])
        e1v = np.full(n, self.eps) if eps1 is None else np.asarray(eps1)
        soft = np.where(np.arange(3)[None] == z1[:, None], 1 - e1v[:, None], e1v[:, None] / 2)
        last = np.where(typ[:, None] == 'E', e1[bi[-1]][None], e0[bi[-1]][None]) * soft
        last = np.where((typ == 'F')[:, None], e0[bi[-1]][None], last); em[:, -1] = last
        if hidden is not None:
            em[np.arange(n), hidden - 1] = e1[bi[hidden - 1]]
        ch_h = np.stack([x[7] for x in grp]).astype(float); ch_a = np.stack([x[8] for x in grp]).astype(float)
        vh, va = self.cvec()
        em *= np.where(ch_h[..., None] == 1, vh, 1 - vh) * np.where(ch_a[..., None] == 1, va, 1 - va)
        if self.ep != 1.0: em = em ** self.ep
        return em, np.array([x[5] for x in grp]), ch_h, ch_a, M[bi]
    tau = 1.0
    def fb(self, grp, g, hidden=None, masks=None, eps0=None, eps1=None):
        em, start, ch_h, ch_a, Ms = self.emissions(grp, g, hidden, eps1); n = len(grp)
        if masks is not None: em = em * masks   # (n, g, 3): tracked puck zones pin the state at the end of a second
        e0v = np.full(n, self.eps) if eps0 is None else np.asarray(eps0)
        al = np.zeros((n, g + 1, 3)); al[:, 0] = (e0v / 2)[:, None]; al[np.arange(n), 0, start] = 1 - e0v; ll = np.zeros(n)
        for k in range(1, g + 1):
            a = np.einsum('ni,ij->nj', al[:, k - 1], Ms[k - 1]) * em[:, k - 1]; s = a.sum(1); ll += np.log(s); al[:, k] = a / s[:, None]
        be = np.ones((n, g + 1, 3))
        for k in range(g, 0, -1):
            b = np.einsum('ij,nj->ni', Ms[k - 1], em[:, k - 1] * be[:, k]); be[:, k - 1] = b / b.sum(1, keepdims=True)
        X = al[:, :-1, :, None] * Ms[None] * (em * be[:, 1:])[:, :, None, :]
        X /= X.sum(axis=(2, 3), keepdims=True)
        if self.tau != 1.0:
            X = X ** self.tau; X /= X.sum(axis=(2, 3), keepdims=True)
        return X, ll, ch_h, ch_a
    def em_fit(self, gaps, iters=30, tol=1.0, verbose=True):
        groups = collections.defaultdict(list)
        for x in gaps:
            if 1 <= x[3] <= GMAX: groups[x[3]].append(x)
        prev = -np.inf
        for it in range(iters):
            z = lambda: np.zeros(NB)
            tDN, tDD, tN, oD, oN, evD, evN, sD, sN = (z() for _ in range(9)); cnum = np.zeros(3); cden = np.zeros(3); LL = 0
            for g, grp in groups.items():
                X, ll, ch_h, ch_a = self.fb(grp, g); LL += ll.sum(); bi = kbin(np.arange(1, g + 1))
                st = X.sum(3); en = X.sum(2)
                np.add.at(oD, bi, (st[..., 0] + st[..., 2]).sum(0)); np.add.at(oN, bi, st[..., 1].sum(0))
                np.add.at(tDN, bi, (X[..., 0, 1] + X[..., 2, 1]).sum(0)); np.add.at(tDD, bi, (X[..., 0, 2] + X[..., 2, 0]).sum(0))
                np.add.at(tN, bi, (X[..., 1, 0] + X[..., 1, 2]).sum(0))
                np.add.at(sD, bi, (en[..., 0] + en[..., 2]).sum(0)); np.add.at(sN, bi, en[..., 1].sum(0))
                typ = np.array([x[4] for x in grp]) == 'E'
                evD[bi[-1]] += (en[typ, -1, 0] + en[typ, -1, 2]).sum(); evN[bi[-1]] += en[typ, -1, 1].sum()
                # change emissions by team-relative zone: home rel = state, away rel = 2 - state
                for r in range(3):
                    cnum[r] += (en[..., r] * ch_h).sum() + (en[..., 2 - r] * ch_a).sum(); cden[r] += en[..., r].sum() + en[..., 2 - r].sum()
            self.pDN, self.pDD, self.pN = tDN / oD, tDD / oD, tN / oN; self.rD, self.rN = evD / sD, evN / sN; self.c = cnum / cden
            if verbose: print(f'iter {it} loglik {LL:.0f} c(own D, N, own O) = {np.round(self.c, 4)}', flush=True)
            if LL - prev < tol: break
            prev = LL
        self.loglik = LL; return LL
    def predict_hidden(self, masked):
        """posterior over the zone at the end of the hidden second for masked cases; returns (probs n x 3, true zone, m, G-m)."""
        groups = collections.defaultdict(list)
        for x in masked:
            if 2 <= x[3] <= GMAX: groups[x[3]].append(x)
        P, Z, Mm, Rm = [], [], [], []
        for g, grp in groups.items():
            m = np.array([x[9] for x in grp]); X, _, _, _ = self.fb(grp, g, hidden=m)
            P.append(X[np.arange(len(grp)), m - 1].sum(1)); Z.append(np.array([x[10] for x in grp])); Mm.append(m); Rm.append(g - m)
        return np.vstack(P), np.concatenate(Z), np.concatenate(Mm), np.concatenate(Rm)
    def anchor_eps(self, kk):
        """misplacement probability for an anchor (type, near_blue) when per-type trust is enabled."""
        if kk is None or not getattr(self, 'eps_type', None): return self.eps
        return self.eps_type.get(f'{kk[0]}|{kk[1]}', self.eps_type.get(kk[0], self.eps))
    def params(self):
        return dict(eps_type=self.eps_type, tau=self.tau, eps=self.eps, ep=self.ep, pDN=self.pDN.tolist(), pDD=self.pDD.tolist(), pN=self.pN.tolist(), rD=self.rD.tolist(), rN=self.rN.tolist(), c=self.c.tolist())

def persistent_crossings(h, grp, g, masks=None, eps0=None, eps1=None, pre=2, post=2):
    """Pairwise posteriors X plus probabilities of 'real' crossings at each second k (0-based index into the gap):
    EX[n,k,j]: puck in D zone Zj (j=0 home D, j=1 away D) at the end of seconds k-pre..k-1, and out of Zj at the end of seconds k..k+post
    EN[n,k,j]: puck out of Zj at the end of seconds k-pre..k-1, and in Zj at the end of seconds k..k+post
    (windows are truncated at the gap's ends; the gap's start state is known up to eps0)."""
    em, start, ch_h, ch_a, Ms = h.emissions(grp, g, None, eps1); n = len(grp)
    if masks is not None: em = em * masks
    e0v = np.full(n, h.eps) if eps0 is None else np.asarray(eps0)
    a0 = np.zeros((n, 3)) + (e0v / 2)[:, None]; a0[np.arange(n), start] = 1 - e0v
    al = np.zeros((n, g + 1, 3)); al[:, 0] = a0
    for k in range(1, g + 1):
        a = np.einsum('ni,ij->nj', al[:, k - 1], Ms[k - 1]) * em[:, k - 1]; al[:, k] = a / a.sum(1, keepdims=True)
    be = np.ones((n, g + 1, 3))
    for k in range(g, 0, -1):
        b = np.einsum('ij,nj->ni', Ms[k - 1], em[:, k - 1] * be[:, k]); be[:, k - 1] = b / b.sum(1, keepdims=True)
    X = al[:, :-1, :, None] * Ms[None] * (em * be[:, 1:])[:, :, None, :]; X /= X.sum(axis=(2, 3), keepdims=True)
    EX = np.zeros((n, g, 2)); EN = np.zeros((n, g, 2))
    K = np.arange(g)                                   # crossing into state index k+1
    s0 = np.maximum(0, K + 1 - pre - 1); s1 = np.minimum(g, K + 1 + post)
    for j, Zs in enumerate((0, 2)):
        inZ = (np.arange(3) == Zs).astype(float); outZ = 1 - inZ
        for arr, before, after in ((EX, inZ, outZ), (EN, outZ, inZ)):
            v0 = al[:, s0]                                  # (n, g, 3)
            first_constrained = (s0 >= K + 1 - pre)         # start state itself lies in the 'before' window
            vr = v0 * np.where(first_constrained[None, :, None], before[None, None], 1.0); vu = v0.copy()
            for step in range(1, pre + post + 2):
                t = s0 + step; active = t <= s1                 # (g,)
                tt = np.minimum(t, g)
                Mt = Ms[tt - 1]                                 # (g, 3, 3)
                et = em[:, tt - 1]                              # (n, g, 3)
                mask = np.where((t <= K)[:, None], before[None], after[None])   # (g, 3)
                nr = np.einsum('nki,kij->nkj', vr, Mt) * et * mask[None]; nu = np.einsum('nki,kij->nkj', vu, Mt) * et
                sc = nu.sum(2, keepdims=True)
                vr = np.where(active[None, :, None], nr / sc, vr); vu = np.where(active[None, :, None], nu / sc, vu)
            bend = be[:, s1]                                    # (n, g, 3)
            arr[:, :, j] = (vr * bend).sum(2) / (vu * bend).sum(2)
    return X, EX, EN
