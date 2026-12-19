"""Three-state hidden Markov model for the puck's zone between located play-by-play events.
States (actual frame): 0 = home team's defensive zone, 1 = neutral zone, 2 = away team's defensive zone.
Per-second parameters can vary with k = seconds since the last located event (piecewise-constant bins), because
crossings and event recording both cluster in time:
  pDN[k]  end zone -> neutral zone      pDD[k] end zone -> other end zone within one second
  pN[k]   neutral zone -> an end zone (split evenly)
  rD[k], rN[k]  chance a located event is recorded during the second, puck in an end zone / the neutral zone
A gap between anchors is summarized by (start, end, g, type):
  'E' next anchor is a located event g seconds later in zone `end` (event emitted in second g)
  'T' play stopped g seconds later and the stoppage reason pins the puck's zone (`end`)
  'F' play stopped g seconds later with no usable zone information (end = -1)
Canonical frame: start is 0 (an end zone) or 1 (neutral); for start 1 an end-zone endpoint is mirrored to 0."""
import numpy as np
BINS = np.array([1, 2, 3, 5, 8, 13, 21])          # bin b covers k in [BINS[b], BINS[b+1]); last bin open-ended
def kbin(k): return np.searchsorted(BINS, k, side='right') - 1

class HMM:
    def __init__(self, nb=None, **p):
        nb = nb or len(BINS)
        dflt = dict(pDN=0.07, pDD=0.006, pN=0.17, rD=0.07, rN=0.017)
        self.set(**{k: np.broadcast_to(np.asarray(p.get(k, dflt[k]), float), (nb,)).copy() for k in dflt})
    def set(self, pDN, pDD, pN, rD, rN):
        self.p = dict(pDN=np.asarray(pDN), pDD=np.asarray(pDD), pN=np.asarray(pN), rD=np.asarray(rD), rN=np.asarray(rN))
        nb = len(self.p['pDN']); self.M = np.zeros((nb, 3, 3))
        for b in range(nb):
            a, d, n = pDN[b], pDD[b], pN[b]
            self.M[b] = [[1 - a - d, a, d], [n / 2, 1 - n, n / 2], [d, a, 1 - a - d]]
        self.e1 = np.stack([rD, rN, rD], 1); self.e0 = 1 - self.e1
        self._cache = {}
    def xi(self, s, e, g, typ):
        """xi[k, a, b] = P(zone at end of second k = a, at end of second k+1 = b | data), k = 0..g-1; plus log-likelihood."""
        key = (s, e, g, typ)
        if key in self._cache: return self._cache[key]
        bi = kbin(np.arange(1, g + 1)); Ms = self.M[bi]; em = self.e0[bi].copy()
        if typ == 'E': em[-1] = self.e1[bi[-1]] * (np.arange(3) == e)
        elif typ == 'T': em[-1] = em[-1] * (np.arange(3) == e)
        al = np.zeros((g + 1, 3)); al[0, s] = 1.0; c = np.ones(g + 1)
        for k in range(1, g + 1):
            al[k] = (al[k - 1] @ Ms[k - 1]) * em[k - 1]; c[k] = al[k].sum(); al[k] /= c[k]
        be = np.ones((g + 1, 3))
        for k in range(g, 0, -1):
            be[k - 1] = Ms[k - 1] @ (em[k - 1] * be[k]); be[k - 1] /= be[k - 1].sum()
        X = al[:-1, :, None] * Ms * (em * be[1:])[:, None, :]
        X /= X.sum(axis=(1, 2), keepdims=True)
        self._cache[key] = (X, float(np.log(c[1:]).sum()))
        return self._cache[key]
    def em_fit(self, counts, iters=40, verbose=True, tol=0.5, tied=False):
        nb = len(self.p['pDN']); prev = -np.inf
        for it in range(iters):
            z = lambda: np.zeros(nb)
            tDN, tDD, tN, occD, occN, evD, evN, secD, secN = (z() for _ in range(9)); ll = 0.0
            for (s, e, g, typ), n in counts.items():
                X, l = self.xi(s, e, g, typ); ll += n * l
                bi = kbin(np.arange(1, g + 1)); st = X.sum(axis=2); en = X.sum(axis=1)
                np.add.at(occD, bi, n * (st[:, 0] + st[:, 2])); np.add.at(occN, bi, n * st[:, 1])
                np.add.at(tDN, bi, n * (X[:, 0, 1] + X[:, 2, 1])); np.add.at(tDD, bi, n * (X[:, 0, 2] + X[:, 2, 0]))
                np.add.at(tN, bi, n * (X[:, 1, 0] + X[:, 1, 2]))
                np.add.at(secD, bi, n * (en[:, 0] + en[:, 2])); np.add.at(secN, bi, n * en[:, 1])
                if typ == 'E': evD[bi[-1]] += n * (en[-1, 0] + en[-1, 2]); evN[bi[-1]] += n * en[-1, 1]
            if tied: tDN, tDD, tN, occD, occN, evD, evN, secD, secN = (np.full(nb, v.sum()) for v in (tDN, tDD, tN, occD, occN, evD, evN, secD, secN))
            new = dict(pDN=tDN / occD, pDD=tDD / occD, pN=tN / occN, rD=evD / secD, rN=evN / secN)
            if verbose and (it % 10 == 0): print(f'iter {it} loglik {ll:.1f}', flush=True)
            self.set(**new)
            if ll - prev < tol: break
            prev = ll
        self.loglik = ll
        return ll
    def params_json(self): return {k: [float(x) for x in v] for k, v in self.p.items()}
