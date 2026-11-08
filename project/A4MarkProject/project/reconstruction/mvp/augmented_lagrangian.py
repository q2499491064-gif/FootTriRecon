"""Augmented Lagrangian bookkeeping for the MVP interval constraints (spec 2.4).

One pair of inequality constraints per constrained size j with the effective interval [lo_j, hi_j] (mm):

    g_hi = M_j - hi_j <= 0        g_lo = lo_j - M_j <= 0

Penalty (Powell-Hestenes-Rockafellar form) for the inner solve:  ``(max(0, lam + rho g)^2 - lam^2) / (2 rho)`` per constraint.
rho starts at ``1 / scale_j^2`` (scale = kappa in point mode, the task tolerance in bounds mode), is multiplied by 10 after every outer round and capped at
``1e4 / scale_j^2``; the multipliers are updated from the *exact* measurement after each round: ``lam <- max(0, lam + rho g_exact)``.
"""
import torch


class AugmentedLagrangian:
    def __init__(self, scales, growth=10.0, cap_factor=1e4):
        self.scales = dict(scales)
        self.growth = growth
        self.rho = {n: 1.0 / s ** 2 for n, s in self.scales.items()}
        self.cap = {n: cap_factor / s ** 2 for n, s in self.scales.items()}
        self.lam = {(n, side): 0.0 for n in self.scales for side in ('hi', 'lo')}

    @staticmethod
    def _gaps(value, interval):
        lo, hi = interval
        return {'hi': None if hi is None else value - hi, 'lo': None if lo is None else lo - value}

    def penalty(self, soft_values, intervals):
        """Differentiable penalty of the soft values (M_soft + delta), a torch scalar."""
        total = 0.0
        for name, value in soft_values.items():
            for side, g in self._gaps(value, intervals[name]).items():
                if g is None:
                    continue
                lam, rho = self.lam[(name, side)], self.rho[name]
                total = total + (torch.clamp(lam + rho * g, min=0.0) ** 2 - lam ** 2) / (2.0 * rho)
        return total

    def violations(self, exact_values, intervals):
        """Largest violation (mm, > 0 = outside) per size from the exact measurement."""
        out = {}
        for name, value in exact_values.items():
            gaps = [g for g in self._gaps(value, intervals[name]).values() if g is not None]
            out[name] = max(gaps) if gaps else 0.0
        return out

    def satisfied(self, exact_values, intervals, tol=0.05):
        return all(v <= tol for v in self.violations(exact_values, intervals).values())

    def update(self, exact_values, intervals):
        """After an outer round: multipliers from the exact gaps, then the penalty parameters grow."""
        for name, value in exact_values.items():
            for side, g in self._gaps(value, intervals[name]).items():
                if g is not None:
                    self.lam[(name, side)] = max(0.0, self.lam[(name, side)] + self.rho[name] * g)
            self.rho[name] = min(self.rho[name] * self.growth, self.cap[name])

    def state(self):
        return dict(rho=dict(self.rho), lam={f'{n}:{s}': v for (n, s), v in self.lam.items()})
