"""Style invariants and key quantities of a last (same definitions as the foot features).

Everything is evaluated on a closed last mesh in the last frame (x forward from the heel-back,
y left, z up; see ``openrun.LastFrame``).

* ``last_style``            bottom midline (z_bottom(x), y_mid(x)), heel rise, toe spring, pitch,
                            toe-box shape — the "style invariants" that grading/FFD must not change;
* ``last_station_metrics``  width / height / girth / R_top of the section at fractions of L;
* ``last_key_quantities``   ball width and girth (plane through the two widest points, like the
                            foot's M1–M5 plane), instep girth/height at 50 %, heel width at 16 %.

The lowest point of the *section* (not of the mesh) is used as the bottom, so a last with toe spring
and heel pitch is handled correctly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import plane_section, polygon_area
from .sections import SectionMetrics, closed_section_metrics, outer_loop_yz


@dataclass
class LastStyle:
    x: np.ndarray  # sample positions (mm)
    z_bottom: np.ndarray  # lowest z of the section (mm)
    y_mid: np.ndarray  # y centre of the bottom contact patch (z ≤ z_bottom + 3 mm)
    length: float
    z_ball: float  # lowest bottom height in 62–80 % L
    ball_x_frac: float  # where it occurs
    heel_rise: float  # z_bottom(10 % L) − z_ball
    toe_spring: float  # z_bottom(97 % L) − z_ball
    pitch_deg: float  # heel-up pitch between 15 % and 70 % L
    max_width: float
    max_width_x_frac: float
    toe_width_ratio: dict  # {"90": w(90 %)/max_width, "95": ..., "98": ...}
    apex_yz: tuple  # (y, z) of the toe-tip vertex

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("x", "z_bottom", "y_mid")}
        d["apex_yz"] = list(map(float, self.apex_yz))
        return d


def style_from_profile(
    fr: np.ndarray, zb: np.ndarray, ym: np.ndarray, wd: np.ndarray, L: float, apex_yz: tuple[float, float]
) -> LastStyle:
    """Style invariants from the sampled profile: fractions ``fr`` of L, bottom z, bottom-patch y, width."""
    x = fr * L
    sel = (fr >= 0.62) & (fr <= 0.80)
    ib = np.flatnonzero(sel)[np.argmin(zb[sel])]
    z_ball = float(zb[ib])
    z_at = lambda f: float(np.interp(f, fr, zb))  # noqa: E731
    pitch = np.degrees(np.arctan2(z_at(0.15) - z_at(0.70), 0.55 * L))
    imax = int(np.argmax(wd))
    return LastStyle(
        x=x,
        z_bottom=zb,
        y_mid=ym,
        length=L,
        z_ball=z_ball,
        ball_x_frac=float(fr[ib]),
        heel_rise=z_at(0.10) - z_ball,
        toe_spring=z_at(0.97) - z_ball,
        pitch_deg=float(pitch),
        max_width=float(wd[imax]),
        max_width_x_frac=float(fr[imax]),
        toe_width_ratio={str(p): float(np.interp(p / 100.0, fr, wd) / wd[imax]) for p in (90, 95, 98)},
        apex_yz=apex_yz,
    )


def last_style(V: np.ndarray, F: np.ndarray, n: int = 99) -> LastStyle:
    L = float(V[:, 0].max())
    fr = np.linspace(0.01, 0.99, n)
    zb, ym, wd = [], [], []
    for f in fr:
        yz = outer_loop_yz(V, F, f * L)
        zmin = yz[:, 1].min()
        patch = yz[yz[:, 1] <= zmin + 3.0]
        zb.append(zmin)
        ym.append(float(patch[:, 0].mean()))
        wd.append(float(np.ptp(yz[:, 0])))
    toe = V[V[:, 0].argmax()]
    return style_from_profile(fr, np.array(zb), np.array(ym), np.array(wd), L, (float(toe[1]), float(toe[2])))


def last_station_metrics(V: np.ndarray, F: np.ndarray, fractions) -> list[SectionMetrics]:
    """Closed-section metrics at x = fraction · L (fractions in (0, 1))."""
    L = float(V[:, 0].max())
    out = []
    for f in fractions:
        yz = outer_loop_yz(V, F, f * L)
        out.append(closed_section_metrics(yz, f * L))
    return out


def ball_line(V: np.ndarray, F: np.ndarray) -> dict:
    """Ball line of a last: lateral-most / medial-most points and the ball section through them.

    Lateral (M5-like): u ∈ [0.52, 0.76]; medial (M1-like): u ∈ [0.60, 0.82]; both within z ≤ 0.12 L of
    the lowest point. The ball girth is the hull perimeter of the closed section in the vertical plane
    through both points (the same plane as the foot's BG). Last frame: lateral = +y, medial = −y.
    """
    L = float(V[:, 0].max())
    u = V[:, 0] / L
    z = V[:, 2] - V[:, 2].min()
    m5 = np.flatnonzero((u >= 0.52) & (u <= 0.76) & (z <= 0.12 * L))
    m1 = np.flatnonzero((u >= 0.60) & (u <= 0.82) & (z <= 0.12 * L))
    i5 = m5[np.argmax(V[m5, 1])]
    i1 = m1[np.argmin(V[m1, 1])]
    return ball_section(V, F, V[i1], V[i5])


def ball_section(V: np.ndarray, F: np.ndarray, P1: np.ndarray, P5: np.ndarray) -> dict:
    """Ball section of a last in the vertical plane through the medial point P1 and lateral point P5."""
    d = (P5 - P1)[:2]
    e1 = np.r_[d / np.linalg.norm(d), 0.0]
    nrm = np.array([-e1[1], e1[0], 0.0])
    loops = [lp for lp in plane_section(V, F, P1, nrm) if lp.closed]
    best = max(loops, key=lambda lp: abs(polygon_area(np.c_[(lp.points - P1) @ e1, lp.points[:, 2]])))
    lz = np.c_[(best.points - P1) @ e1, best.points[:, 2]]
    return {"P1": P1, "P5": P5, "width": float(abs(P5[1] - P1[1])), "section": closed_section_metrics(lz, float(P1[0]))}


def last_key_quantities(V: np.ndarray, F: np.ndarray) -> dict:
    """Ball width/girth, instep girth/height, heel width of a last, defined like the foot's
    (see :func:`ball_line`; instep at 50 % L, heel width at 16 % L)."""
    L = float(V[:, 0].max())
    bl = ball_line(V, F)
    ball = bl["section"]
    s50 = last_station_metrics(V, F, [0.50])[0]
    s16 = last_station_metrics(V, F, [0.16])[0]
    return {
        "L": L,
        "ball_width": bl["width"],
        "ball_girth": ball.girth,
        "ball_height": ball.height,
        "instep_girth": s50.girth,
        "instep_height": s50.height,
        "heel_width": s16.width,
        "M1_last": bl["P1"].tolist(),
        "M5_last": bl["P5"].tolist(),
    }
