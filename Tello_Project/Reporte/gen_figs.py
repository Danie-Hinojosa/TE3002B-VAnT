"""Generate the report figures (PDF, vector) from the flight logs in ../logs/.

Run from the Reporte/ folder with the project venv:
    ../../First_Practice/.venv/bin/python gen_figs.py

Figures:
  fig_lazo.pdf      — closed-loop response (features + commands), best post-tuning flight
  fig_distancia.pdf — range regulation vs the 1.5 m target and the 1.0 m D_MIN floor
  fig_sintonia.pdf  — depth error e_z before vs after the gain retune
  fig_vuelos.pdf    — per-flight metrics (detection %, median errors)
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOGS = Path(__file__).resolve().parent.parent / "logs"
OUT = Path(__file__).resolve().parent

FLIGHTS = [  # chronological; 1-2 flew the initial gains, 3-7 the retuned ones
    ("1", "follow_1780528582.csv"),
    ("2", "follow_1780529012.csv"),
    ("3", "follow_1780529539.csv"),
    ("4", "follow_1780529600.csv"),
    ("5", "follow_1780530226.csv"),
    ("6", "follow_1780530841.csv"),
    ("7", "follow_1780530886.csv"),
]
POST_FLIGHT = "follow_1780530226.csv"   # flight 5: longest post-tuning flight
PRE_FLIGHT = "follow_1780529012.csv"    # flight 2: initial gains (depth stuck far)

D_FOLLOW, D_MIN = 1.5, 1.0


def load(name):
    rows = list(csv.DictReader(open(LOGS / name)))
    out = {k: [] for k in ("t", "ok", "det", "phi_x", "phi_y", "phi_z",
                           "range_m", "v_fb", "v_ud", "v_yaw")}
    for r in rows:
        out["t"].append(float(r["t"]))
        out["det"].append(r["detected"] == "1")
        out["ok"].append(r["reason"].startswith("ok"))
        for k in ("phi_x", "phi_y", "phi_z", "range_m"):
            out[k].append(float(r[k]))
        for k in ("v_fb", "v_ud", "v_yaw"):
            out[k].append(int(r[k]))
    return {k: np.array(v) for k, v in out.items()}


def masked(d, key):
    """Series with non-controlled frames blanked (keeps gaps visible in the plot)."""
    y = d[key].astype(float).copy()
    y[~d["ok"]] = np.nan
    return y


plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

# ── Fig 1: closed-loop response (features + commands), post-tuning flight ──
d = load(POST_FLIGHT)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
ax1.plot(d["t"], masked(d, "phi_x"), label=r"$\varphi_x$", lw=0.9)
ax1.plot(d["t"], masked(d, "phi_y"), label=r"$\varphi_y$", lw=0.9)
ax1.plot(d["t"], masked(d, "phi_z"), label=r"$\varphi_z$", lw=0.9)
ax1.axhline(0.0, color="gray", ls="--", lw=0.8)
ax1.axhline(1.0, color="gray", ls="--", lw=0.8)
ax1.set_ylabel("características")
ax1.legend(loc="upper right", ncol=3)
ax1.set_title("Respuesta en lazo cerrado (vuelo 5, ganancias sintonizadas)")
ax2.plot(d["t"], masked(d, "v_yaw"), label=r"$\omega_z$ (yaw, °/s)", lw=0.9)
ax2.plot(d["t"], masked(d, "v_ud"), label=r"$v_z$ (ud, cm/s)", lw=0.9)
ax2.plot(d["t"], masked(d, "v_fb"), label=r"$v_x$ (fb, cm/s)", lw=0.9)
ax2.set_ylabel("comandos rc")
ax2.set_xlabel("tiempo (s)")
ax2.legend(loc="upper right", ncol=3)
fig.tight_layout()
fig.savefig(OUT / "fig_lazo.pdf")
plt.close(fig)

# ── Fig 2: range regulation vs target and hard floor ──
d = load(POST_FLIGHT)
rng = masked(d, "range_m")
fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.plot(d["t"], rng, lw=0.9, color="tab:blue", label=r"$\hat{d}$ (rango estimado)")
ax.axhline(D_FOLLOW, color="tab:green", ls="--", lw=1.2, label=f"objetivo {D_FOLLOW} m")
ax.axhline(D_MIN, color="tab:red", ls="-", lw=1.4, label=f"piso $D_{{\\min}}$ = {D_MIN} m")
ax.fill_between(d["t"], 0, D_MIN, color="tab:red", alpha=0.08)
ax.set_ylim(0, max(4.0, np.nanmax(rng) * 1.05))
ax.set_xlabel("tiempo (s)")
ax.set_ylabel("distancia (m)")
ax.set_title("Regulación de distancia (vuelo 5)")
ax.legend(loc="upper right", ncol=3)
fig.tight_layout()
fig.savefig(OUT / "fig_distancia.pdf")
plt.close(fig)

# ── Fig 3: depth error before vs after the retune ──
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for name, lbl, col in ((PRE_FLIGHT, "vuelo 2 — ganancias iniciales", "tab:red"),
                       (POST_FLIGHT, "vuelo 5 — sintonizado", "tab:blue")):
    d = load(name)
    ez = masked(d, "phi_z") - 1.0
    ax.plot(d["t"], ez, lw=0.9, color=col, label=lbl)
ax.axhline(0.0, color="gray", ls="--", lw=0.8)
ax.set_xlabel("tiempo (s)")
ax.set_ylabel(r"$e_z = \varphi_z - 1$")
ax.set_title("Error de profundidad: antes y después de la sintonización")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig_sintonia.pdf")
plt.close(fig)

# ── Fig 4: per-flight metrics ──
labels, det_pct, ok_pct, med_ex, med_ey, med_ez = [], [], [], [], [], []
for lbl, name in FLIGHTS:
    d = load(name)
    labels.append(lbl)
    det_pct.append(100 * d["det"].mean())
    ok_pct.append(100 * d["ok"].mean())
    ok = d["ok"]
    med_ex.append(np.median(np.abs(d["phi_x"][ok])))
    med_ey.append(np.median(np.abs(d["phi_y"][ok])))
    med_ez.append(np.median(np.abs(d["phi_z"][ok] - 1.0)))
x = np.arange(len(labels))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.9))
ax1.bar(x - 0.2, det_pct, 0.4, label="detección %", color="tab:blue")
ax1.bar(x + 0.2, ok_pct, 0.4, label="cuadros controlados %", color="tab:cyan")
ax1.set_xticks(x, labels)
ax1.set_xlabel("vuelo")
ax1.set_ylabel("%")
ax1.set_ylim(0, 105)
ax1.legend(fontsize=7, loc="lower left")
ax1.set_title("Detección por vuelo")
w = 0.27
ax2.bar(x - w, med_ex, w, label=r"$|e_x|$", color="tab:blue")
ax2.bar(x, med_ey, w, label=r"$|e_y|$", color="tab:orange")
ax2.bar(x + w, med_ez, w, label=r"$|e_z|$", color="tab:green")
ax2.axvline(1.5, color="gray", ls=":", lw=1)
ax2.text(1.55, max(med_ez) * 0.95, "sintonización", fontsize=7, color="gray")
ax2.set_xticks(x, labels)
ax2.set_xlabel("vuelo")
ax2.set_ylabel("mediana del error")
ax2.legend(fontsize=7)
ax2.set_title("Errores medianos por vuelo")
fig.tight_layout()
fig.savefig(OUT / "fig_vuelos.pdf")
plt.close(fig)

print("OK:", [p.name for p in sorted(OUT.glob("fig_*.pdf"))])
