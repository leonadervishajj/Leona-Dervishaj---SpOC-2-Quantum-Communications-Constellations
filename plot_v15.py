"""Figura 3D: shembulli i ESA-s krahasuar me zgjidhjen më përfaqësuese të V15.

Përdorimi (nga çdo dosje):
    python plot_v15.py                 # zgjedh automatikisht pikën "knee" të frontit
    python plot_v15.py --pick minJ1    # ose: minJ2, knee, ose një indeks 0-99
    python plot_v15.py --src 1 --dst 1 --ep 1

Ruan figurën te docs/figures/fig5_v15_kundrejt_baseline_3d.png
"""
import argparse
import json
import os
import sys

import matplotlib
if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # constellation.py lexon ./data/... në mënyrë relative
sys.path.insert(0, ROOT)
from constellation import udp  # noqa: E402

SUBMISSION = os.path.join("results", "v15_final", "v13_submission_hv_0.646746566405.json")
OUT = os.path.join("docs", "figures", "fig5_v15_kundrejt_baseline_3d.png")


def as_int_genes(x):
    """udp.plot() përdor range(x[10]*x[11]), prandaj genet 10-19 duhet të jenë int."""
    return list(x[:10]) + [int(round(v)) for v in x[10:]]


def pick_vector(X, F, how):
    feas = np.where((F[:, 2] <= 0) & (F[:, 3] <= 0))[0]
    if how.isdigit():
        return int(how)
    if how == "minJ1":
        return int(feas[np.argmin(F[feas, 0])])
    if how == "minJ2":
        return int(feas[np.argmin(F[feas, 1])])
    # knee: pika më larg vijës që bashkon dy skajet e frontit (në hapësirë të normalizuar)
    P = F[feas, :2]
    Pn = (P - P.min(0)) / (P.max(0) - P.min(0))
    a, b = Pn[np.argmin(Pn[:, 0])], Pn[np.argmin(Pn[:, 1])]
    u, v = b - a, Pn - a
    d = np.abs(u[0] * v[:, 1] - u[1] * v[:, 0]) / np.linalg.norm(u)
    return int(feas[np.argmax(d)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", default="knee")
    ap.add_argument("--src", type=int, default=1, help="anija mëmë 1-7")
    ap.add_argument("--dst", type=int, default=1, help="roveri 1-4")
    ap.add_argument("--ep", type=int, default=1, help="epoka 1-10")
    args = ap.parse_args()

    X = json.load(open(SUBMISSION))[0]["decisionVector"]
    print("Duke vlerësuar 100 zgjidhjet me udp.fitness (~20 s)...")
    F = np.array([udp.fitness(x) for x in X], dtype=float)
    i = pick_vector(X, F, args.pick)
    x15 = as_int_genes(X[i])
    x0 = udp.example()
    f0 = udp.fitness(x0)
    f15 = F[i]
    print(f"Zgjidhja V15 nr. {i} ({args.pick}): J1={f15[0]:.4f} J2={f15[1]:.4f} C1={f15[2]:.1f} C2={f15[3]:.1f}")
    print("x =", x15)

    # Stili i errët vendoset para figurës, që të dy panelet të duken njësoj
    import seaborn as sns
    sns.set(style="darkgrid")
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 8))
    panels = [
        (x0, f0, "Shembulli i ESA-s (baseline)"),
        (x15, f15, f"V15, zgjidhja nr. {i} ({args.pick})"),
    ]
    for k, (x, f, title) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 2, k, projection="3d")
        ax, path = udp.plot(x, src=args.src, dst=args.dst, ep=args.ep, ax=ax, dark_mode=False)
        n1, n2 = x[10] * x[11], x[13] * x[14]
        ax.set_title(
            f"{title}\nJ1 = {f[0]:.4f}   J2 = {f[1]:.4f}   satelitë: {n1}+{n2}\n"
            f"eta = {x[4]:.0f}/{x[9]:.0f}   rruga {args.src}->{args.dst}: {len(path) - 1 if path else '-'} hapa",
            fontsize=12, color="white",
        )
    fig.text(
        0.5, 0.01,
        "Walker 1 (e kuqe), Walker 2 (blu), anijet mëmë (bardhë), roverët (verdhë), rruga më e shkurtër (jeshile)",
        fontsize=11, color="white", ha="center",
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    print("Figura u ruajt te", OUT)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
