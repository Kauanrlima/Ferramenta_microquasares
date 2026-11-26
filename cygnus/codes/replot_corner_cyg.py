#!/usr/bin/env python3
"""
Redesenha o corner plot do ajuste leptonico de Cygnus X-1 pois Nelder-Mead caiu num máximo local

Uso:
    cd ~/GAMERA/tutorials/cygnus/codes
    MPLBACKEND=Agg python3 replot_corner.py
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import corner

import gama_fit_v2 as g

OUT = g.OUTPUT_DIR
NAMES = g.PARAM_NAMES

chain = np.load(os.path.join(OUT, "chain.npy"))
logp = np.load(os.path.join(OUT, "log_prob.npy"))
flat = chain.reshape(-1, chain.shape[-1]) if chain.ndim == 3 else chain
flat_lp = logp.reshape(-1)
ndim = flat.shape[1]
print(f"chain {chain.shape}  ->  flat {flat.shape}")

theta_map = flat[np.argmax(flat_lp)]
theta_med = np.median(flat, axis=0)

print("\n              MAP        mediana      -1sigma     +1sigma")
for i, n in enumerate(NAMES):
    q16, q50, q84 = np.percentile(flat[:, i], [16, 50, 84])
    print(f"  {n:12s} {theta_map[i]:8.3f}   {q50:8.3f}   {q50-q16:8.3f}   {q84-q50:8.3f}")
(x, y, yerr), (x_ul, y_ul) = g.load_sed_builder_csv(
    g.DATA_PATH, emin_TeV=g.GAMMA_EMIN_TEV, emax_TeV=g.GAMMA_EMAX_TEV,
    max_dist_arcsec=g.MAX_ANG_DIST_ARCSEC)
if not g.USE_UPPER_LIMITS:
    x_ul, y_ul = np.array([]), np.array([])
DATA = (x, y, yerr, x_ul, y_ul)

print(f"\n  log_prob(MAP)     = {flat_lp.max():.3f}")
print(f"  log_prob(mediana) = {g.log_prob(theta_med, *DATA):.3f}")

# ---------------------------------------------------- limites de exibicao
faixa = [tuple(np.percentile(flat[:, i], [0.1, 99.9])) for i in range(ndim)]
fora = np.zeros(len(flat), dtype=bool)
for i, (lo, hi) in enumerate(faixa):
    fora |= (flat[:, i] < lo) | (flat[:, i] > hi)
print(f"\n  amostras fora da janela mostrada: {fora.sum()} de {len(flat)} "
      f"({100*fora.sum()/len(flat):.2f}%) - continuam na estatistica")

labels = [
    r"$\log_{10}(L_{\rm inj}/{\rm erg\,s^{-1}})$",
    r"$\alpha$",
    r"$\log_{10}(B/{\rm G})$",
    r"$\log_{10}(E_{\rm cut}/{\rm TeV})$",
]

fig = corner.corner(
    flat, labels=labels, truths=theta_map, truth_color="tab:red",
    range=faixa, quantiles=[0.16, 0.5, 0.84], show_titles=True,
    title_fmt=".2f", title_kwargs={"fontsize": 9},
    label_kwargs={"fontsize": 10}, bins=45, smooth=0.8,
    levels=(0.39, 0.68, 0.95), plot_datapoints=True,
    data_kwargs={"alpha": 0.03},
)

# ---------------------------------------------------- prior E_max(B)
if getattr(g, "USE_EMAX_PRIOR", False):
    axes = np.array(fig.axes).reshape((ndim, ndim))
    iB, iE = NAMES.index("log10_B"), NAMES.index("log10_Ecut")
    ax = axes[iE, iB]
    xb = np.linspace(faixa[iB][0], faixa[iB][1], 200)
    ax.plot(xb, np.log10(g.e_max_tev(xb)), color="tab:green", lw=1.6, ls="--")
    ax.text(0.04, 0.06, r"$E_{\rm cut}\leq E_{\max}(B)$", transform=ax.transAxes,
            fontsize=7, color="tab:green")

fig.suptitle("Cygnus X-1 - posterior do ajuste leptonico "
             "(vermelho: amostra MAP)", fontsize=11, y=1.02)
saida = os.path.join(OUT, "corner_map.png")
fig.savefig(saida, dpi=150, bbox_inches="tight")
print(f"\nFigura salva em {saida}")
