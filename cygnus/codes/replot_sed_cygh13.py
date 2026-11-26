#!/usr/bin/env python3
"""
Redesenha o SED do ajuste leptonico de Cygnus X-1 usando a MELHOR AMOSTRA DA
CADEIA (maximo do log-posterior), em vez do ponto do Nelder-Mead.


Uso:
    cd ~/GAMERA/tutorials/cygnus/codes
    MPLBACKEND=Agg python3 replot_sed.py
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool

import gama_fit_v2_h13 as g

OUT = g.OUTPUT_DIR
NAMES = getattr(g, "PARAM_NAMES", ["log10_Linj", "alpha", "log10_B", "log10_Ecut"])

# ---------------------------------------------------------------- dados
(x, y, yerr), (x_ul, y_ul) = g.load_sed_builder_csv(
    g.DATA_PATH, emin_TeV=g.GAMMA_EMIN_TEV, emax_TeV=g.GAMMA_EMAX_TEV,
    max_dist_arcsec=g.MAX_ANG_DIST_ARCSEC)
if not g.USE_UPPER_LIMITS:
    x_ul, y_ul = np.array([]), np.array([])
DATA = (x, y, yerr, x_ul, y_ul)
print(f"\n{len(x)} deteccoes, {len(x_ul)} upper limits")

# ---------------------------------------------------------------- cadeia
chain = np.load(os.path.join(OUT, "chain.npy"))
logp = np.load(os.path.join(OUT, "log_prob.npy"))
flat = chain.reshape(-1, chain.shape[-1]) if chain.ndim == 3 else chain
flat_lp = logp.reshape(-1)
print(f"chain {chain.shape}  log_prob {logp.shape}  ->  flat {flat.shape}")

if len(flat_lp) != len(flat):
    raise SystemExit("chain e log_prob com numeros de amostras diferentes; "
                     "confira a ordem dos eixos ao salvar.")

theta_map = flat[np.argmax(flat_lp)]
theta_med = np.median(flat, axis=0)
theta_nm = None
try:
    theta_nm = np.array(g.P0_INIT, dtype=float)
except Exception:
    pass

for rotulo, t in (("MAP (melhor amostra da cadeia)", theta_map),
                  ("Mediana da posterior", theta_med)):
    print(f"\n{rotulo}:")
    for n, v in zip(NAMES, t):
        print(f"   {n:12s} = {v:8.3f}")
    print(f"   log_prob     = {g.log_prob(t, *DATA):8.2f}")

# quanto o Nelder-Mead era pior
if theta_nm is not None and len(theta_nm) == len(theta_map):
    print(f"\nlog_prob no ponto inicial P0_INIT = {g.log_prob(theta_nm, *DATA):.2f}")

# ---------------------------------------------------------------- figura
all_x = np.concatenate([x, x_ul]) if len(x_ul) else x
ene = np.logspace(np.log10(all_x.min() * 0.5), np.log10(all_x.max() * 2.0), 120)

n_draws = min(200, len(flat))
idx = np.random.default_rng(42).choice(len(flat), n_draws, replace=False)
with Pool(processes=g.N_PROCESSOS,
          maxtasksperchild=g.MAX_TAREFAS_POR_PROCESSO) as pool:
    draws = np.array(pool.starmap(g.model_sed, [(flat[k], ene) for k in idx]))
band_lo, band_hi = np.percentile(draws, [16, 84], axis=0)

tot, syn, ic, intr = g.model_components(theta_map, ene)
tot_med = g.model_sed(theta_med, ene)

pos = lambda a: np.where(a > 0, a, np.nan)

fig = plt.figure(figsize=(8, 6))
plt.fill_between(ene, pos(band_lo), pos(band_hi), color="b", alpha=0.2,
                 label="Posterior (68%)")
plt.loglog(ene, pos(tot), "b-", lw=2, label="MAP, absorvido")
if g.APPLY_GG_ABSORPTION:
    plt.loglog(ene, pos(intr), "b:", lw=1.2, label="MAP, intrinseco")
plt.loglog(ene, pos(ic), "g--", lw=1.5, label="Compton Inverso")
if np.max(syn) > 1e-2 * y.min():
    plt.loglog(ene, pos(syn), "m:", lw=1.5, label="Sincrotron")

plt.errorbar(x, y, yerr=yerr, fmt="ro", markersize=5, label="Deteccoes")
if len(x_ul):
    plt.errorbar(x_ul, y_ul, yerr=0.3 * y_ul, uplims=True, fmt="kv",
                 markersize=5, alpha=0.7, label="Upper limits")

all_y = np.concatenate([y, y_ul]) if len(y_ul) else y
plt.xlabel("Energy [TeV]")
plt.ylabel(r"$E^2 dN/dE$ [erg/cm$^2$/s]")
plt.title("Cygnus X-1 - ajuste leptonico, h = 1e13 cm (amostra MAP da cadeia)")
plt.ylim(bottom=max(all_y.min() * 1e-2, 1e-16), top=all_y.max() * 1e2)
plt.legend(fontsize=8)
plt.grid(True, which="both", ls="--", alpha=0.3)

saida = os.path.join(OUT, "sed_map.png")
fig.savefig(saida, dpi=150)
print(f"\nFigura salva em {saida}")
