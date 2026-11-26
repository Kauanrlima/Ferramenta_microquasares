"""
Refaz o gráfico de cantos e a SED de um ajuste marcando a amostra MAP da cadeia
(maior log_prob), em vez do ponto do Nelder-Mead. (pois ele pode cair num máximo local)
Uso: MPLBACKEND=Agg python3 replot_map_grs.py grs_lep_fit   (ou grs_had_fit)
Saída: corner_map.png e sed_map.png na pasta de resultados do ajuste.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import importlib
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import corner

nome = sys.argv[1]
m = importlib.import_module(nome)
lep = len(m.PARAM_NAMES) == 4
L = m if lep else m.g
fonte = "GRS 1915+105" if "grs" in nome else "Cygnus X-1"
cenario = "leptônico" if lep else "hadrônico"

c = np.load(os.path.join(m.OUTPUT_DIR, "chain.npy"))
lp = np.load(os.path.join(m.OUTPUT_DIR, "log_prob.npy")).reshape(-1)
flat = c.reshape(-1, c.shape[-1])
mapa = flat[int(np.argmax(lp))]
ndim = flat.shape[1]
print(f"{fonte}, {cenario}: MAP = {np.round(mapa, 3)}, log_prob = {lp.max():.2f}")

if lep:
    labels = [r"$\log_{10}(L_{\rm inj}/{\rm erg\,s^{-1}})$", r"$\alpha$",
              r"$\log_{10}(B/{\rm G})$", r"$\log_{10}(E_{\rm cut}/{\rm TeV})$"]
else:
    labels = [r"$\log_{10}(L_p/{\rm erg\,s^{-1}})$", r"$\alpha_p$",
              r"$\log_{10}(E_{\rm cut,p}/{\rm TeV})$"]
faixa = [tuple(np.percentile(flat[:, i], [0.1, 99.9])) for i in range(ndim)]
fig = corner.corner(flat, labels=labels, truths=mapa, truth_color="tab:red",
                    range=faixa, quantiles=[0.16, 0.5, 0.84], show_titles=True,
                    title_fmt=".2f", title_kwargs={"fontsize": 9}, bins=40,
                    smooth=0.8, levels=(0.39, 0.68, 0.95), data_kwargs={"alpha": 0.03})
if lep and getattr(L, "USE_EMAX_PRIOR", False):
    ax = np.array(fig.axes).reshape(ndim, ndim)[3, 2]
    xb = np.linspace(faixa[2][0], faixa[2][1], 200)
    ax.plot(xb, np.log10(L.e_max_tev(xb)), color="tab:green", lw=1.6, ls="--")
    ax.text(0.04, 0.06, r"$E_{\rm cut}\leq E_{\max}(B)$", transform=ax.transAxes,
            fontsize=7, color="tab:green")
fig.suptitle(f"{fonte} - ajuste {cenario} (vermelho: amostra MAP)", fontsize=11, y=1.02)
saida = os.path.join(m.OUTPUT_DIR, "corner_map.png")
fig.savefig(saida, dpi=150, bbox_inches="tight")
print(f"Figura salva em {saida}")

if hasattr(L, "carregar_dados"):
    x, y, yerr, x_ul, y_ul = L.carregar_dados()
else:
    (x, y, yerr), (x_ul, y_ul) = L.load_sed_builder_csv(
        L.DATA_PATH, emin_TeV=L.GAMMA_EMIN_TEV, emax_TeV=L.GAMMA_EMAX_TEV,
        max_dist_arcsec=L.MAX_ANG_DIST_ARCSEC)
all_x = np.concatenate([x, x_ul]) if len(x_ul) else x
ene = np.logspace(np.log10(all_x.min() * 0.5), np.log10(all_x.max() * 2.0), 120)

idx = np.random.default_rng(42).choice(len(flat), min(100, len(flat)), replace=False)
with Pool(processes=m.N_PROCESSOS, maxtasksperchild=m.MAX_TAREFAS_POR_PROCESSO) as pool:
    draws = np.array(pool.starmap(m.model_sed, [(flat[k], ene) for k in idx]))
lo, hi = np.percentile(draws, [16, 84], axis=0)
comp = m.model_components(mapa, ene)
pos = lambda a: np.where(a > 0, a, np.nan)
cor = "b" if lep else "tab:orange"

fig = plt.figure(figsize=(8, 6))
plt.fill_between(ene, pos(lo), pos(hi), color=cor, alpha=0.2, label="Posterior (68%)")
plt.loglog(ene, pos(comp[0]), color=cor, lw=2, label="MAP, com absorção")
plt.loglog(ene, pos(comp[-1]), color=cor, ls=":", lw=1.2, label="MAP, intrínseco")
if lep:
    plt.loglog(ene, pos(comp[2]), "g--", lw=1.5, label="Compton inverso")
    if np.max(comp[1]) > max(1e-2 * y.min(), 1e-16):
        plt.loglog(ene, pos(comp[1]), "m:", lw=1.5, label="Síncrotron")
plt.errorbar(x, y, yerr=yerr, fmt="ro", ms=5, label="Detecções")
if len(x_ul):
    plt.errorbar(x_ul, y_ul, yerr=0.3 * y_ul, uplims=True, fmt="kv", ms=5, alpha=0.7,
                 label="Limites superiores")
all_y = np.concatenate([y, y_ul]) if len(y_ul) else y
plt.xlabel("Energia [TeV]")
plt.ylabel(r"$E^2 dN/dE$ [erg cm$^{-2}$ s$^{-1}$]")
plt.title(f"{fonte} - ajuste {cenario} (amostra MAP)")
plt.ylim(max(all_y.min() * 1e-2, 1e-16), all_y.max() * 1e2)
plt.legend(fontsize=8)
plt.grid(True, which="both", ls="--", alpha=0.3)
saida = os.path.join(m.OUTPUT_DIR, "sed_map.png")
fig.savefig(saida, dpi=150)
print(f"Figura salva em {saida}")
