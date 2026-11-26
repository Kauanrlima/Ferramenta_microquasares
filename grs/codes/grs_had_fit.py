"""
Ajuste hadrônico (pp) do SED gama de GRS 1915+105, com os mesmos dados do
ajuste leptônico (grs_lep_fit.py).


Para rodar:
    MPLBACKEND=Agg nohup python3 -u grs_had_fit.py > ../logs_grs1915/fit_had.log 2>&1 &
"""

import os
# uma thread de OpenMP por processo; tem que vir antes dos imports
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import importlib
import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as opt
from scipy.stats import norm
import emcee
from multiprocessing import Pool
import corner


# configurações
# módulo leptônico de onde vêm dados, distância, idade e absorção
MODULO_LEP = "grs_lep_fit"
g = importlib.import_module(MODULO_LEP)
gp = g.gp

OUTPUT_DIR = os.path.join(g.RESULTS_DIR, "resultados_grs1915_hadronico")


N_GAS = 20.0

SIGMA_PP_CM2 = 3.4e-26
KAPPA_PP = 0.5

# parâmetros livres: [log10(L_p / erg s^-1), índice, log10(E_cut,p / TeV)]
PARAM_NAMES = ["log10_Lp", "alpha_p", "log10_Ecut_p"]
LOWER_BOUNDS = [33.0, 1.3, 0.0]
UPPER_BOUNDS = [41.0, 3.8, 5.0]
P0_INIT = [37.0, 2.3, 3.5]

# grade de energia dos prótons, 1 GeV a 100 PeV (TeV)
E_PROTON_MIN_TEV = 1e-3
E_PROTON_MAX_TEV = 1e5
N_PROTON_BINS = 140

# Nelder-Mead e MCMC
NM_MAXITER = 1000
N_WALKERS = 32
BURN_IN_STEPS = 200
CHAIN_STEPS = 5000

# processos em paralelo
N_PROCESSOS = 4
MAX_TAREFAS_POR_PROCESSO = 50

# log_prob do ajuste leptônico, para o AIC
LOGPROB_LEPTONICO = os.path.join(g.OUTPUT_DIR, "log_prob.npy")
NPARAM_LEPTONICO = len(g.PARAM_NAMES)

# W_p de outros trabalhos, só para comparar na saída
W_P_LITERATURA = [
    ("Martí-Devesa & Olivera-Nieto 2025 (>1 GeV, n ~ 18 cm^-3)", 3e49),
    ("LHAASO 2026 (n = 100 cm^-3; escala com 100/n)", 7.9e49 * 100.0 / N_GAS),
]


# parâmetros derivados
AGE_S = g.AGE_YEARS * g.YEAR_S
T_PP_S = 1.0 / (N_GAS * KAPPA_PP * SIGMA_PP_CM2 * g.C_LIGHT)
L_EDD = 1.26e38 * g.M_BH_MSUN    # erg/s


# modelo hadrônico (pp)
def model_components(par, ene_grid_TeV):
    """Devolve o SED pp absorvido e o intrínseco na grade ene_grid_TeV."""
    a, b, f = (np.clip(p, lo, hi) for p, lo, hi in zip(par, LOWER_BOUNDS, UPPER_BOUNDS))

    fu = gp.Utils()
    fr = gp.Radiation()
    fr.ToggleQuietMode()

    # injeção: lei de potência com corte exponencial, normalizada para L_p (erg/s)
    e = np.logspace(np.log10(E_PROTON_MIN_TEV), np.log10(E_PROTON_MAX_TEV),
                    N_PROTON_BINS) * gp.TeV_to_erg
    q = np.maximum(e ** -b * np.exp(-e / (10 ** f * gp.TeV_to_erg)), 1e-300)
    q *= 10 ** a / fu.Integrate(list(zip(e, q * e)))

    # sem perdas nem escape: N_p = Q_p * idade
    fr.SetProtons(np.array(list(zip(e, q * AGE_S))))
    fr.SetAmbientDensity(N_GAS)
    fr.SetDistance(g.DISTANCE_PC)
    fr.CalculateDifferentialPhotonSpectrum(ene_grid_TeV * gp.TeV_to_erg)

    intr = g._extract_sed_on_grid(fr.GetPPSED(), ene_grid_TeV)
    return intr * g.attenuation(ene_grid_TeV), intr


def model_sed(par, ene_grid_TeV):
    return model_components(par, ene_grid_TeV)[0]


# verossimilhança (a mesma do leptônico)
def log_prior(theta):
    for p, lo, hi in zip(theta, LOWER_BOUNDS, UPPER_BOUNDS):
        if not lo < p < hi:
            return -np.inf
    return 0.0


def log_likelihood(theta, x, y, yerr, x_ul, y_ul):
    e_all, inv = np.unique(np.concatenate([x, x_ul]), return_inverse=True)
    m_all = model_sed(theta, e_all)[inv]
    model_y, model_ul = m_all[:len(x)], m_all[len(x):]
    sigma2 = yerr ** 2 + (g.SYSTEMATIC_ERR_FRAC * y) ** 2
    ll = -0.5 * np.sum((y - model_y) ** 2 / sigma2 + np.log(2.0 * np.pi * sigma2))
    if len(x_ul) > 0:
        ll += np.sum(norm.logcdf((y_ul - model_ul) / (g.UL_SIGMA_FRAC * y_ul)))
    return ll


def log_prob(theta, x, y, yerr, x_ul, y_ul):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta, x, y, yerr, x_ul, y_ul)
    return lp + ll if np.isfinite(ll) else -np.inf


def neg_log_prob(theta, *args):
    lp = log_prob(theta, *args)
    return 1e30 if not np.isfinite(lp) else -lp


# programa principal
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(42)   # semente fixa

    print("Modelo hadrônico (pp com o gás molecular):")
    print(f"  Densidade do gás               = {N_GAS:.0f} cm^-3")
    print(f"  Idade da injeção               = {g.AGE_YEARS:.1e} anos")
    print(f"  Tempo de perda pp              = {T_PP_S / g.YEAR_S:.2e} anos "
          f"(t_pp / idade = {T_PP_S / AGE_S:.0f})")
    print(f"  L_Edd ({g.M_BH_MSUN} M_sun)          = {L_EDD:.2e} erg/s")

    x, y, yerr, x_ul, y_ul = g.carregar_dados()
    ndim = len(PARAM_NAMES)
    print(f"{len(x)} detecções e {len(x_ul)} upper limits (mesmos dados do ajuste leptônico)")
    if len(x) == 0:
        sys.exit("ERRO: nenhuma detecção na janela de energia escolhida.")
    data_args = (x, y, yerr, x_ul, y_ul)

    # --- máximo da posterior ---
    print("Procurando o máximo da posterior (Nelder-Mead)...")
    res = opt.minimize(neg_log_prob, P0_INIT, args=data_args, method="Nelder-Mead",
                       bounds=list(zip(LOWER_BOUNDS, UPPER_BOUNDS)),
                       options={"maxiter": NM_MAXITER, "xatol": 1e-3, "fatol": 1e-3})
    best = res.x
    print(f"  Convergiu: {res.success} ({res.message})")
    for name, val in zip(PARAM_NAMES, best):
        print(f"  {name:13s} = {val:.3f}")

    # --- MCMC ---
    print("Iniciando o MCMC com emcee...")
    span = np.array(UPPER_BOUNDS) - np.array(LOWER_BOUNDS)
    pos = best + 0.02 * span * np.random.randn(N_WALKERS, ndim)
    for i in range(ndim):
        m = 1e-3 * span[i]
        pos[:, i] = np.clip(pos[:, i], LOWER_BOUNDS[i] + m, UPPER_BOUNDS[i] - m)

    with Pool(processes=N_PROCESSOS, maxtasksperchild=MAX_TAREFAS_POR_PROCESSO) as pool:
        sampler = emcee.EnsembleSampler(N_WALKERS, ndim, log_prob, pool=pool, args=data_args)
        state = sampler.run_mcmc(pos, BURN_IN_STEPS, progress=True)
        print("Fim da fase de burn-in.")
        sampler.reset()
        sampler.run_mcmc(state, CHAIN_STEPS, progress=True)
        print("Fim do MCMC.")

    print(f"Fração de aceitação média: {np.mean(sampler.acceptance_fraction):.3f} (ideal ~0.2-0.5)")
    tau_ac = sampler.get_autocorr_time(quiet=True)
    print("Tempo de autocorrelação por parâmetro:", np.round(tau_ac, 1))
    if CHAIN_STEPS < 50 * np.nanmax(tau_ac):
        print("AVISO: cadeia mais curta que 50x o tempo de autocorrelação.")

    flat = sampler.get_chain(flat=True)
    logp = sampler.get_log_prob()
    np.save(os.path.join(OUTPUT_DIR, "chain.npy"), sampler.get_chain())
    np.save(os.path.join(OUTPUT_DIR, "log_prob.npy"), logp)

    print("Resultados (mediana e intervalo de 68%):")
    for i, name in enumerate(PARAM_NAMES):
        q16, q50, q84 = np.percentile(flat[:, i], [16, 50, 84])
        print(f"  {name:13s} = {q50:.3f} +{q84 - q50:.3f} -{q50 - q16:.3f}")

    lp16, lp50, lp84 = np.percentile(flat[:, 0], [16, 50, 84])
    print(f"Potência em prótons: L_p ~ {10 ** lp50:.1e} erg/s ({10 ** lp16:.1e} a {10 ** lp84:.1e}), "
          f"ou {10 ** lp50 / L_EDD:.1e} L_Edd")
    print(f"Energia total em prótons: W_p = L_p x idade ~ {10 ** lp50 * AGE_S:.1e} erg")
    for ref, w in W_P_LITERATURA:
        print(f"  comparação: {ref}: W_p ~ {w:.1e} erg")

    # --- comparação com o leptônico (AIC) ---
    lnl_had = float(np.max(logp))
    aic_had = 2 * ndim - 2 * lnl_had
    print(f"Hadrônico: ln L_max = {lnl_had:.2f}, AIC = {aic_had:.2f} (k = {ndim})")
    if os.path.exists(LOGPROB_LEPTONICO):
        lnl_lep = float(np.max(np.load(LOGPROB_LEPTONICO)))
        aic_lep = 2 * NPARAM_LEPTONICO - 2 * lnl_lep
        print(f"Leptônico: ln L_max = {lnl_lep:.2f}, AIC = {aic_lep:.2f} (k = {NPARAM_LEPTONICO})")
        print(f"Delta AIC (hadrônico - leptônico) = {aic_had - aic_lep:.2f} "
              "(negativo favorece o hadrônico; |Delta| < 2 = sem preferência)")
    else:
        print(f"(log_prob do ajuste leptônico não encontrado em '{LOGPROB_LEPTONICO}')")

    # --- corner plot ---
    labels = [r"$\log_{10}(L_p/{\rm erg\,s^{-1}})$", r"$\alpha_p$",
              r"$\log_{10}(E_{\rm cut,p}/{\rm TeV})$"]
    fig_c = corner.corner(flat, labels=labels, truths=best,
                          quantiles=[0.16, 0.5, 0.84], show_titles=True)
    fig_c.savefig(os.path.join(OUTPUT_DIR, "corner.png"), dpi=150)

    # --- SED ---
    all_x = np.concatenate([x, x_ul]) if len(x_ul) else x
    ene_plot = np.logspace(np.log10(all_x.min() * 0.3), np.log10(all_x.max() * 3.0), 140)
    idx = np.random.choice(len(flat), min(100, len(flat)), replace=False)
    with Pool(processes=N_PROCESSOS, maxtasksperchild=MAX_TAREFAS_POR_PROCESSO) as pool:
        draws = np.array(pool.starmap(model_sed, [(flat[k], ene_plot) for k in idx]))
    lo, hi = np.percentile(draws, [16, 84], axis=0)
    tot, intr = model_components(best, ene_plot)

    def _pos(arr):
        return np.where(arr > 0, arr, np.nan)

    fig_s = plt.figure(figsize=(8, 6))
    plt.fill_between(ene_plot, _pos(lo), _pos(hi), color="tab:orange", alpha=0.25,
                     label="Posterior (68%)")
    plt.loglog(ene_plot, _pos(tot), color="tab:orange", lw=2, label="pp, melhor ajuste (absorvido)")
    plt.loglog(ene_plot, _pos(intr), ":", color="tab:orange", lw=1.2, label="pp, intrínseco")
    plt.errorbar(x, y, yerr=yerr, fmt="ro", ms=5, label="Detecções (Fermi-LAT e LHAASO)")
    if len(x_ul):
        plt.errorbar(x_ul, y_ul, yerr=0.3 * y_ul, uplims=True, fmt="kv", ms=5, alpha=0.7,
                     label="Upper limits")
    all_y = np.concatenate([y, y_ul]) if len(y_ul) else y
    plt.xlabel("Energy [TeV]")
    plt.ylabel(r"$E^2 dN/dE$ [erg/cm$^2$/s]")
    plt.title("GRS 1915+105 - Ajuste hadrônico (pp)")
    plt.ylim(bottom=max(all_y.min() * 1e-2, 1e-16), top=all_y.max() * 1e2)
    plt.legend(fontsize=8)
    plt.grid(True, which="both", ls="--", alpha=0.3)
    fig_s.savefig(os.path.join(OUTPUT_DIR, "sed.png"), dpi=150)
    print(f"Figuras e cadeias salvas em '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()