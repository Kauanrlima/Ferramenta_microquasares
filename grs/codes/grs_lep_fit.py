"""
Ajuste leptônico do SED gama de GRS 1915+105, de GeV a PeV.

Para roda:
    MPLBACKEND=Agg nohup python3 -u grs_lep_fit.py > ../logs_grs1915/fit_lep.log 2>&1 &
"""

import os
# uma thread de OpenMP por processo; tem que vir antes dos imports
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import csv
from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as opt
from scipy.stats import norm
from scipy.integrate import trapezoid
import emcee
from multiprocessing import Pool
import corner
import gappa as gp


# configurações e parâmetros

# caminhos relativos à pasta do script (grs1915/codes); o ajuste usa o gama_GRS1915.csv
CODES_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CODES_DIR)
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs_grs1915")

DATA_PATH = os.path.join(PROJECT_DIR, "gama_GRS1915.csv")
SED_BUILDER_PATH = os.path.join(PROJECT_DIR, "CSV_unificado_GRS.csv")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "resultados_grs1915_leptonico")

# janela do ajuste (TeV): 100 MeV a 10 PeV
GAMMA_EMIN_TEV = 1e-4
GAMMA_EMAX_TEV = 1e4

USE_UPPER_LIMITS = True
UL_SIGMA_FRAC = 0.3          # largura do termo dos limites superiores
SYSTEMATIC_ERR_FRAC = 0.05   # erro sistemático em quadratura

# filtro angular; os pontos do gama_GRS1915.csv não têm distância e ficam todos
MAX_ANG_DIST_ARCSEC = 300.0

# parâmetros fixos do sistema
DISTANCE_PC = 9.4e3          # Reid & Miller-Jones 2023
M_BH_MSUN = 12.4             # Reid et al. (2014)
P_ORB_DAYS = 33.85           # período orbital (Steeghs et al. 2013)

# idade da injeção (anos); idade do jato ~0,09-0,2 Myr (LHAASO 2026)
AGE_YEARS = 1e5

TARGET_FIELDS = [
    ("CMB",                    2.725, 0.26),
    ("Infravermelho (poeira)", 30.0,  0.43),
    ("Estrelas (NIR/óptico)",  4000.0, 0.74),
]

# absorção gama-gama na CMB no caminho até a Terra
APPLY_GG_ABSORPTION = True

# parâmetros livres [a, b, c, f]:
#   a = log10(L_inj / erg s^-1), potência injetada nos elétrons
#   b = índice espectral
#   c = log10(B / G), campo do meio (1 uG = 1e-6 G)
#   f = log10(E_cut / TeV), energia de corte
PARAM_NAMES = ["log10_Linj", "alpha", "log10_B", "log10_Ecut"]
LOWER_BOUNDS = [32.0, 1.3, -6.5, -1.0]
UPPER_BOUNDS = [39.0, 3.8, -3.0,  4.0]
P0_INIT = [35.5, 2.3, -5.3, 2.5]

# prior E_cut <= E_max(B) (perdas síncrotron, Carpio et al. 2026, eq. 9) com
# beta = 0,05 e eta = 2, os valores de Carpio et al. (2026, tab. 1) para esta fonte;
# com B ~ 1 uG dá E_max ~ 750 TeV
USE_EMAX_PRIOR = True
BETA_SHOCK = 0.05
ETA_ACC = 2.0

# Nelder-Mead e MCMC
NM_MAXITER = 1500
N_WALKERS = 32
BURN_IN_STEPS = 200
CHAIN_STEPS = 5000

# processos em paralelo (cada um ocupa ~600 MB)
N_PROCESSOS = 4
MAX_TAREFAS_POR_PROCESSO = 50

# grade de energia dos elétrons, 100 MeV a 10 PeV (TeV)
E_ELECTRON_MIN_TEV = 1e-4
E_ELECTRON_MAX_TEV = 1e4
N_ELECTRON_BINS = 140


# constantes (cgs)
C_LIGHT = 2.99792458e10      # cm/s
H_PLANCK = 6.62607015e-27    # erg s
K_BOLTZ = 1.380649e-16       # erg/K
A_RAD = 7.5657e-15           # erg cm^-3 K^-4
SIGMA_T = 6.6524587e-25      # cm^2
ME_C2 = 8.1871057e-7         # erg
G_GRAV = 6.67430e-8          # cgs
M_SUN = 1.98847e33           # g
R_SUN = 6.957e10             # cm
PC_CM = 3.0857e18            # cm
YEAR_S = 3.15576e7           # s
EV_ERG = 1.602176634e-12     # erg


# leitura dos dados (mesmo leitor do script de Cygnus X-1)
def _parse_ssdc_flux_field(field):
    """Lê o campo de fluxo do SED Builder e devolve (valor, erro, is_upper_limit)."""
    field = field.strip()
    if field.startswith("&le;"):
        return float(field.replace("&le;", "")), 0.0, True
    if "&plusmn;" in field:
        val_str, err_str = field.split("&plusmn;")
        err = abs(float(err_str))
        return float(val_str), err, err <= 0
    if "+" in field and "/-" in field:
        val_str, rest = field.split("+", 1)
        err_plus_str, err_minus_str = rest.split("/", 1)
        err = 0.5 * (abs(float(err_plus_str)) + abs(float(err_minus_str.lstrip("-"))))
        return float(val_str), err, err <= 0
    return float(field), 0.0, True


def load_sed_builder_csv(filepath, emin_TeV=None, emax_TeV=None, max_dist_arcsec=None):
    """
    Lê o CSV do SED Builder e devolve, em ordem de energia, as detecções
    (E_TeV, E2dN/dE, erro) e os limites superiores (E_TeV, E2dN/dE).
    """
    h_eV_s = 4.135667696e-15
    det_e, det_f, det_err, ul_e, ul_f = [], [], [], [], []
    seen = set()
    with open(filepath, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for parts in reader:
            if len(parts) < 8:
                continue
            try:
                freq_hz = float(parts[6])
                flux_val, flux_err, is_ul = _parse_ssdc_flux_field(parts[7])
            except (ValueError, IndexError):
                continue
            if max_dist_arcsec is not None and parts[5].strip():
                try:
                    if float(parts[5]) > max_dist_arcsec:
                        continue
                except ValueError:
                    pass
            key = (freq_hz, flux_val, flux_err, is_ul)
            if key in seen or flux_val <= 0:
                continue
            seen.add(key)
            energy_TeV = h_eV_s * freq_hz * 1e-12
            if emin_TeV is not None and energy_TeV < emin_TeV:
                continue
            if emax_TeV is not None and energy_TeV > emax_TeV:
                continue
            if is_ul:
                ul_e.append(energy_TeV)
                ul_f.append(flux_val)
            else:
                det_e.append(energy_TeV)
                det_f.append(flux_val)
                det_err.append(flux_err)
    det_e, det_f, det_err = map(np.array, (det_e, det_f, det_err))
    ul_e, ul_f = map(np.array, (ul_e, ul_f))
    o_det, o_ul = np.argsort(det_e), np.argsort(ul_e)
    return (det_e[o_det], det_f[o_det], det_err[o_det]), (ul_e[o_ul], ul_f[o_ul])


def _extract_sed_on_grid(sed_2d, ene_grid_TeV):
    """
    Põe o SED do GAMERA na grade ene_grid_TeV, interpolando em log-log.
    Pontos que o GAMERA omite (fluxo nulo) ficam como 0.
    """
    sed_2d = np.array(sed_2d)
    if sed_2d.ndim < 2 or sed_2d.shape[0] == 0:
        return np.zeros_like(ene_grid_TeV, dtype=float)
    if sed_2d.shape[0] == len(ene_grid_TeV):
        return sed_2d[:, 1]
    e, f = sed_2d[:, 0], sed_2d[:, 1]
    lg = np.log10(ene_grid_TeV)

    def _residuo(e_tev):
        le = np.log10(e_tev[e_tev > 0])
        return np.mean(np.min(np.abs(le[:, None] - lg[None, :]), axis=1))

    e_tev = e / gp.TeV_to_erg if _residuo(e / gp.TeV_to_erg) < _residuo(e) else e
    good = (e_tev > 0) & (f > 0)
    if np.count_nonzero(good) < 2:
        return np.zeros_like(ene_grid_TeV, dtype=float)
    out = 10 ** np.interp(lg, np.log10(e_tev[good]), np.log10(f[good]))
    out[(ene_grid_TeV < e_tev[good].min()) | (ene_grid_TeV > e_tev[good].max())] = 0.0
    return out


# absorção gama-gama na CMB
def _sigma_gg(s):
    """Seção de choque de Breit-Wheeler em função de s; nula abaixo do limiar s = 1."""
    sigma = np.zeros_like(s)
    above = s > 1.0
    beta = np.sqrt(1.0 - 1.0 / s[above])
    sigma[above] = (3.0 * SIGMA_T / 16.0) * (1.0 - beta ** 2) * (
        (3.0 - beta ** 4) * np.log((1.0 + beta) / (1.0 - beta)) - 2.0 * beta * (2.0 - beta ** 2))
    return sigma


def tau_gg_cmb(ene_TeV, n_eps=200, n_mu=64):
    """
    tau gama-gama na CMB (corpo negro de 2,725 K) no caminho até a Terra.
    Os campos infravermelhos da Galáxia não entram.
    """
    t_cmb = 2.725
    kT = K_BOLTZ * t_cmb
    eps = np.logspace(np.log10(1e-2 * kT), np.log10(30.0 * kT), n_eps)
    n_eps_dens = 8.0 * np.pi * eps ** 2 / ((H_PLANCK * C_LIGHT) ** 3 * np.expm1(eps / kT))
    mu = np.linspace(-1.0, 1.0, n_mu)
    E = np.asarray(ene_TeV, dtype=float)[:, None, None] * gp.TeV_to_erg
    s = E * eps[None, :, None] * (1.0 - mu[None, None, :]) / (2.0 * ME_C2 ** 2)
    sigma_avg = trapezoid(0.5 * (1.0 - mu[None, None, :]) * _sigma_gg(s), mu, axis=2)
    return DISTANCE_PC * PC_CM * trapezoid(n_eps_dens[None, :] * sigma_avg, eps, axis=1)


@lru_cache(maxsize=16)
def _attenuation_cached(ene_bytes):
    return np.exp(-tau_gg_cmb(np.frombuffer(ene_bytes, dtype=float)))


def attenuation(ene_TeV):
    if not APPLY_GG_ABSORPTION:
        return np.ones_like(ene_TeV, dtype=float)
    return _attenuation_cached(np.ascontiguousarray(ene_TeV, dtype=float).tobytes())


# modelo
def model_components(par, ene_grid_TeV):
    """
    Devolve (total absorvido, síncrotron, IC absorvido, total intrínseco).
    par = [log L_inj, índice, log B, log E_cut].
    """
    a, b, c, f = (np.clip(p, lo, hi) for p, lo, hi in zip(par, LOWER_BOUNDS, UPPER_BOUNDS))

    fu = gp.Utils()
    fp = gp.Particles()
    fr = gp.Radiation()
    fp.ToggleQuietMode()
    fr.ToggleQuietMode()
    fp.SetSolverMethod(1)

    bfield = 10 ** c
    e_cut_erg = 10 ** f * gp.TeV_to_erg

    # injeção: lei de potência com corte exponencial, normalizada para L_inj (erg/s)
    energy_in_erg = np.logspace(np.log10(E_ELECTRON_MIN_TEV), np.log10(E_ELECTRON_MAX_TEV),
                                N_ELECTRON_BINS) * gp.TeV_to_erg
    injection = np.maximum(energy_in_erg ** -b * np.exp(-energy_in_erg / e_cut_erg), 1e-300)
    injection *= 10 ** a / fu.Integrate(list(zip(energy_in_erg, injection * energy_in_erg)))

    fp.SetBField(bfield)
    for _, temp, u_ev in TARGET_FIELDS:
        fp.AddThermalTargetPhotons(temp, u_ev * EV_ERG, 150)
    fp.SetCustomInjectionSpectrum(np.array(list(zip(energy_in_erg, injection))))
    fp.SetAge(AGE_YEARS)
    fp.CalculateElectronSpectrum()

    fr.AddArbitraryTargetPhotons(fp.GetTargetPhotons())
    fr.SetBField(bfield)
    fr.SetDistance(DISTANCE_PC)
    fr.SetElectrons(np.array(fp.GetParticleSpectrum()))
    fr.CalculateDifferentialPhotonSpectrum(ene_grid_TeV * gp.TeV_to_erg)

    total_intr = _extract_sed_on_grid(fr.GetTotalSED(), ene_grid_TeV)
    synch_sed = _extract_sed_on_grid(fr.GetSynchrotronSED(), ene_grid_TeV)
    ic_sed = _extract_sed_on_grid(fr.GetICSED(), ene_grid_TeV)
    att = attenuation(ene_grid_TeV)
    return total_intr * att, synch_sed * att, ic_sed * att, total_intr


def model_sed(par, ene_grid_TeV):
    """SED total com absorção, o que é comparado com os dados."""
    return model_components(par, ene_grid_TeV)[0]


# prior e verossimilhança (iguais às de Cygnus X-1)
def e_max_tev(log10_B):
    """Energia máxima dos elétrons (TeV) limitada pelas perdas síncrotron."""
    return 7.3e3 * (10.0 ** np.asarray(log10_B) / 1e-5) ** -0.5 * BETA_SHOCK / np.sqrt(ETA_ACC)


def log_prior(theta):
    for p, lo, hi in zip(theta, LOWER_BOUNDS, UPPER_BOUNDS):
        if not lo < p < hi:
            return -np.inf
    if USE_EMAX_PRIOR and theta[3] > np.log10(e_max_tev(theta[2])):
        return -np.inf
    return 0.0


def log_likelihood(theta, x, y, yerr, x_ul, y_ul):
    e_all, inv = np.unique(np.concatenate([x, x_ul]), return_inverse=True)
    m_all = model_sed(theta, e_all)[inv]
    model_y, model_ul = m_all[:len(x)], m_all[len(x):]
    sigma2 = yerr ** 2 + (SYSTEMATIC_ERR_FRAC * y) ** 2
    ll = -0.5 * np.sum((y - model_y) ** 2 / sigma2 + np.log(2.0 * np.pi * sigma2))
    if len(x_ul) > 0:
        ll += np.sum(norm.logcdf((y_ul - model_ul) / (UL_SIGMA_FRAC * y_ul)))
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


def carregar_dados():
    (x, y, yerr), (x_ul, y_ul) = load_sed_builder_csv(
        DATA_PATH, emin_TeV=GAMMA_EMIN_TEV, emax_TeV=GAMMA_EMAX_TEV,
        max_dist_arcsec=MAX_ANG_DIST_ARCSEC)
    if not USE_UPPER_LIMITS:
        x_ul, y_ul = np.array([]), np.array([])
    return x, y, yerr, x_ul, y_ul


# programa principal
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(42)   # semente fixa

    print("Parâmetros fixos (GRS 1915+105):")
    print(f"  Distância             = {DISTANCE_PC / 1e3:.1f} kpc")
    print(f"  Idade da injeção      = {AGE_YEARS:.1e} anos")
    for nome, temp, u_ev in TARGET_FIELDS:
        print(f"  Alvo IC: {nome:24s} T = {temp:7.1f} K, U = {u_ev:.2f} eV/cm3")
    if APPLY_GG_ABSORPTION:
        e_ref = np.array([0.1, 1.0, 2.0]) * 1e3
        print("  Absorção na CMB: tau = " + ", ".join(
            f"{t:.2f} em {e / 1e3:.1f} PeV" for e, t in zip(e_ref, tau_gg_cmb(e_ref))))

    x, y, yerr, x_ul, y_ul = carregar_dados()
    ndim = len(PARAM_NAMES)
    print(f"{len(x)} detecções e {len(x_ul)} upper limits entre "
          f"{GAMMA_EMIN_TEV:.0e} e {GAMMA_EMAX_TEV:.0e} TeV")
    if len(x) == 0:
        sys.exit("ERRO: nenhuma detecção na janela de energia escolhida.")
    for e_, f_, s_ in zip(x, y, yerr):
        print(f"  detecção   E = {e_ * 1e3:10.4g} GeV   E2dN/dE = {f_:.3e} +- {s_:.2e}")
    for e_, f_ in zip(x_ul, y_ul):
        print(f"  UL         E = {e_ * 1e3:10.4g} GeV   E2dN/dE < {f_:.3e}")
    data_args = (x, y, yerr, x_ul, y_ul)

    # --- máximo da posterior ---
    print("Procurando o máximo da posterior (Nelder-Mead)...")
    res = opt.minimize(neg_log_prob, P0_INIT, args=data_args, method="Nelder-Mead",
                       bounds=list(zip(LOWER_BOUNDS, UPPER_BOUNDS)),
                       options={"maxiter": NM_MAXITER, "xatol": 1e-3, "fatol": 1e-3})
    best = res.x
    print(f"  Convergiu: {res.success} ({res.message})")
    for name, val in zip(PARAM_NAMES, best):
        print(f"  {name:12s} = {val:.3f}")
    print(f"  B = {10 ** best[2] * 1e6:.2f} uG; E_cut = {10 ** best[3]:.0f} TeV")

    # --- MCMC ---
    print("Iniciando o MCMC com emcee...")
    span = np.array(UPPER_BOUNDS) - np.array(LOWER_BOUNDS)
    pos = best + 0.02 * span * np.random.randn(N_WALKERS, ndim)
    for i in range(ndim):
        margin = 1e-3 * span[i]
        pos[:, i] = np.clip(pos[:, i], LOWER_BOUNDS[i] + margin, UPPER_BOUNDS[i] - margin)
    if USE_EMAX_PRIOR:
        pos[:, 3] = np.minimum(pos[:, 3], np.log10(e_max_tev(pos[:, 2])) - 1e-3)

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
    np.save(os.path.join(OUTPUT_DIR, "chain.npy"), sampler.get_chain())
    np.save(os.path.join(OUTPUT_DIR, "log_prob.npy"), sampler.get_log_prob())

    print("Resultados (mediana e intervalo de 68%):")
    for i, name in enumerate(PARAM_NAMES):
        q16, q50, q84 = np.percentile(flat[:, i], [16, 50, 84])
        print(f"  {name:12s} = {q50:.3f} +{q84 - q50:.3f} -{q50 - q16:.3f}")
    l50 = np.median(flat[:, 0])
    print(f"Energia total injetada nos elétrons: W_e ~ {10 ** l50 * AGE_YEARS * YEAR_S:.1e} erg "
          f"(L_inj x idade)")

    # --- corner plot ---
    labels = [r"$\log_{10}(L_{\rm inj}/{\rm erg\,s^{-1}})$", r"$\alpha$",
              r"$\log_{10}(B/{\rm G})$", r"$\log_{10}(E_{\rm cut}/{\rm TeV})$"]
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
    tot, syn, ic, intr = model_components(best, ene_plot)

    def _pos(arr):
        return np.where(arr > 0, arr, np.nan)

    fig_s = plt.figure(figsize=(8, 6))
    plt.fill_between(ene_plot, _pos(lo), _pos(hi), color="b", alpha=0.2, label="Posterior (68%)")
    plt.loglog(ene_plot, _pos(tot), "b-", lw=2, label="Melhor ajuste (absorvido)")
    if APPLY_GG_ABSORPTION:
        plt.loglog(ene_plot, _pos(intr), "b:", lw=1.2, label="Intrínseco (sem absorção na CMB)")
    plt.loglog(ene_plot, _pos(ic), "g--", lw=1.5, label="Compton inverso (CMB + Galáxia)")
    if np.any(syn > 0):
        plt.loglog(ene_plot, _pos(syn), "m:", lw=1.5, label="Síncrotron")
    plt.errorbar(x, y, yerr=yerr, fmt="ro", ms=5, label="Detecções (Fermi-LAT e LHAASO)")
    if len(x_ul):
        plt.errorbar(x_ul, y_ul, yerr=0.3 * y_ul, uplims=True, fmt="kv", ms=5, alpha=0.7,
                     label="Upper limits")
    all_y = np.concatenate([y, y_ul]) if len(y_ul) else y
    plt.xlabel("Energy [TeV]")
    plt.ylabel(r"$E^2 dN/dE$ [erg/cm$^2$/s]")
    plt.title("GRS 1915+105 - Ajuste leptônico (GAMERA)")
    plt.ylim(bottom=max(all_y.min() * 1e-2, 1e-16), top=all_y.max() * 1e2)
    plt.legend(fontsize=8)
    plt.grid(True, which="both", ls="--", alpha=0.3)
    fig_s.savefig(os.path.join(OUTPUT_DIR, "sed.png"), dpi=150)
    print(f"Figuras e cadeias salvas em '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()