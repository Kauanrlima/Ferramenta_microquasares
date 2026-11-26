"""
Ajuste do SED de Cygnus X-1 em raios gama com modelo leptônico (GAMERA + emcee)

Para rodar:
    MPLBACKEND=Agg nohup python3 -u hadronic_fit_h13.py > ../logs_cygnus/fit_had_h13.log 2>&1 &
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

# caminhos relativos à pasta do script (cygnus/codes): dados em cygnus/, saídas em cygnus/results/
CODES_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CODES_DIR)
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs_cygnus")

# CSV do SED Builder (SSDC) com os pontos do LHAASO acrescentados
DATA_PATH = os.path.join(PROJECT_DIR, "CSV_unificado.csv")

# figuras e cadeias
OUTPUT_DIR = os.path.join(RESULTS_DIR, "resultados_cygx1_gama_v2_h13")

# janela do ajuste (TeV)
GAMMA_EMIN_TEV = 1e-4   # 100 MeV, deixa de fora a cauda MeV da coroa
GAMMA_EMAX_TEV = 1e2    # 100 TeV

USE_UPPER_LIMITS = True

# largura do termo dos limites superiores, em fração do limite:
UL_SIGMA_FRAC = 0.3

# distância angular máxima (arcsec) entre o ponto e a fonte; 300" mantém o 4FGL
MAX_ANG_DIST_ARCSEC = 300.0

# erro sistemático relativo, somado em quadratura (0.05 = 5%)
SYSTEMATIC_ERR_FRAC = 0.05

# parâmetros fixos do sistema
# distância (Miller-Jones et al. 2021)
DISTANCE_PC = 2.22e3

# estrela companheira (HDE 226868)
T_STAR_K = 3.1e4          # temperatura efetiva (Miller-Jones et al. 2021: 31,1 +- 0,7 kK)
R_STAR_RSUN = 22.2        # raio (Miller-Jones et al. 2021, tab. 1)

# órbita (Miller-Jones et al. 2021), para a separação pela 3a lei de Kepler
M_BH_MSUN = 21.2
M_STAR_MSUN = 40.6
P_ORB_DAYS = 5.599829     # Brocksopp et al. 1999


EMISSION_DIST_IN_SEPARATIONS = 2.92

# velocidade do jato; T_DYN_S = d / v_jato é o t_esc do ajuste hadrônico
V_JET_CM_S = 0.3 * 2.998e10   # ~0.3c

# liga/desliga a absorção gama-gama
APPLY_GG_ABSORPTION = True

# parâmetros livres [a, b, c, f]:
#   a = log10(L_inj / erg s^-1), potência injetada nos elétrons
#   b = índice espectral
#   c = log10(B / G)
#   f = log10(E_cut / TeV), energia de corte
PARAM_NAMES = ["log10_Linj", "alpha", "log10_B", "log10_Ecut"]
LOWER_BOUNDS = [33.0, 1.3, -4.0, -1.5]
UPPER_BOUNDS = [40.0, 3.8,  3.0,  3.0]
P0_INIT = [34.99, 2.13, -2.9, 1.67]   # MAP de d=1, L_inj reescalado

USE_EMAX_PRIOR = True
BETA_SHOCK = 0.3   # v_choque / c, igual à do jato
ETA_ACC = 1.0      # eficiência da aceleração (1 = limite de Bohm)

# processos em paralelo (cada um ocupa ~600 MB)
N_PROCESSOS = 4
MAX_TAREFAS_POR_PROCESSO = 50

# grade de energia dos elétrons, 100 MeV a 1 PeV (TeV)
E_ELECTRON_MIN_TEV = 1e-4
E_ELECTRON_MAX_TEV = 1e3
N_ELECTRON_BINS = 120


# constantes (cgs) e parâmetros derivados
C_LIGHT = 2.99792458e10      # cm/s
H_PLANCK = 6.62607015e-27    # erg s
K_BOLTZ = 1.380649e-16       # erg/K
A_RAD = 7.5657e-15           # erg cm^-3 K^-4
SIGMA_T = 6.6524587e-25      # cm^2
ME_C2 = 8.1871057e-7         # erg
G_GRAV = 6.67430e-8          # cgs
M_SUN = 1.98847e33           # g
R_SUN = 6.957e10             # cm
AU_CM = 1.495978707e13       # cm
YEAR_S = 3.15576e7           # s


def orbital_separation_cm():
    """Separação orbital pela 3a lei de Kepler."""
    m_tot = (M_BH_MSUN + M_STAR_MSUN) * M_SUN
    p_s = P_ORB_DAYS * 86400.0
    return (G_GRAV * m_tot * p_s ** 2 / (4.0 * np.pi ** 2)) ** (1.0 / 3.0)


def stellar_energy_density(dist_cm):
    """
    Densidade de energia dos fótons da estrela a uma distância dist_cm do centro
    (corpo negro diluído, r >> R): U = L / (4 pi r^2 c) = a T^4 R^2 / (4 r^2).
    """
    r_star = R_STAR_RSUN * R_SUN
    return A_RAD * T_STAR_K ** 4 * r_star ** 2 / (4.0 * dist_cm ** 2)


SEPARATION_CM = orbital_separation_cm()
EMISSION_DIST_CM = EMISSION_DIST_IN_SEPARATIONS * SEPARATION_CM
U_RAD = stellar_energy_density(EMISSION_DIST_CM)          # erg/cm3
T_DYN_S = EMISSION_DIST_CM / V_JET_CM_S                    # tempo dinâmico

SAFE_AGE_YEARS = 1e2


# leitura do CSV do SED Builder

def _parse_ssdc_flux_field(field):
    """
    Lê o campo de fluxo do SED Builder e devolve (valor, erro, is_upper_limit).

    Formatos no CSV: "&le; 1.9611E-11" (limite superior), "1.2668E-12 &plusmn; 3.0E-13"
    e "1.1974E-12+4.8583E-13/-4.8583E-13", às vezes com "/--" nos pontos do Fermi.
    """
    field = field.strip()

    # limite superior
    if field.startswith("&le;"):
        return float(field.replace("&le;", "")), 0.0, True

    # erro simétrico (&plusmn;)
    if "&plusmn;" in field:
        val_str, err_str = field.split("&plusmn;")
        err = abs(float(err_str))
        return float(val_str), err, err <= 0

    # erro assimétrico valor+erro/-erro (às vezes "/--"); usa o módulo dos dois lados
    if "+" in field and "/-" in field:
        val_str, rest = field.split("+", 1)
        err_plus_str, err_minus_str = rest.split("/", 1)
        err_plus = abs(float(err_plus_str))
        err_minus = abs(float(err_minus_str.lstrip("-")))
        err = 0.5 * (err_plus + err_minus)
        return float(val_str), err, err <= 0

    # sem erro: trata como limite superior
    return float(field), 0.0, True


def load_sed_builder_csv(filepath, emin_TeV=None, emax_TeV=None,
                         max_dist_arcsec=None):
    """
    Lê o CSV do SED Builder e devolve, em ordem de energia, as detecções
    (E_TeV, E2dN/dE, erro) e os limites superiores (E_TeV, E2dN/dE).
    """
    h_eV_s = 4.135667696e-15
    eV_to_TeV = 1e-12

    det_e, det_f, det_err = [], [], []
    ul_e, ul_f = [], []
    seen = set()   # remove linhas duplicadas (o CSV unificado repete alguns pontos)

    with open(filepath, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=",")
        next(reader, None)  # pula o cabeçalho
        for parts in reader:
            if len(parts) < 8:
                continue
            try:
                freq_hz = float(parts[6])
                flux_val, flux_err, is_ul = _parse_ssdc_flux_field(parts[7])
            except (ValueError, IndexError):
                continue

            # filtro angular (coluna 5, arcsec)
            if max_dist_arcsec is not None and parts[5].strip():
                try:
                    if float(parts[5]) > max_dist_arcsec:
                        continue
                except ValueError:
                    pass

            key = (freq_hz, flux_val, flux_err, is_ul)
            if key in seen:
                continue
            seen.add(key)

            if flux_val <= 0:
                continue

            energy_TeV = h_eV_s * freq_hz * eV_to_TeV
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

    o_det = np.argsort(det_e)
    o_ul = np.argsort(ul_e)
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

    # a energia volta em erg ou em TeV; usa a unidade que bate com a grade pedida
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


# absorção gama-gama nos fótons da estrela
def _sigma_gg(s):
    """
    Seção de choque de Breit-Wheeler em função de
    s = E eps (1 - cos theta) / (2 (m_e c^2)^2); zero abaixo de s = 1.
    """
    sigma = np.zeros_like(s)
    above = s > 1.0
    beta = np.sqrt(1.0 - 1.0 / s[above])
    sigma[above] = (3.0 * SIGMA_T / 16.0) * (1.0 - beta ** 2) * (
        (3.0 - beta ** 4) * np.log((1.0 + beta) / (1.0 - beta))
        - 2.0 * beta * (2.0 - beta ** 2)
    )
    return sigma


@lru_cache(maxsize=16)
def _gg_attenuation_cached(ene_bytes):
    ene_TeV = np.frombuffer(ene_bytes, dtype=float)
    return gg_attenuation(ene_TeV)


def gg_attenuation(ene_TeV, n_eps=200, n_mu=64):
    """
    exp(-tau) para fótons de energia ene_TeV. Campo isotrópico (corpo negro
    diluído com densidade U_RAD) e constante ao longo de EMISSION_DIST_CM;
    no sistema real o campo é anisotrópico e tau muda com a fase orbital.
    """
    kT = K_BOLTZ * T_STAR_K
    dilution = U_RAD / (A_RAD * T_STAR_K ** 4)

    eps = np.logspace(np.log10(1e-2 * kT), np.log10(30.0 * kT), n_eps)    # erg
    n_eps_dens = dilution * 8.0 * np.pi * eps ** 2 / (
        (H_PLANCK * C_LIGHT) ** 3 * np.expm1(eps / kT))                    # fótons/cm3/erg
    mu = np.linspace(-1.0, 1.0, n_mu)

    E = np.asarray(ene_TeV, dtype=float)[:, None, None] * gp.TeV_to_erg
    s = E * eps[None, :, None] * (1.0 - mu[None, None, :]) / (2.0 * ME_C2 ** 2)
    integrand_mu = 0.5 * (1.0 - mu[None, None, :]) * _sigma_gg(s)          # média angular
    sigma_avg = trapezoid(integrand_mu, mu, axis=2)                           # (nE, n_eps)
    tau = EMISSION_DIST_CM * trapezoid(n_eps_dens[None, :] * sigma_avg, eps, axis=1)
    return np.exp(-tau)


def attenuation(ene_TeV):
    if not APPLY_GG_ABSORPTION:
        return np.ones_like(ene_TeV, dtype=float)
    return _gg_attenuation_cached(np.ascontiguousarray(ene_TeV, dtype=float).tobytes())


# modelo (o mesmo no ajuste e nos gráficos)
def model_components(par, ene_grid_TeV):
    """
    Devolve (total absorvido, síncrotron, IC absorvido, total intrínseco) na
    grade ene_grid_TeV. par = [log L_inj, índice, log B, log E_cut].
    """
    a, b, c, f = (np.clip(p, lo, hi) for p, lo, hi in zip(par, LOWER_BOUNDS, UPPER_BOUNDS))

    fu = gp.Utils()
    fp = gp.Particles()
    fr = gp.Radiation()
    fp.ToggleQuietMode()
    fr.ToggleQuietMode()
    fp.SetSolverMethod(1)

    l_inj = 10 ** a
    bfield = 10 ** c
    e_cut_erg = 10 ** f * gp.TeV_to_erg

    # injeção: lei de potência com corte exponencial, normalizada para que
    # a integral de E Q(E) dE seja L_inj (erg/s)
    energy_in_erg = np.logspace(np.log10(E_ELECTRON_MIN_TEV), np.log10(E_ELECTRON_MAX_TEV),
                                N_ELECTRON_BINS) * gp.TeV_to_erg
    injection = energy_in_erg ** -b * np.exp(-energy_in_erg / e_cut_erg)
    # piso para não ter zero exato quando E_cut é baixo (zeros quebram a interpolação do GAMERA)
    injection = np.maximum(injection, 1e-300)
    injection *= l_inj / fu.Integrate(list(zip(energy_in_erg, injection * energy_in_erg)))
    injection_spectrum = np.array(list(zip(energy_in_erg, injection)))

    fp.SetBField(bfield)
    fp.AddThermalTargetPhotons(T_STAR_K, U_RAD, 150)
    fp.SetCustomInjectionSpectrum(injection_spectrum)
    fr.AddArbitraryTargetPhotons(fp.GetTargetPhotons())
    fr.SetBField(bfield)
    fr.SetDistance(DISTANCE_PC)

    # grade de tempo de 10 anos até SAFE_AGE_YEARS, para o solver ficar estável
    for t_yr in np.logspace(1, np.log10(SAFE_AGE_YEARS), 2):
        fp.SetAge(t_yr)
        fp.CalculateElectronSpectrum()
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


# prior e verossimilhança
def e_max_tev(log10_B):
    """Energia máxima dos elétrons (TeV) limitada pelas perdas síncrotron."""
    return 7.3e3 * (10.0 ** np.asarray(log10_B) / 1e-5) ** -0.5 * BETA_SHOCK / np.sqrt(ETA_ACC)


def log_prior(theta):
    for p, lo, hi in zip(theta, LOWER_BOUNDS, UPPER_BOUNDS):
        if not lo < p < hi:
            return -np.inf
    # E_cut <= E_max(B)
    if USE_EMAX_PRIOR and theta[3] > np.log10(e_max_tev(theta[2])):
        return -np.inf
    return 0.0


def log_likelihood(theta, x, y, yerr, x_ul, y_ul):
    # uma chamada do GAMERA para detecções e limites juntos (np.unique ordena e tira repetidos)
    e_all, inv = np.unique(np.concatenate([x, x_ul]), return_inverse=True)
    m_all = model_sed(theta, e_all)[inv]
    model_y, model_ul = m_all[:len(x)], m_all[len(x):]

    # detecções: gaussiana, erro estatístico + sistemático
    sigma2 = yerr ** 2 + (SYSTEMATIC_ERR_FRAC * y) ** 2
    ll = -0.5 * np.sum((y - model_y) ** 2 / sigma2 + np.log(2.0 * np.pi * sigma2))

    # limites superiores: probabilidade de o fluxo ficar abaixo do limite
    if len(x_ul) > 0:
        ll += np.sum(norm.logcdf((y_ul - model_ul) / (UL_SIGMA_FRAC * y_ul)))
    return ll


def log_prob(theta, x, y, yerr, x_ul, y_ul):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta, x, y, yerr, x_ul, y_ul)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


def neg_log_prob(theta, *args):
    lp = log_prob(theta, *args)
    return 1e30 if not np.isfinite(lp) else -lp


# programa principal
if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(42)   # semente fixa para o MCMC

    print("Parâmetros fixos do sistema:")
    print(f"  Separação orbital     = {SEPARATION_CM:.3e} cm ({SEPARATION_CM / AU_CM:.3f} AU)")
    print(f"  T_star                = {T_STAR_K:.0f} K")
    print(f"  U_rad na região       = {U_RAD:.3e} erg/cm3 (log10 = {np.log10(U_RAD):.2f})")
    print(f"  U_B equivalente (B)   = {np.sqrt(8 * np.pi * U_RAD):.1f} G")
    print(f"  Tempo dinâmico        = {T_DYN_S:.3e} s (informativo; não usado no GAMERA)")
    if USE_EMAX_PRIOR:
        print(f"  Prior E_cut <= E_max(B): beta = {BETA_SHOCK}, eta = {ETA_ACC} "
              f"(E_max = {float(e_max_tev(0.0)):.1f} TeV para B = 1 G)")

    # dados
    (x, y, yerr), (x_ul, y_ul) = load_sed_builder_csv(
        DATA_PATH, emin_TeV=GAMMA_EMIN_TEV, emax_TeV=GAMMA_EMAX_TEV,
        max_dist_arcsec=MAX_ANG_DIST_ARCSEC
    )
    if not USE_UPPER_LIMITS:
        x_ul, y_ul = np.array([]), np.array([])

    ndim = len(PARAM_NAMES)
    print(f"{len(x)} detecções e {len(x_ul)} upper limits entre "
          f"{GAMMA_EMIN_TEV:.1e} e {GAMMA_EMAX_TEV:.1e} TeV")

    if len(x) == 0:
        print("ERRO: nenhuma detecção na janela de energia escolhida.")
        sys.exit(1)
    for e_, f_, s_ in zip(x, y, yerr):
        print(f"  detecção   E = {e_ * 1e3:9.4g} GeV   E2dN/dE = {f_:.3e} +- {s_:.2e}")
    for e_, f_ in zip(x_ul, y_ul):
        print(f"  UL         E = {e_ * 1e3:9.4g} GeV   E2dN/dE < {f_:.3e}")
    if len(x) <= ndim:
        print(f"AVISO: {len(x)} detecções para {ndim} parâmetros livres (sem graus de "
              "liberdade). A posterior será dominada pelo prior e pelos upper limits.")

    data_args = (x, y, yerr, x_ul, y_ul)

    # máximo da posterior (Nelder-Mead na mesma função do MCMC)
    print("Procurando o máximo da posterior (Nelder-Mead)...")
    res = opt.minimize(
        neg_log_prob, P0_INIT, args=data_args, method="Nelder-Mead",
        bounds=list(zip(LOWER_BOUNDS, UPPER_BOUNDS)),
        options={"maxiter": 1500, "xatol": 1e-3, "fatol": 1e-3}
    )
    best = res.x
    print(f"  Convergiu: {res.success} ({res.message})")
    for name, val in zip(PARAM_NAMES, best):
        print(f"  {name:12s} = {val:.3f}")

    # MCMC (emcee)
    print("Iniciando o MCMC com emcee...")

    nwalkers = 32
    burn_in_steps = 200
    chain_steps = 5000    # >= 50x o tempo de autocorrelação

    # walkers começam numa bola em torno do máximo, larga o bastante para não
    # colapsarem se o máximo estiver perto da borda do prior
    span = np.array(UPPER_BOUNDS) - np.array(LOWER_BOUNDS)
    pos = best + 0.02 * span * np.random.randn(nwalkers, ndim)
    for i in range(ndim):
        margin = 1e-3 * span[i]
        pos[:, i] = np.clip(pos[:, i], LOWER_BOUNDS[i] + margin, UPPER_BOUNDS[i] - margin)
    if USE_EMAX_PRIOR:
        # posições iniciais também com E_cut <= E_max(B)
        pos[:, 3] = np.minimum(pos[:, 3], np.log10(e_max_tev(pos[:, 2])) - 1e-3)

    with Pool(processes=N_PROCESSOS, maxtasksperchild=MAX_TAREFAS_POR_PROCESSO) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_prob, pool=pool, args=data_args
        )
        state = sampler.run_mcmc(pos, burn_in_steps, progress=True)
        print("Fim da fase de burn-in.")
        sampler.reset()
        sampler.run_mcmc(state, chain_steps, progress=True)
        print("Fim do MCMC.")

    # diagnóstico
    acc = sampler.acceptance_fraction
    print(f"Fração de aceitação média: {np.mean(acc):.3f} (ideal ~0.2-0.5)")
    tau_ac = sampler.get_autocorr_time(quiet=True)
    print("Tempo de autocorrelação por parâmetro:", np.round(tau_ac, 1))
    if chain_steps < 50 * np.nanmax(tau_ac):
        print("AVISO: cadeia mais curta que 50x o tempo de autocorrelação; "
              "aumente chain_steps antes de usar os resultados.")

    flat_samples = sampler.get_chain(flat=True)
    best = flat_samples[np.argmax(sampler.get_log_prob(flat=True))]   # MAP da cadeia
    np.save(os.path.join(OUTPUT_DIR, "chain.npy"), sampler.get_chain())
    np.save(os.path.join(OUTPUT_DIR, "log_prob.npy"), sampler.get_log_prob())
    print("Formato das amostras (flat_samples):", flat_samples.shape)

    print("Resultados (mediana e intervalo de 68%):")
    for i, name in enumerate(PARAM_NAMES):
        q16, q50, q84 = np.percentile(flat_samples[:, i], [16, 50, 84])
        print(f"  {name:12s} = {q50:.3f} +{q84 - q50:.3f} -{q50 - q16:.3f}")

    # corner plot
    labels = [
        r"$\log_{10}(L_{\rm inj}/{\rm erg\,s^{-1}})$",
        r"$\alpha$",
        r"$\log_{10}(B/{\rm G})$",
        r"$\log_{10}(E_{\rm cut}/{\rm TeV})$",
    ]
    fig_corner = corner.corner(
        flat_samples, labels=labels, truths=best,
        quantiles=[0.16, 0.5, 0.84], show_titles=True
    )
    fig_corner.savefig(os.path.join(OUTPUT_DIR, "corner.png"), dpi=150)

    # SED
    all_x = np.concatenate([x, x_ul]) if len(x_ul) else x
    ene_plot = np.logspace(np.log10(all_x.min() * 0.5), np.log10(all_x.max() * 2.0), 120)

    # banda de 68% com amostras da posterior
    n_draws = min(100, len(flat_samples))
    idx = np.random.choice(len(flat_samples), n_draws, replace=False)
    with Pool(processes=N_PROCESSOS, maxtasksperchild=MAX_TAREFAS_POR_PROCESSO) as pool:
        draws = np.array(pool.starmap(model_sed, [(flat_samples[k], ene_plot) for k in idx]))
    band_lo, band_hi = np.percentile(draws, [16, 84], axis=0)

    tot_sed, syn_sed, ic_sed, intr_sed = model_components(best, ene_plot)

    def _pos(arr):
        return np.where(arr > 0, arr, np.nan)

    fig_sed = plt.figure(figsize=(8, 6))
    plt.fill_between(ene_plot, _pos(band_lo), _pos(band_hi), color="b", alpha=0.2,
                     label="Posterior (68%)")
    plt.loglog(ene_plot, _pos(tot_sed), "b-", lw=2, label="Melhor ajuste (absorvido)")
    if APPLY_GG_ABSORPTION:
        plt.loglog(ene_plot, _pos(intr_sed), "b:", lw=1.2, label="Intrínseco (sem absorção γγ)")
    plt.loglog(ene_plot, _pos(ic_sed), "g--", lw=1.5, label="Compton Inverso (IC)")
    if np.any(syn_sed > 0):
        plt.loglog(ene_plot, _pos(syn_sed), "m:", lw=1.5, label="Síncrotron")

    plt.errorbar(x, y, yerr=yerr, fmt="ro", markersize=5, label="Detecções")
    if len(x_ul):
        plt.errorbar(x_ul, y_ul, yerr=0.3 * y_ul, uplims=True, fmt="kv",
                     markersize=5, alpha=0.7, label="Upper limits")

    all_y = np.concatenate([y, y_ul]) if len(y_ul) else y
    plt.xlabel("Energy [TeV]")
    plt.ylabel(r"$E^2 dN/dE$ [erg/cm$^2$/s]")
    plt.title("Cygnus X-1 - Ajuste SED em Altas Energias (GAMERA)")
    plt.ylim(bottom=max(all_y.min() * 1e-2, 1e-16), top=all_y.max() * 1e2)
    plt.legend(fontsize=8)
    plt.grid(True, which="both", ls="--", alpha=0.3)
    fig_sed.savefig(os.path.join(OUTPUT_DIR, "sed.png"), dpi=150)

    print(f"Figuras e cadeias salvas em '{OUTPUT_DIR}/'.")
    plt.show()