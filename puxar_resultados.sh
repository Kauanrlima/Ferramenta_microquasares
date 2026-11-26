B=~/GAMERA/tutorials
OUT=$B/resultados_resumo.txt
export B MPLBACKEND=Agg OMP_NUM_THREADS=1

{
echo "Gerado em $(date)"
python3 - <<'PY'
import importlib
import os
import sys
import time

import numpy as np

B = os.environ["B"]
AJUSTES = [
    ("Cygnus X-1 | leptônico | d = a", "cygnus", "gama_fit_v2", "resultados_cygx1_gama_v2"),
    ("Cygnus X-1 | hadrônico | d = a", "cygnus", "hadronic_fit", "resultados_cygx1_hadronico"),
    ("Cygnus X-1 | leptônico | h = 1e13 cm", "cygnus", "gama_fit_v2_h13", "resultados_cygx1_gama_v2_h13"),
    ("Cygnus X-1 | hadrônico | h = 1e13 cm", "cygnus", "hadronic_fit_h13", "resultados_cygx1_hadronico_h13"),
    ("GRS 1915+105 | leptônico", "grs1915", "grs_lep_fit", "resultados_grs1915_leptonico"),
    ("GRS 1915+105 | hadrônico", "grs1915", "grs_had_fit", "resultados_grs1915_hadronico"),
]
TAU_E = {"cygnus": [0.0548, 0.13, 0.2, 1.0, 20.0, 31.6, 50.1, 79.4],
         "grs1915": [100.0, 300.0, 500.0, 1000.0, 2000.0]}
res = {}


def faixa(v):
    a, b, c = v
    return f"{b:.3g} (68%: {a:.3g} a {c:.3g})"


def importar(proj, nome):
    pasta = os.path.join(B, proj, "codes")
    sys.path.insert(0, pasta)
    try:
        return importlib.import_module(nome)
    finally:
        sys.path.remove(pasta)


def dados(L):
    if hasattr(L, "carregar_dados"):
        return L.carregar_dados()
    (x, y, yerr), (x_ul, y_ul) = L.load_sed_builder_csv(
        L.DATA_PATH, emin_TeV=L.GAMMA_EMIN_TEV, emax_TeV=L.GAMMA_EMAX_TEV,
        max_dist_arcsec=getattr(L, "MAX_ANG_DIST_ARCSEC", None))
    if not getattr(L, "USE_UPPER_LIMITS", True):
        x_ul, y_ul = np.array([]), np.array([])
    return x, y, yerr, x_ul, y_ul


for rotulo, proj, nome, pasta_padrao in AJUSTES:
    print(f"\n==================== {rotulo}  ({proj}/codes/{nome}.py) ====================")
    try:
        m = importar(proj, nome)
        pasta = m.OUTPUT_DIR
    except Exception as erro:
        m, pasta = None, os.path.join(B, proj, "results", pasta_padrao)
        print(f"aviso: não consegui importar {nome}.py ({erro}); só a cadeia será lida")
    arq_c, arq_l = os.path.join(pasta, "chain.npy"), os.path.join(pasta, "log_prob.npy")
    if not (os.path.isfile(arq_c) and os.path.isfile(arq_l)):
        print(f"cadeia não encontrada em {pasta} (o ajuste não rodou ou não terminou)")
        continue

    c, lp = np.load(arq_c), np.load(arq_l)
    npassos, nwalk, k = c.shape
    plano, lpf = c.reshape(-1, k), lp.reshape(-1)
    imap = int(np.argmax(lpf))
    mapa, lnl = plano[imap], float(lpf[imap])
    nomes = list(getattr(m, "PARAM_NAMES", [f"p{j}" for j in range(k)]))
    res[nome] = (2 * k - 2 * lnl, lnl, k)

    print(f"cadeia: {npassos} passos x {nwalk} walkers após o burn-in; salva em {time.ctime(os.path.getmtime(arq_c))}")
    print(f"\n{'parâmetro':14s} {'MAP':>8s} {'mediana':>8s} {'-68%':>7s} {'+68%':>7s} {'5%':>8s} {'95%':>8s}")
    for j, n in enumerate(nomes):
        q5, q16, q50, q84, q95 = np.percentile(plano[:, j], [5, 16, 50, 84, 95])
        print(f"{n:14s} {mapa[j]:8.3f} {q50:8.3f} {q50 - q16:7.3f} {q84 - q50:7.3f} {q5:8.3f} {q95:8.3f}")
    print(f"\nln L_max = {lnl:.2f}    AIC = 2k - 2 ln L_max = {2 * k - 2 * lnl:.2f}    (k = {k})")
    aceit = np.mean(np.any(np.diff(c, axis=0) != 0, axis=2))
    print(f"aceitação (estimada da cadeia) = {aceit:.3f}")
    try:
        import emcee
        tau = emcee.autocorr.integrated_time(c, quiet=True)
        print(f"tempo de autocorrelação = {np.round(tau, 1)}    passos/tau = {np.round(npassos / tau, 0)}  (critério: > 50)")
    except Exception as erro:
        print(f"autocorrelação não calculada: {erro}")
    if m is None:
        continue

    lep = len(nomes) == 4
    L = m if lep else m.g
    pot = 10 ** np.percentile(plano[:, 0], [16, 50, 84])
    ecut = 10 ** np.percentile(plano[:, -1], [16, 50, 84])
    l_edd = 1.26e38 * L.M_BH_MSUN
    print("\ngrandezas físicas (mediana e 68%):")
    print(f"  {'L_inj' if lep else 'L_p'} = {faixa(pot)} erg/s  ->  {pot[1] / l_edd:.2e} L_Edd  (L_Edd = {l_edd:.2e} erg/s)")
    print(f"  E_cut = {faixa(ecut)} TeV")
    if lep:
        b = 10 ** np.percentile(plano[:, 2], [5, 16, 50, 84, 95])
        print(f"  B = {faixa(b[1:4])} G;  5% a 95%: {b[0]:.2e} a {b[4]:.2e} G  ({b[0] * 1e6:.3g} a {b[4] * 1e6:.3g} uG)")
        print(f"  prior E_cut <= E_max(B): beta = {L.BETA_SHOCK}, eta = {L.ETA_ACC}")
    if hasattr(L, "AGE_YEARS"):
        w = pot * L.AGE_YEARS * L.YEAR_S
        print(f"  {'W_e' if lep else 'W_p'} = L x idade ({L.AGE_YEARS:.0e} anos) = {faixa(w)} erg")
    if hasattr(L, "U_RAD"):
        print(f"  região emissora a {L.EMISSION_DIST_CM:.3e} cm da estrela ({L.EMISSION_DIST_CM / L.SEPARATION_CM:.2f} a); "
              f"U_rad = {L.U_RAD:.3g} erg/cm3; tempo dinâmico = {L.T_DYN_S:.0f} s")
    if hasattr(m, "N_ALVO"):
        print(f"  vento: n = {m.N_ALVO:.3g} cm^-3; t_esc = {m.T_ESC_S:.0f} s; t_pp = {m.T_PP_S:.3g} s; "
              f"t_esc/t_pp = {m.EFICIENCIA_PP:.2e}")
    if hasattr(m, "N_GAS"):
        print(f"  gás: n = {m.N_GAS:g} cm^-3; t_pp = {m.T_PP_S / L.YEAR_S:.3g} anos; t_pp/idade = {m.T_PP_S / m.AGE_S:.0f}")
        for ref, wref in getattr(m, "W_P_LITERATURA", []):
            print(f"  literatura: {ref}: W_p ~ {wref:.2e} erg")

    try:
        x, y, yerr, x_ul, y_ul = dados(L)
        sig = np.sqrt(yerr ** 2 + (L.SYSTEMATIC_ERR_FRAC * y) ** 2)
        r = (y - m.model_sed(mapa, x)) / sig
        print(f"\nresíduos no MAP, (dado - modelo)/sigma, com sigma = erro + {L.SYSTEMATIC_ERR_FRAC:.0%} sistemático:")
        for e, rr in zip(x, r):
            print(f"  {e * 1e3:11.4g} GeV   {rr:+6.2f}")
        print(f"  chi^2 das {len(x)} detecções = {np.sum(r ** 2):.2f}  ({len(x)} pontos - {k} parâmetros = {len(x) - k} graus de liberdade)")
        if len(x_ul):
            mu = m.model_sed(mapa, x_ul)
            print("limites superiores, modelo/limite no MAP (acima de 1 = passa do limite):")
            for e, u, mm in zip(x_ul, y_ul, mu):
                print(f"  {e * 1e3:11.4g} GeV   {mm / u:6.2f}")
        print(f"ln L recalculado no MAP = {m.log_likelihood(mapa, x, y, yerr, x_ul, y_ul):.2f}  (tem que bater com ln L_max)")
    except Exception as erro:
        print(f"resíduos não calculados: {erro}")

    if lep:
        try:
            E = np.logspace(-2, 4, 300)
            t = -np.log(np.maximum(L.attenuation(E), 1e-300))
            i = int(np.argmax(t))
            print(f"\nabsorção gama-gama: tau máximo = {t[i]:.2f} em {E[i]:.3g} TeV")
            print("  " + "   ".join(f"tau({e:g} TeV) = {np.interp(np.log10(e), np.log10(E), t):.3g}" for e in TAU_E[proj]))
        except Exception as erro:
            print(f"absorção não calculada: {erro}")

print("\n==================== Comparação entre os modelos ====================")
print("Delta AIC = AIC_had - AIC_lep (negativo favorece o hadrônico; |Delta| < 2: sem preferência)")
for a, b, r in [("gama_fit_v2", "hadronic_fit", "Cygnus X-1, d = a"),
                ("gama_fit_v2_h13", "hadronic_fit_h13", "Cygnus X-1, h = 1e13 cm"),
                ("grs_lep_fit", "grs_had_fit", "GRS 1915+105")]:
    if a in res and b in res:
        print(f"  {r:24s} Delta AIC = {res[b][0] - res[a][0]:+.2f}")
    else:
        print(f"  {r:24s} falta cadeia de um dos dois ajustes")
for a, b, r in [("gama_fit_v2", "gama_fit_v2_h13", "leptônico"), ("hadronic_fit", "hadronic_fit_h13", "hadrônico")]:
    if a in res and b in res:
        print(f"  Cygnus X-1 {r}: ln L_max(h = 1e13 cm) - ln L_max(d = a) = {res[b][1] - res[a][1]:+.2f}")
PY
} 2>&1 | grep -av insane > "$OUT"

echo "Pronto: $OUT"
