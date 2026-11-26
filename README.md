# Ferramenta_microquasares

Código desenvolvido no TCC de Engenharia Física (EEL-USP), sob orientação do Prof. Dr. Fernando Catalani.

A ferramenta ajusta o espectro em raios gama (SED) de microquasares nos cenários leptônico e hadrônico (pp). O espectro é calculado com o GAMERA e os parâmetros são inferidos por MCMC (emcee). Os dois cenários são comparados pelo AIC.

Foi aplicada a Cygnus X-1 e GRS 1915+105. Também pode ser usada para outros microquasares de física semelhante: basta trocar o arquivo de dados e as constantes da fonte no início do script (distância, massas, período orbital, temperatura e raio da estrela, campos de fótons alvo).

Requisitos:

Python 3, GAMERA (módulo gappa), numpy, scipy, matplotlib, emcee e corner.

Uso:

Rode de dentro da pasta codes/ de cada fonte, primeiro o ajuste leptônico e depois o hadrônico (o hadrônico usa o resultado do leptônico para calcular o ΔAIC).

Os resultados (cadeias, corner e SED) ficam em results/.

Replot

As figuras geradas pelos scripts de ajuste marcam o ponto do Nelder-Mead, que serve apenas para iniciar os walkers. Os scripts replot_* leem as cadeias já salvas e refazem o corner e a SED marcando a amostra MAP (a de maior probabilidade posterior da cadeia), sem rodar o MCMC de novo.

Use o replot sempre depois de um ajuste para obter as figuras finais: o MAP é o ponto consistente com o AIC, e o Nelder-Mead pode ter parado num mínimo local. Ele também serve para mudar só a aparência de uma figura sem repetir o ajuste.
