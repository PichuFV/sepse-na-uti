# Como chegamos aos resultados

Este guia acompanha a [apresentação](https://pichufv.github.io/sepse-na-uti/) e o [roteiro](https://pichufv.github.io/sepse-na-uti/roteiro.html) de Introdução à Mineração de Dados. Os relatórios permitem conferir os resultados; os scripts mostram como foram calculados.

## Duas perguntas, duas unidades de análise

- **Descobrir padrões em pacientes:** medianas das primeiras 24 h de **23.216 registros**, sem rótulo positivo nesse dia e com acompanhamento posterior. PCA, K-means e regras relacionam esses resumos ao rótulo observado depois.
- **Classificar horas:** **1.299.870 horas** de **39.910 registros elegíveis**. O alvo vale 1 se a primeira transição do rótulo de 0 para 1 ocorrer nas próximas seis horas; vale 0 quando as seis horas seguintes estão observadas e permanecem negativas. Os atributos usam apenas o presente e o passado.

A divisão reserva 70% dos registros para descoberta e 30% para confirmação, mantendo juntas as horas de cada registro. Na classificação, parte da descoberta é reservada para escolher os limiares. A confirmação contém **388.644 horas**, sendo **4.420 positivas**. Confira os [critérios por hora](reports/classification/data_summary.json), o [fluxo por paciente](reports/cohorts/primary_cohort_flow.csv) e o [protocolo dos modelos](reports/classification/model_protocol.json).

**O rótulo é antecipado:** quando sua transição é observada, ele começa seis horas antes do início definido pelo protocolo do desafio. Uma transição na hora 30 torna positivas as horas de previsão 24–29; o início pelo protocolo seria a hora 36.

## De onde vem cada resultado

Os valores abaixo são arredondados para leitura. Os arquivos CSV e JSON conservam a precisão usada nos cálculos.

| Resultado | Como foi produzido | Onde conferir |
|---|---|---|
| **Dois perfis fisiológicos.** Das 16 variáveis selecionadas, 10 componentes da PCA preservaram 83,59% da variância. K-means formou dois grupos sem usar o desfecho. Na confirmação, as proporções com rótulo positivo posterior foram 110/3.038 = **3,62%** e 236/3.927 = **6,01%**. As medianas observadas de hemoglobina foram 12,3 e 9,6 g/dL. | [prepare_data.py](scripts/prepare_data.py) seleciona variáveis e ajusta a preparação na descoberta; [fit_models.py](scripts/fit_models.py) ajusta PCA, compara k = 2…6 e descreve os grupos. | [Resumo e escolha de k](reports/models/summary.json), [composição dos grupos](reports/models/cluster_descriptions.csv), [medidas por grupo](reports/models/cluster_profiles.csv). |
| **Uma associação com a medição de exames.** Entre os registros com EtCO₂ e SaO₂ medidos no primeiro dia, 56/364 = **15,4%** tiveram rótulo positivo posterior. No conjunto, foram 346/6.965 = **4,97%**. A razão é o lift: aproximadamente **3,10**. Todos os 364 registros dessa regra vieram do hospital B. | [mine_rules.py](scripts/mine_rules.py) procura regras na descoberta e congela a seleção antes da confirmação. As regras sobre presença de medições são separadas das regras sobre valores fisiológicos. | [Regras na confirmação](reports/rules/confirmation.csv), [resultados por hospital](reports/rules/source_estimates.csv), [resumo da busca](reports/rules/summary.json). |
| **O padrão respiratório apareceu mais nos casos.** Três blocos consecutivos de 3 h, com mediana respiratória acima do limite aprendido na descoberta (aproximadamente 19,6 respirações/min), ocorreram em 180/517 casos (**34,8%**) e 125/517 controles (**24,2%**): diferença de **10,6 pontos percentuais**. | [mine_temporal.py](scripts/mine_temporal.py) encontra sequências na descoberta; [extension_matching.py](scripts/extension_matching.py) refaz 30 vezes a escolha dos controles. São comparados registros do mesmo hospital e na mesma hora de UTI, usando as 12 h anteriores à referência. | [Padrões selecionados](reports/temporal/selected_patterns_12h_observed.csv), [resultado dos pareamentos](reports/extensions/matching/results.json). |
| **Os três classificadores superaram a referência constante.** A AP foi **0,0268** para a árvore, **0,0375** para Random Forest e **0,0416** para XGBoost, contra **0,0114** da referência. | [classification_data.py](scripts/classification_data.py) constrói as horas elegíveis; [classification_models.py](scripts/classification_models.py) treina os três modelos nas mesmas 250 mil horas amostradas e avalia os pacientes reservados. | [Métricas completas](reports/classification/metrics.json), [configurações e divisão interna](reports/classification/model_protocol.json). |
| **O histórico de medição também foi informativo.** Com treino e confirmação locais, atributos sobre disponibilidade e tempo desde as medições deram AP maior que os valores fisiológicos: **0,0402 contra 0,0303 em A** e **0,0306 contra 0,0208 em B**. | [extension_transfer.py](scripts/extension_transfer.py) compara três conjuntos de atributos com XGBoost, usando 100 mil horas de treino por hospital e as mesmas horas de avaliação em cada comparação. Também avalia a transferência entre hospitais. | [Resumo numérico](reports/extensions/transfer/summary.json), [relatório da comparação](reports/extensions/transfer/report.md). |
| **O tempo desde o primeiro registro melhorou a AP agregada.** Nas mesmas horas de confirmação, a AP passou de **0,0416 para 0,0524**, aumento relativo de aproximadamente **26%**. Dentro das faixas de tempo, os ganhos foram pequenos e incertos. | [extension_simple_baselines.py](scripts/extension_simple_baselines.py) calcula referências simples; [extension_clock.py](scripts/extension_clock.py) acrescenta faixas de tempo registrado ao XGBoost e separa os resultados por faixa. | [Resultados completos e por faixa](reports/extensions/clock/fixed_results.json), [relatório do experimento](reports/extensions/clock/report.md). |
| **Acrescentar o padrão e tendências quase não mudou a AP.** Em três divisões da descoberta por paciente, a AP passou de **0,03722 para 0,03726**. A diferença foi +0,00004, com intervalo de 95% de −0,00117 a +0,00116. | [extension_temporal_features.py](scripts/extension_temporal_features.py) calcula atributos passados; [extension_temporal.py](scripts/extension_temporal.py) compara previsões fora da amostra de treino de cada divisão, ajustando limites e preparação apenas dentro do treino. | [Resultados fora da amostra](reports/extensions/temporal/oof_results.json), [relatório e limitações](reports/extensions/temporal/report.md). |

**Como ler as medidas.** A precisão média, ou **AP**, resume a capacidade de colocar horas positivas no topo da ordenação; não é a porcentagem de acertos. Dar a mesma pontuação a todas as horas produz AP igual à proporção de horas positivas. **Lift** compara uma proporção dentro de uma regra com a proporção do conjunto correspondente. **Pontos percentuais** são uma subtração direta de porcentagens: 34,8% − 24,2% = 10,6 pontos. O ganho de aproximadamente 26% da AP é uma mudança relativa, calculada como `(AP com tempo / AP original − 1) × 100` usando os valores completos.

## Reproduzir com os dados originais

Não é preciso Python para ler os resultados. Para recalculá-los, obtenha os conjuntos A e B na [página do PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), seguindo os termos da fonte. Dados de pacientes, matrizes, divisões individuais, pares e modelos treinados não são distribuídos aqui.

Extraia os arquivos `.psv` nesta estrutura, sem criar um nível de pasta adicional:

```text
sepse-na-uti/
  data/
    training_setA/   # 20.336 arquivos .psv
    training_setB/   # 20.000 arquivos .psv
  scripts/
  reports/
```

Execute na raiz do repositório. O ambiente original usou Python 3.13.7 e as versões fixadas em [requirements.txt](requirements.txt) e [requirements-classification.txt](requirements-classification.txt):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-classification.txt
```

O [executor científico](scripts/run_science.py) usa `data/` e grava novos resultados em `derived/reproduction/`, sem substituir os relatórios publicados.

### Executar a sequência completa

```powershell
python scripts/run_science.py --check
python scripts/run_science.py --stage all
```

`--check` só verifica ambiente, sintaxe e estrutura das entradas; não executa a análise nem valida seus resultados numéricos. `--stage all` executa as análises e seus verificadores. Use `--list` para consultar os comandos de cada etapa sem executá-los.

Para outros diretórios, use `--data-dir CAMINHO_DOS_DADOS` e `--work-dir CAMINHO_DOS_RESULTADOS`; caminhos relativos partem da raiz do repositório. Dentro da área de trabalho, relatórios e matrizes ficam em `reports/` e `derived/`. Os resultados individuais permanecem locais.

Também é possível executar uma etapa por vez, nesta ordem:

```powershell
python scripts/run_science.py --stage primary
python scripts/run_science.py --stage secondary
python scripts/run_science.py --stage classification
python scripts/run_science.py --stage extensions
```

- **`primary`:** [auditoria](scripts/audit_data.py), preparação, PCA/K-means, regras e sequências. A preparação e a seleção dos padrões usam a descoberta.
- **`secondary`:** outras representações e coortes, incluindo observação até 48 h, com pergunta e população próprias.
- **`classification`:** horas elegíveis, três modelos e verificação. O limiar maximiza F1 na validação interna, sem reajustar o modelo depois.
- **`extensions`:** novos pareamentos, atributos temporais, hospitais, relógio e outras comparações, na ordem de suas dependências.

O tempo de execução depende do equipamento: há reamostragens e múltiplos ajustes de modelos. Sementes, configurações e assinaturas de entradas ficam nos protocolos.

### O que as verificações demonstram

A [verificação da classificação](scripts/verify_classification.py) reconstrói desfechos e recalcula métricas das previsões. As verificações de [atributos temporais](scripts/extension_temporal_verify.py) e do [relógio](scripts/extension_clock_verify.py) conferem divisões, preparação e métricas. Elas exigem os artefatos locais gerados, não apenas os JSON publicados. Verificar cálculos não equivale a validar em uma nova população.

## Limites que ajudam a interpretar

- **Grupos sobrepostos.** O K-means produziu uma divisão estável quando pacientes foram reamostrados, mas a separação foi baixa: silhueta de 0,120 na descoberta. Mudar a padronização alterou bastante os grupos. [Sensibilidades da representação](reports/models/sensitivities.json).
- **Acompanhamento e fonte importam.** Na análise por paciente, “sem positivo” significa nenhum rótulo positivo no período registrado. A regra dos dois exames concentra-se em B; disponibilidade de exames pode representar práticas locais de medição, além da condição fisiológica.
- **Pareamento não é prevalência geral.** Os 517 casos e 517 controles foram escolhidos para uma comparação. Um controle ainda não tinha rótulo positivo na hora de referência, mas poderia ter depois. Os 30 novos pareamentos reutilizam a base; não são 30 hospitais ou estudos independentes.
- **Hora, paciente e transição são contagens diferentes.** Um paciente pode gerar várias horas positivas e vários alertas. Uma boa ordenação por AP não determina, sozinha, uma política de alertas nem probabilidades individuais calibradas. Os modelos usam pesos de classe.
- **Extensões exploratórias.** Elas voltam a usar pacientes de confirmação já examinados. As verificações por divisões da descoberta e os intervalos por registro ajudam a avaliar consistência, mas não constituem uma validação em uma nova população. Os intervalos condicionam-se aos modelos ajustados e não cobrem toda a busca anterior de hipóteses.
- **O “relógio” é do registro.** Ele conta horas desde a primeira linha disponível, não necessariamente desde a admissão na UTI. A proporção de horas positivas muda conforme o registro avança; o ganho agregado não implica um ganho igual dentro de cada faixa.

Os apêndices da apresentação guardam os detalhes para discussão. Para políticas de alertas, consulte o [relatório correspondente](reports/extensions/alerts/report.md): nele, limiar, espaçamento das notificações e unidade de contagem são explicitados. As interpretações completas estão nos relatórios de [descoberta de padrões](docs/results.md), [classificação](docs/classification.md) e [extensões](docs/extensions.md), em inglês. Os scripts são análises de um conjunto de dados de ensino e pesquisa; as associações e comparações reportadas não demonstram causalidade nem desempenho de um sistema implantado na assistência.
