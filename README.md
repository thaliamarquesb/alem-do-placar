# Além do Placar

Projeto de Mineração de Dados sobre partidas do Clube de Regatas do Flamengo no Campeonato Brasileiro Série A.

## Fonte dos dados
Dataset de Adão Duque: https://github.com/adaoduque/Brasileirao_Dataset
Arquivos CSV publicados no repositório (histórico 2003–2023, conforme a versão consultada).

## Como executar no VS Code (Windows)
1. Abra esta pasta no VS Code.
2. No terminal, crie e ative um ambiente virtual:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Instale as bibliotecas:
   ```powershell
   pip install -r requirements.txt
   ```
4. Execute:
   ```powershell
   python main.py
   ```

O programa baixa os CSVs diretamente da fonte caso não estejam em `dados/originais/`, preserva os arquivos brutos, filtra as partidas do Flamengo entre 2012 e 2023, combina as estatísticas dos dois clubes, gera tabelas, gráficos e compara modelos de classificação.

## Atenção metodológica
As estatísticas de posse, chutes, passes etc. são coletadas durante/depois da partida. Portanto, o modelo deste projeto faz **classificação retrospectiva do resultado com estatísticas da partida**, e não previsão pré-jogo. Essa distinção deve aparecer no artigo.

O conjunto de teste utiliza temporadas posteriores às temporadas de treinamento, respeitando a ordem cronológica das partidas. Foram mantidas as 456 partidas selecionadas. As três variáveis relacionadas à precisão de passes foram excluídas dos modelos devido à quantidade elevada de valores ausentes, evitando a perda de partidas na análise.

## Saídas
- `dados/processados/flamengo_2012_2023.csv`: base final por partida.
- `resultados/relatorio_inspecao.txt`: auditoria e qualidade dos dados.
- `resultados/metricas_modelos.csv`: métricas dos modelos.
- `resultados/matriz_confusao_*.csv`: matrizes de confusão.
- `graficos/*.png`: gráficos exploratórios e avaliação.
- `resultados/importancia_variaveis.csv`: importância das variáveis da Random Forest.

Os resultados devem ser gerados executando o código. Não copie números de exemplo nem invente resultados no artigo.
