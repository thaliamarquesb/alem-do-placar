from pathlib import Path
import urllib.request
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dados" / "originais"
PROC = ROOT / "dados" / "processados"
PLOTS = ROOT / "graficos"
OUT = ROOT / "resultados"

URLS = {
    "partidas": "https://raw.githubusercontent.com/adaoduque/Brasileirao_Dataset/master/campeonato-brasileiro-full.csv",
    "estatisticas": "https://raw.githubusercontent.com/adaoduque/Brasileirao_Dataset/master/campeonato-brasileiro-estatisticas-full.csv",
    "gols": "https://raw.githubusercontent.com/adaoduque/Brasileirao_Dataset/master/campeonato-brasileiro-gols.csv",
    "cartoes": "https://raw.githubusercontent.com/adaoduque/Brasileirao_Dataset/master/campeonato-brasileiro-cartoes.csv",
}
FLAMENGO = "Flamengo"
ANO_INICIAL, ANO_FINAL = 2012, 2023
CLASSES = ["Derrota", "Empate", "Vitória"]

def preparar_pastas():
    for p in [RAW, PROC, PLOTS, OUT]:
        p.mkdir(parents=True, exist_ok=True)

def baixar_se_necessario():
    nomes = {
        "partidas": "campeonato-brasileiro-full.csv",
        "estatisticas": "campeonato-brasileiro-estatisticas-full.csv",
        "gols": "campeonato-brasileiro-gols.csv",
        "cartoes": "campeonato-brasileiro-cartoes.csv",
    }
    for chave, nome in nomes.items():
        destino = RAW / nome
        if not destino.exists():
            print(f"Baixando {nome}...")
            try:
                urllib.request.urlretrieve(URLS[chave], destino)
            except Exception as exc:
                raise RuntimeError(
                    f"Não foi possível baixar {nome}. Verifique a internet ou baixe "
                    f"manualmente de https://github.com/adaoduque/Brasileirao_Dataset "
                    f"e coloque o arquivo em {RAW}"
                ) from exc

def ler_csv(nome):
    caminho = RAW / nome
    # O dataset original usa separador ;. A tentativa automática evita depender disso.
    for sep in [";", ","]:
        try:
            df = pd.read_csv(caminho, sep=sep, encoding="latin1")
            if len(df.columns) > 1:
                return df
        except Exception:
            pass
    raise ValueError(f"Não foi possível interpretar o arquivo {nome}")

def normalizar_colunas(df):
    df.columns = [str(c).strip().replace("\\ufeff", "") for c in df.columns]
    return df

def localizar_coluna(df, alternativas):
    mapa = {c.lower().strip(): c for c in df.columns}
    for a in alternativas:
        if a.lower() in mapa:
            return mapa[a.lower()]
    raise KeyError(f"Coluna não encontrada. Procuradas: {alternativas}. Disponíveis: {list(df.columns)}")

def criar_base():
    partidas = normalizar_colunas(ler_csv("campeonato-brasileiro-full.csv"))
    stats = normalizar_colunas(ler_csv("campeonato-brasileiro-estatisticas-full.csv"))

    c_id = localizar_coluna(partidas, ["ID", "id"])
    c_data = localizar_coluna(partidas, ["Data", "data"])
    c_home = localizar_coluna(partidas, ["Mandante"])
    c_away = localizar_coluna(partidas, ["Visitante"])
    c_hg = localizar_coluna(partidas, ["Mandante Placar", "mandante_Placar"])
    c_ag = localizar_coluna(partidas, ["Visitante Placar", "visitante_Placar"])

    partidas[c_data] = pd.to_datetime(partidas[c_data], dayfirst=True, errors="coerce")
    partidas = partidas.dropna(subset=[c_data]).copy()
    partidas["temporada"] = partidas[c_data].dt.year
    partidas = partidas[partidas["temporada"].between(ANO_INICIAL, ANO_FINAL)].copy()
    partidas = partidas[(partidas[c_home] == FLAMENGO) | (partidas[c_away] == FLAMENGO)].copy()

    partidas[c_hg] = pd.to_numeric(partidas[c_hg], errors="coerce")
    partidas[c_ag] = pd.to_numeric(partidas[c_ag], errors="coerce")
    partidas = partidas.dropna(subset=[c_hg, c_ag]).copy()

    # Define o resultado sempre do ponto de vista do Flamengo.
    partidas["resultado"] = np.select(
        [
            ((partidas[c_home] == FLAMENGO) & (partidas[c_hg] > partidas[c_ag])) |
            ((partidas[c_away] == FLAMENGO) & (partidas[c_ag] > partidas[c_hg])),
            partidas[c_hg] == partidas[c_ag]
        ],
        ["Vitória", "Empate"],
        default="Derrota"
    )
    partidas["mando"] = np.where(partidas[c_home] == FLAMENGO, "Casa", "Fora")
    partidas["adversario"] = np.where(partidas[c_home] == FLAMENGO, partidas[c_away], partidas[c_home])
    partidas["gols_flamengo"] = np.where(partidas[c_home] == FLAMENGO, partidas[c_hg], partidas[c_ag])
    partidas["gols_adversario"] = np.where(partidas[c_home] == FLAMENGO, partidas[c_ag], partidas[c_hg])

    s_id = localizar_coluna(stats, ["partida_ID", "ID", "id"])
    s_clube = localizar_coluna(stats, ["Clube"])
    stats[s_id] = stats[s_id].astype(str).str.strip()
    partidas[c_id] = partidas[c_id].astype(str).str.strip()

    # Seleciona colunas estatísticas disponíveis na versão do CSV.
    candidatos = {
        "Chutes": ["Chutes"],
        "Chutes a gol": ["Chutes a gol"],
        "Posse de bola": ["Posse de bola"],
        "Passes": ["Passes"],
        "Precisao passes": ["precisao_passes", "Precisão de passes", "Precisao de passes"],
        "Faltas": ["Faltas"],
        "Cartoes amarelos": ["cartao_amarelo", "Cartao amarelo"],
        "Cartoes vermelhos": ["cartao_vermelho", "Cartao vermelho"],
        "Impedimentos": ["Impedimentos"],
        "Escanteios": ["Escanteios"],
    }
    encontrados = {}
    for nome, opcoes in candidatos.items():
        for opcao in opcoes:
            try:
                encontrados[nome] = localizar_coluna(stats, [opcao])
                break
            except KeyError:
                continue

    stats[s_clube] = stats[s_clube].astype(str).str.strip()
    stats["lado"] = np.where(stats[s_clube] == FLAMENGO, "flamengo", "adversario")
    stats = stats[stats[s_id].isin(partidas[c_id])].copy()

    for nome, coluna in encontrados.items():
        stats[coluna] = pd.to_numeric(
            stats[coluna].astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False),
            errors="coerce"
        )

    # Apenas as duas equipes da partida: pivot por ID e clube.
    stats_f = stats[stats[s_clube] == FLAMENGO].copy()
    stats_a = stats[stats[s_clube] != FLAMENGO].copy()
    cols = list(encontrados.values())
    flam = stats_f[[s_id] + cols].drop_duplicates(subset=[s_id]).copy()
    adv = stats_a[[s_id] + cols].drop_duplicates(subset=[s_id]).copy()
    flam = flam.rename(columns={c: f"flamengo_{n.lower().replace(' ', '_')}" for n, c in encontrados.items()})
    adv = adv.rename(columns={c: f"adversario_{n.lower().replace(' ', '_')}" for n, c in encontrados.items()})

    base = partidas.merge(flam, left_on=c_id, right_on=s_id, how="left")
    base = base.merge(adv, left_on=c_id, right_on=s_id, how="left", suffixes=("", "_adv"))
    # Remove colunas técnicas de junção.
    base = base.drop(columns=[c for c in [s_id, f"{s_id}_adv"] if c in base.columns], errors="ignore")

    # Diferenças estatísticas: valor do Flamengo menos valor do adversário.
    for nome in encontrados:
        sufixo = nome.lower().replace(" ", "_")
        fcol, acol = f"flamengo_{sufixo}", f"adversario_{sufixo}"
        if fcol in base.columns and acol in base.columns:
            base[f"diferenca_{sufixo}"] = base[fcol] - base[acol]

    base = base.sort_values(c_data).reset_index(drop=True)
    base.to_csv(PROC / "flamengo_2012_2023.csv", index=False, encoding="utf-8-sig")
    return base, c_data, encontrados


def salvar_inspecao(base, encontrados):
    linhas = []
    linhas.append("INSPEÇÃO DA BASE — ALÉM DO PLACAR")
    linhas.append(f"Partidas do Flamengo entre {ANO_INICIAL} e {ANO_FINAL}: {len(base)}")
    linhas.append(f"Colunas disponíveis: {len(base.columns)}")

    linhas.append("\nDistribuição dos resultados:")
    linhas.append(base["resultado"].value_counts(dropna=False).to_string())

    linhas.append("\nValores ausentes por coluna:")
    linhas.append(base.isna().sum().to_string())

    linhas.append("\nVariáveis estatísticas identificadas:")
    linhas.extend(encontrados.keys())

    # Estatísticas descritivas das variáveis numéricas
    colunas_numericas = [
    coluna for coluna in base.columns
    if coluna.startswith(("flamengo_", "adversario_", "diferenca_"))
]

    linhas.append("\nEstatísticas descritivas:")
    linhas.append(
        base[colunas_numericas].describe().round(2).to_string()
    )

    (OUT / "relatorio_inspecao.txt").write_text(
        "\n".join(linhas),
        encoding="utf-8"
    )


def gerar_graficos(base):
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    ordem = [c for c in CLASSES if c in base["resultado"].unique()]
    sns.countplot(data=base, x="resultado", order=ordem)
    plt.title("Resultados do Flamengo — 2012 a 2023")
    plt.xlabel("Resultado")
    plt.ylabel("Quantidade de partidas")
    plt.tight_layout()
    plt.savefig(PLOTS / "01_distribuicao_resultados.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=base, x="temporada", hue="resultado")
    plt.title("Resultados por ano-calendário")
    plt.xlabel("Ano-calendário")
    plt.ylabel("Quantidade de partidas")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(PLOTS / "02_resultados_por_temporada.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.countplot(data=base, x="mando", hue="resultado")
    plt.title("Resultados por mando de campo")
    plt.xlabel("Mando")
    plt.ylabel("Quantidade de partidas")
    plt.tight_layout()
    plt.savefig(PLOTS / "03_resultados_por_mando.png", dpi=160)
    plt.close()

    vars_plot = [c for c in base.columns if c.startswith("diferenca_")]
    if vars_plot:
        corr = base[vars_plot + ["gols_flamengo", "gols_adversario"]].corr(numeric_only=True)
        plt.figure(figsize=(12, 9))
        sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
        plt.title("Correlação entre diferenças estatísticas e gols")
        plt.tight_layout()
        plt.savefig(PLOTS / "04_matriz_correlacao.png", dpi=160)
        plt.close()

            # Histograma da distribuição de chutes do Flamengo.
    plt.figure(figsize=(8, 5))
    sns.histplot(data=base, x="flamengo_chutes", bins=15, kde=True)
    plt.title("Distribuição da quantidade de chutes do Flamengo")
    plt.xlabel("Quantidade de chutes")
    plt.ylabel("Frequência")
    plt.tight_layout()
    plt.savefig(PLOTS / "07_histograma_chutes.png", dpi=160)
    plt.close()

    # Gráfico de dispersão entre chutes e gols do Flamengo.
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=base,
        x="flamengo_chutes",
        y="gols_flamengo",
        hue="resultado",
        alpha=0.7
    )
    plt.title("Relação entre chutes e gols do Flamengo")
    plt.xlabel("Quantidade de chutes")
    plt.ylabel("Gols marcados")
    plt.tight_layout()
    plt.savefig(PLOTS / "08_dispersao_chutes_gols.png", dpi=160)
    plt.close()

    # Boxplots de variáveis de diferença por resultado.
    selecionadas = [c for c in ["diferenca_chutes", "diferenca_chutes_a_gol",
                                 "diferenca_posse_de_bola", "diferenca_escanteios"]
                    if c in base.columns]
    if selecionadas:
        for i, col in enumerate(selecionadas, start=5):
            plt.figure(figsize=(8, 5))
            sns.boxplot(data=base, x="resultado", y=col, order=CLASSES)
            plt.title(f"{col.replace('_', ' ').title()} por resultado")
            plt.xlabel("Resultado")
            plt.ylabel("Diferença (Flamengo - adversário)")
            plt.tight_layout()
            plt.savefig(PLOTS / f"{i:02d}_boxplot_{col}.png", dpi=160)
            plt.close()


    # Figura 7 — Histograma da quantidade de chutes do Flamengo.
    if "flamengo_chutes" in base.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=base, x="flamengo_chutes", bins=15, kde=True)
        plt.title("Distribuição da quantidade de chutes do Flamengo")
        plt.xlabel("Quantidade de chutes")
        plt.ylabel("Frequência")
        plt.tight_layout()
        plt.savefig(PLOTS / "07_histograma_chutes_flamengo.png", dpi=160)
        plt.close()

    # Figura 8 — Relação entre chutes e gols do Flamengo.
    if {"flamengo_chutes", "gols_flamengo"}.issubset(base.columns):
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=base, x="flamengo_chutes", y="gols_flamengo")
        plt.title("Relação entre chutes e gols do Flamengo")
        plt.xlabel("Quantidade de chutes")
        plt.ylabel("Gols marcados")
        plt.tight_layout()
        plt.savefig(PLOTS / "08_relacao_chutes_gols.png", dpi=160)
        plt.close()

def treinar_modelos(base):
    # Exclui variáveis que revelam diretamente o placar/resultado e identificadores.
    proibidas = {
        "resultado", "gols_flamengo", "gols_adversario", "temporada",
        "ID", "id", "partida_ID", "Data", "data", "Vencedor",
        "Mandante Placar", "Visitante Placar", "Mandante", "Visitante",
        "adversario", "Arena", "Horário", "Dia",
        "flamengo_precisao_passes",
        "adversario_precisao_passes",
        "diferenca_precisao_passes"
    }

    # Preditores: mando + estatísticas dos dois clubes e diferenças.
    features = []
    for c in base.columns:
        if c in proibidas:
            continue
        if c.startswith("flamengo_") or c.startswith("adversario_") or c.startswith("diferenca_") or c == "mando":
            if pd.api.types.is_numeric_dtype(base[c]) or c == "mando":
                features.append(c)

    dados = base[["temporada", "resultado"] + features].copy()
    # Para evitar que partidas sem qualquer estatística entrem sem informação.
    dados = dados.dropna(subset=features, how="all")
    dados = dados.sort_values("temporada")
    anos = sorted(dados["temporada"].dropna().unique())
    if len(anos) < 4:
        raise ValueError("Poucos anos-calendário com dados para realizar uma divisão temporal confiável.")

    # Últimos três anos-calendário como teste; anteriores como treino.
    anos_teste = anos[-3:]
    treino = dados[~dados["temporada"].isin(anos_teste)].copy()
    teste = dados[dados["temporada"].isin(anos_teste)].copy()

    X_train, y_train = treino[features], treino["resultado"]

    # Validação temporal: cada etapa valida em um ano-calendário posterior.
    divisoes_temporais = []
    temporadas_treino = sorted(treino["temporada"].unique())

    for ano_validacao in temporadas_treino[5:]:
        indices_treino = np.flatnonzero(
            treino["temporada"].to_numpy() < ano_validacao
        )
        indices_validacao = np.flatnonzero(
            treino["temporada"].to_numpy() == ano_validacao
        )

        divisoes_temporais.append(
            (indices_treino, indices_validacao)
        )

    X_test, y_test = teste[features], teste["resultado"]

    # Codifica mando e mantém valores ausentes imputados pela mediana.
    X_train = pd.get_dummies(X_train, columns=["mando"], dtype=int)
    X_test = pd.get_dummies(X_test, columns=["mando"], dtype=int)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    # Remove colunas totalmente ausentes no treino.
    validas = X_train.columns[X_train.notna().any()]
    X_train, X_test = X_train[validas], X_test[validas]

    modelos = {
        "Arvore_Decisao": (
            DecisionTreeClassifier(random_state=42, class_weight="balanced"),
            {"modelo__max_depth": [2, 3, 4, 5, None],
             "modelo__min_samples_split": [2, 5, 10],
             "modelo__min_samples_leaf": [1, 2, 4],
             "modelo__criterion": ["gini", "entropy"]}
        ),
                "Random_Forest": (
            RandomForestClassifier(random_state=42, class_weight="balanced"),
            {"modelo__n_estimators": [100, 200],
             "modelo__max_depth": [3, 5, 8],
             "modelo__min_samples_split": [2, 5],
             "modelo__min_samples_leaf": [1, 2]}
        )
    }

    # Imputação é ajustada somente com dados de treino.
    resultados = []
    melhor_rf = None
    for nome, (estimador, grade) in modelos.items():
        pipe = Pipeline([
            ("imputador", SimpleImputer(strategy="median")),
            ("modelo", estimador)
        ])

        busca = GridSearchCV(
            pipe, grade, scoring="f1_macro",
            cv=divisoes_temporais, n_jobs=-1
        )
        busca.fit(X_train, y_train)
        pred = busca.predict(X_test)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, pred, labels=CLASSES, average="macro", zero_division=0
        )
        resultados.append({
            "modelo": nome,
            "acuracia": accuracy_score(y_test, pred),
            "precisao_macro": p,
            "recall_macro": r,
            "f1_macro": f1,
            "melhores_hiperparametros": str(busca.best_params_),
            "temporadas_teste": ", ".join(map(str, anos_teste)),
            "n_treino": len(X_train),
            "n_teste": len(X_test)
        })
        cm = confusion_matrix(y_test, pred, labels=CLASSES)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
            OUT / f"matriz_confusao_{nome}.csv", encoding="utf-8-sig"
        )
        (OUT / f"classificacao_{nome}.txt").write_text(
            classification_report(y_test, pred, labels=CLASSES, zero_division=0),
            encoding="utf-8"
        )
        if nome == "Random_Forest":
            melhor_rf = busca.best_estimator_
            if hasattr(melhor_rf.named_steps["modelo"], "feature_importances_"):
                imp = pd.DataFrame({
                    "variavel": validas,
                    "importancia": melhor_rf.named_steps["modelo"].feature_importances_
                }).sort_values("importancia", ascending=False)
                imp.to_csv(OUT / "importancia_variaveis.csv", index=False, encoding="utf-8-sig")

    # Referência simples: classe mais frequente no treino.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    pred_dummy = dummy.predict(X_test)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, pred_dummy, labels=CLASSES, average="macro", zero_division=0
    )
    resultados.append({
        "modelo": "Baseline_Maioria",
        "acuracia": accuracy_score(y_test, pred_dummy),
        "precisao_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "melhores_hiperparametros": "strategy=most_frequent",
        "temporadas_teste": ", ".join(map(str, anos_teste)),
        "n_treino": len(X_train),
        "n_teste": len(X_test)
    })
    pd.DataFrame(resultados).to_csv(OUT / "metricas_modelos.csv", index=False, encoding="utf-8-sig")

def executar_pipeline():
    preparar_pastas()
    print("\\n=== ALÉM DO PLACAR: PIPELINE DE MINERAÇÃO DE DADOS ===")
    baixar_se_necessario()
    base, _, encontrados = criar_base()
    salvar_inspecao(base, encontrados)
    gerar_graficos(base)
    treinar_modelos(base)
    print("\\nPipeline concluído.")
    print(f"Partidas selecionadas: {len(base)}")
    print(f"Estatísticas encontradas: {', '.join(encontrados.keys())}")
    print(f"Base processada: {PROC / 'flamengo_2012_2023.csv'}")
    print(f"Gráficos: {PLOTS}")
    print(f"Resultados: {OUT}")
    print("\\nAbra resultados/relatorio_inspecao.txt e resultados/metricas_modelos.csv.")
