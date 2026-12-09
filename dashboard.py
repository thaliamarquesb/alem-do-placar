
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.facecolor": "#101010",
    "axes.facecolor": "#202020",
    "axes.labelcolor": "white",
    "text.color": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "axes.edgecolor": "#777777",
    "grid.color": "#444444",
    "savefig.facecolor": "#101010"
})

import base64

# --------------------------------------------------
# CONFIGURAÇÃO
# --------------------------------------------------

st.set_page_config(
    page_title="Além do Placar | Flamengo",
    page_icon="⚽",
    layout="wide"
)

PASTA = Path(__file__).parent

BASE = PASTA / "dados" / "processados" / "flamengo_2012_2023.csv"
RESULTADOS = PASTA / "resultados"

# --------------------------------------------------
# ESTILO VISUAL
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101010;
    color: #ffffff;
}

[data-testid="stHeader"] {
    background-color: #101010;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #e50914;
}

div[data-testid="stMetric"] {
    background-color: #202020;
    padding: 18px;
    border-radius: 10px;
    border-left: 4px solid #e50914;
}

div[data-testid="stMetric"] label {
    color: #ffffff !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

div[data-testid="stMetricDelta"] {
    color: #ffffff !important;
}

.titulo-animado {
    animation: entrada 1.2s ease-out;
}

@keyframes entrada {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LEITURA DOS DADOS
# --------------------------------------------------

@st.cache_data
def carregar_dados():
    base = pd.read_csv(BASE, encoding="utf-8-sig")
    metricas = pd.read_csv(
        RESULTADOS / "metricas_modelos.csv",
        encoding="utf-8-sig"
    )
    importancia = pd.read_csv(
        RESULTADOS / "importancia_variaveis.csv",
        encoding="utf-8-sig"
    )
    matriz = pd.read_csv(
        RESULTADOS / "matriz_confusao_Random_Forest.csv",
        index_col=0,
        encoding="utf-8-sig"
    )
    return base, metricas, importancia, matriz


try:
    dados, metricas, importancia, matriz = carregar_dados()
except Exception as erro:
    st.error(f"Não foi possível carregar os arquivos: {erro}")
    st.stop()

# --------------------------------------------------
# FILTROS
# --------------------------------------------------

st.sidebar.title("Filtros")

temporadas = sorted(dados["temporada"].dropna().unique())

temporada_selecionada = st.sidebar.slider(
    "Período (ano-calendário)",
    min_value=int(min(temporadas)),
    max_value=int(max(temporadas)),
    value=(int(min(temporadas)), int(max(temporadas)))
)

resultados_disponiveis = sorted(dados["resultado"].dropna().unique())

resultados_selecionados = st.sidebar.multiselect(
    "Resultado das partidas",
    resultados_disponiveis,
    default=resultados_disponiveis
)

filtrado = dados[
    (dados["temporada"] >= temporada_selecionada[0]) &
    (dados["temporada"] <= temporada_selecionada[1]) &
    (dados["resultado"].isin(resultados_selecionados))
].copy()

# --------------------------------------------------
# CABEÇALHO
# --------------------------------------------------

escudo_path = PASTA / "assets" / "flamengo.svg"

with open(escudo_path, "r", encoding="utf-8") as arquivo:
    escudo = base64.b64encode(
        arquivo.read().encode("utf-8")
    ).decode("utf-8")

col_logo, col_titulo = st.columns([1, 7])

with col_logo:
    st.markdown(
        f'<img src="data:image/svg+xml;base64,{escudo}" '
        'style="width:85px; height:85px; object-fit:contain;">',
        unsafe_allow_html=True
    )

with col_titulo:
    st.markdown(f"""
    <div class="titulo-animado">
        <h1 style="margin-bottom:0;">ALÉM DO PLACAR</h1>
        <p style="color:#cccccc; margin-top:5px;">
            Análise de desempenho do Flamengo no Brasileirão
        </p>
        <small style="color:#999999;">
            Anos-calendário de {temporada_selecionada[0]} a {temporada_selecionada[1]} | Projeto de Mineração de Dados
        </small>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# --------------------------------------------------
# INDICADORES
# --------------------------------------------------

total = len(filtrado)

vitorias = (filtrado["resultado"] == "Vitória").sum()
empates = (filtrado["resultado"] == "Empate").sum()
derrotas = (filtrado["resultado"] == "Derrota").sum()

percentual_vitorias = (vitorias / total * 100) if total else 0

rf = metricas[metricas["modelo"] == "Random_Forest"]

acuracia_rf = (
    float(rf.iloc[0]["acuracia"]) * 100
    if not rf.empty else 0
)

st.subheader("Visão geral")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Partidas", total)
c2.metric("Vitórias", vitorias)
c3.metric("Empates", empates)
c4.metric("Derrotas", derrotas)

c5, c6 = st.columns(2)

c5.metric("Taxa de vitórias", f"{percentual_vitorias:.1f}%")
c6.metric("Acurácia Random Forest", f"{acuracia_rf:.2f}%")

st.caption(
    "A acurácia do modelo corresponde ao teste nas temporadas "
    "dos anos-calendário de 2021 a 2023 e não muda com os filtros."
)

st.divider()


# --------------------------------------------------
# DISTRIBUIÇÃO E DESEMPENHO DOS MODELOS
# --------------------------------------------------

st.divider()

col_grafico, col_modelos = st.columns(2, gap="large")

with col_grafico:
    st.subheader("Distribuição dos resultados")

    if total:
        contagem = filtrado["resultado"].value_counts()

        fig, ax = plt.subplots(figsize=(5, 3))
        contagem.plot(
            kind="bar",
            ax=ax,
            color=["#e50914", "#777777", "#222222"]
        )
        ax.set_xlabel("Resultado")
        ax.set_ylabel("Partidas")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()

        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.info("Não há partidas para os filtros selecionados.")

with col_modelos:
    st.subheader("Desempenho dos modelos")

    colunas_metricas = [
        "acuracia",
        "precisao_macro",
        "recall_macro",
        "f1_macro"
    ]

    comparacao = metricas[["modelo"] + colunas_metricas].copy()

    for coluna in colunas_metricas:
        comparacao[coluna] *= 100

    comparacao = comparacao.set_index("modelo")
    comparacao.columns = [
        "Acurácia",
        "Precisão",
        "Recall",
        "F1"
    ]

    st.dataframe(
        comparacao.round(2),
        width="stretch"
    )


# --------------------------------------------------
# MATRIZ DE CONFUSÃO E IMPORTÂNCIA DAS VARIÁVEIS
# --------------------------------------------------

st.divider()

col_matriz, col_importancia = st.columns(2, gap="large")

with col_matriz:
    st.subheader("Matriz de confusão")
    st.caption("Classificações do Random Forest")

    fig, ax = plt.subplots(figsize=(4, 3))
    valores = matriz.values
    imagem = ax.imshow(valores, cmap="Reds")

    ax.set_xticks(range(len(matriz.columns)))
    ax.set_xticklabels(matriz.columns, rotation=20)
    ax.set_yticks(range(len(matriz.index)))
    ax.set_yticklabels(matriz.index)

    ax.set_xlabel("Classificado")
    ax.set_ylabel("Real")
    ax.tick_params(axis="both", labelsize=8)

    limite = valores.max() / 2

    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            ax.text(
                j, i, str(valores[i, j]),
                ha="center",
                va="center",
                color="white" if valores[i, j] > limite else "black",
                fontsize=11,
                fontweight="bold"
            )

    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with col_importancia:
    st.subheader("Variáveis mais importantes")
    st.caption("10 principais variáveis do Random Forest")

    top_importancia = importancia.head(10).sort_values(
        "importancia",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.barh(
        top_importancia["variavel"],
        top_importancia["importancia"],
        color="#e50914"
    )

    ax.set_xlabel("Importância")
    ax.tick_params(axis="both", labelsize=8)

    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

# --------------------------------------------------
# ESTATÍSTICAS DAS PARTIDAS
# --------------------------------------------------

st.divider()
st.subheader("Estatísticas de desempenho")
st.caption("Médias por partida no período selecionado.")

if not filtrado.empty:

    estatisticas = {
        "Chutes": ("flamengo_chutes", "adversario_chutes"),
        "Faltas": ("flamengo_faltas", "adversario_faltas"),
        "Escanteios": ("flamengo_escanteios", "adversario_escanteios"),
    }

    # Gráfico de passes separado por causa da escala
    colunas_passes = [
        "flamengo_passes",
        "adversario_passes"
    ]

    if all(c in filtrado.columns for c in colunas_passes):
        medias_passes = filtrado[colunas_passes].mean()

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            ["Flamengo", "Adversários"],
            medias_passes.values,
            color=["#e50914", "#777777"]
        )
        ax.set_title("Média de passes por partida")
        ax.set_ylabel("Quantidade média de passes")
        ax.set_ylim(bottom=0)

        st.pyplot(fig)
        plt.close(fig)

    # Comparação das demais estatísticas
    dados_grafico = {}

    for nome, colunas in estatisticas.items():
        if all(c in filtrado.columns for c in colunas):
            dados_grafico[nome] = [
                filtrado[colunas[0]].mean(),
                filtrado[colunas[1]].mean()
            ]

    if dados_grafico:
        comparacao = pd.DataFrame(
            dados_grafico,
            index=["Flamengo", "Adversários"]
        ).T

        fig, ax = plt.subplots(figsize=(9, 5))
        comparacao.plot(
            kind="bar",
            ax=ax,
            color=["#e50914", "#777777"]
        )

        ax.set_title("Média de chutes, faltas e escanteios")
        ax.set_ylabel("Quantidade média por partida")
        ax.set_xlabel("Estatística")
        ax.legend(title="Equipe")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)

else:
    st.info("Não há partidas para os filtros selecionados.")

# --------------------------------------------------
# RODAPÉ
# --------------------------------------------------

st.divider()

st.caption(
    "Além do Placar | Projeto acadêmico de Mineração de Dados "
    "| Análise de partidas do Flamengo no Campeonato Brasileiro (2012–2023)."
)
