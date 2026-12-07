import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="Observatório de Vulnerabilidade Territorial - IESB",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def carregar_dados():
    df_mun = pd.read_csv("municipios_clusterizados.csv", dtype={"cod_ibge_7": str, "cod_ibge_6": str})
    df_esc = pd.read_csv("escolas_georreferenciadas.csv", dtype={"cod_ibge_7": str})
    df_met = pd.read_csv("metricas_validacao_modelos.csv")
    return df_mun, df_esc, df_met

df_mun, df_esc, df_met = carregar_dados()

CORES_CLUSTERS = {
    "1 - Baixa Vulnerabilidade": "#2ca02c",
    "2 - Vulnerabilidade Moderada": "#f1c40f",
    "3 - Alta Vulnerabilidade": "#e67e22",
    "4 - Vulnerabilidade Crítica (Prioridade Máxima)": "#d62728"
}

st.sidebar.title("Filtros Territoriais")
st.sidebar.markdown("Explore os resultados da clusterização multidimensional (Saúde, Educação e Saneamento).")

regioes_disp = sorted(df_mun["regiao"].dropna().unique().tolist())
regioes_sel = st.sidebar.multiselect("Macrorregião", regioes_disp, default=regioes_disp)

ufs_disp = sorted(df_mun[df_mun["regiao"].isin(regioes_sel)]["uf"].dropna().unique().tolist())
ufs_sel = st.sidebar.multiselect("Unidade Federativa (UF)", ufs_disp, default=ufs_disp)

niveis_disp = sorted(df_mun["nivel_vulnerabilidade"].dropna().unique().tolist())
niveis_sel = st.sidebar.multiselect("Cluster de Vulnerabilidade", niveis_disp, default=niveis_disp)

pop_max = int(df_mun["populacao_2024"].max())
faixa_pop = st.sidebar.slider(
    "Faixa Populacional (Habitantes 2024)",
    min_value=0,
    max_value=min(pop_max, 1000000),
    value=(0, min(pop_max, 1000000)),
    step=5000
)
incluir_metropoles = st.sidebar.checkbox("Incluir municípios acima de 1 milhão de hab.", value=True)

mask_pop = (df_mun["populacao_2024"] >= faixa_pop[0]) & (df_mun["populacao_2024"] <= faixa_pop[1])
if incluir_metropoles:
    mask_pop = mask_pop | (df_mun["populacao_2024"] > 1000000)

df_filtrado = df_mun[
    (df_mun["regiao"].isin(regioes_sel)) &
    (df_mun["uf"].isin(ufs_sel)) &
    (df_mun["nivel_vulnerabilidade"].isin(niveis_sel)) &
    mask_pop
].copy()

df_esc_filtrado = df_esc[df_esc["cod_ibge_7"].isin(df_filtrado["cod_ibge_7"])].copy()

st.title("Planejamento de Recursos Públicos por Vulnerabilidade Territorial")
st.markdown(
    "**Cruzamento Socioespacial (SUS • Censo Escolar INEP 2024 • SNIS/IBGE)** | "
    "Modelo K-Means ($K=4$) para Priorização de Investimentos em Saúde e Educação"
)

col1, col2, col3, col4, col5 = st.columns(5)
qtd_criticos = len(df_filtrado[df_filtrado["nivel_vulnerabilidade"].str.startswith("4")])
pop_critica = df_filtrado[df_filtrado["nivel_vulnerabilidade"].str.startswith("4")]["populacao_2024"].sum()

col1.metric("Municípios Analisados", f"{len(df_filtrado):,}".replace(",", "."))
col2.metric("Prioridade Máxima (Cluster 4)", f"{qtd_criticos:,}".replace(",", "."))
col3.metric("População em Área Crítica", f"{pop_critica/1e6:.2f} Mi")
col4.metric("Taxa Média Internações/1k", f"{df_filtrado['taxa_internacoes_1k'].mean():.1f}")
col5.metric("Déficit Médio Esgoto (%)", f"{df_filtrado['deficit_coleta_esgoto_pct'].mean():.1f}%")

st.divider()

aba1, aba2, aba3, aba4 = st.tabs([
    "🗺️ Mapa Georreferenciado",
    "📊 Análise dos Clusters & PCA",
    "🎯 Simulador de Alocação de Recursos",
    "📋 Ranking e Consulta Municipal"
])

with aba1:
    st.subheader("Distribuição Geoespacial dos Municípios e Escolas Públicas")
    modo_mapa = st.radio(
        "Camada de Visualização:",
        ["Municípios por Cluster de Vulnerabilidade", "Escolas Públicas Georreferenciadas (Infraestrutura Sanitária)"],
        horizontal=True
    )

    if modo_mapa == "Municípios por Cluster de Vulnerabilidade":
        fig_map = px.scatter_map(
            df_filtrado.dropna(subset=["latitude", "longitude"]),
            lat="latitude",
            lon="longitude",
            color="nivel_vulnerabilidade",
            size="populacao_2024",
            size_max=22,
            hover_name="municipio",
            hover_data={
                "uf": True,
                "populacao_2024": ":,.0f",
                "taxa_internacoes_1k": ":.1f",
                "deficit_coleta_esgoto_pct": ":.1f",
                "pct_esc_sem_agua_ou_esgoto": ":.1f",
                "latitude": False,
                "longitude": False
            },
            color_discrete_map=CORES_CLUSTERS,
            zoom=3.5,
            center={"lat": -14.235, "lon": -51.925},
            map_style="carto-positron",
            height=600
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info(f"Exibindo amostra de até 5.000 escolas públicas georreferenciadas (Total no filtro: {len(df_esc_filtrado):,}).")
        amostra_esc = df_esc_filtrado.head(5000).copy()
        amostra_esc["Status Sanitário Escolar"] = np.where(
            (amostra_esc["in_agua_potavel"] == 0) | (amostra_esc["in_esgoto_inexistente"] == 1),
            "Precário (Sem Água Potável ou Sem Esgoto)",
            "Adequado"
        )
        fig_esc = px.scatter_map(
            amostra_esc,
            lat="latitude",
            lon="longitude",
            color="Status Sanitário Escolar",
            color_discrete_map={
                "Precário (Sem Água Potável ou Sem Esgoto)": "#d62728",
                "Adequado": "#1f77b4"
            },
            hover_name="nome_escola",
            hover_data={"municipio": True, "uf": True, "qt_mat_bas": True, "latitude": False, "longitude": False},
            zoom=3.5,
            center={"lat": -14.235, "lon": -51.925},
            map_style="carto-positron",
            height=600
        )
        st.plotly_chart(fig_esc, use_container_width=True)

with aba2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Projeção Dimensional PCA (2D)")
        fig_pca = px.scatter(
            df_filtrado,
            x="pca_1",
            y="pca_2",
            color="nivel_vulnerabilidade",
            color_discrete_map=CORES_CLUSTERS,
            hover_name="municipio",
            hover_data=["uf", "indice_vulnerabilidade_z"],
            labels={"pca_1": "Componente Principal 1", "pca_2": "Componente Principal 2"},
            height=450
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with c2:
        st.subheader("Distribuição por Macrorregião")
        df_reg = df_filtrado.groupby(["regiao", "nivel_vulnerabilidade"]).size().reset_index(name="municipios")
        fig_bar = px.bar(
            df_reg,
            x="regiao",
            y="municipios",
            color="nivel_vulnerabilidade",
            color_discrete_map=CORES_CLUSTERS,
            barmode="stack",
            labels={"regiao": "Região", "municipios": "Qtd. Municípios"},
            height=450
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Perfil Comparativo dos Indicadores Médios por Cluster")
    cols_ind = [
        "taxa_internacoes_1k", "taxa_internacoes_clinicas_1k",
        "deficit_coleta_esgoto_pct", "ibge_saneamento_inadequado_pct",
        "pct_esc_sem_agua_ou_esgoto", "alunos_por_sala"
    ]
    perfil_tab = df_filtrado.groupby("nivel_vulnerabilidade")[cols_ind].mean().round(2)
    st.dataframe(perfil_tab, use_container_width=True)

with aba3:
    st.subheader("Simulador de Impacto na Priorização de Investimentos Públicos")
    st.markdown(
        "Simule a alocação orçamentária para construção de **Creches (Proinfância)** e **Unidades Básicas de Saúde (UBS)** "
        "direcionadas aos municípios dos clusters prioritários selecionados."
    )

    col_s1, col_s2, col_s3 = st.columns(3)
    orcamento_mi = col_s1.number_input("Orçamento Total Disponível (R$ Milhões)", min_value=10.0, max_value=5000.0, value=300.0, step=10.0)
    pct_educacao = col_s2.slider("Percentual destinado a Creches / Infraestrutura Escolar (%)", 0, 100, 50)
    custo_creche_mi = col_s3.number_input("Custo Médio por Creche / Reforma Sanitária (R$ Mi)", min_value=0.5, max_value=15.0, value=3.5, step=0.5)
    custo_ubs_mi = col_s3.number_input("Custo Médio por Unidade Básica de Saúde - UBS (R$ Mi)", min_value=0.5, max_value=10.0, value=2.2, step=0.2)

    verba_edu = orcamento_mi * (pct_educacao / 100.0)
    verba_saude = orcamento_mi - verba_edu

    novas_creches = int(verba_edu // custo_creche_mi)
    novas_ubs = int(verba_saude // custo_ubs_mi)

    criancas_atendidas = novas_creches * 150
    pop_coberta_ubs = novas_ubs * 3500

    top_prioritarios = df_filtrado.sort_values("indice_vulnerabilidade_z", ascending=False).head(max(novas_creches, novas_ubs, 10)).copy()
    top_prioritarios["Creches_Alocadas"] = 0
    top_prioritarios["UBS_Alocadas"] = 0
    if novas_creches > 0:
        for i in range(novas_creches):
            idx = top_prioritarios.index[i % len(top_prioritarios)]
            top_prioritarios.loc[idx, "Creches_Alocadas"] += 1
    if novas_ubs > 0:
        for i in range(novas_ubs):
            idx = top_prioritarios.index[i % len(top_prioritarios)]
            top_prioritarios.loc[idx, "UBS_Alocadas"] += 1

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Creches Viabilizadas", f"{novas_creches} unidades", f"R$ {verba_edu:.1f} Mi")
    m2.metric("Novas Vagas Infantis", f"{criancas_atendidas:,}".replace(",", "."))
    m3.metric("UBS Viabilizadas", f"{novas_ubs} unidades", f"R$ {verba_saude:.1f} Mi")
    m4.metric("População Coberta (UBS)", f"{pop_coberta_ubs:,}".replace(",", "."))

    st.markdown("#### Plano Sugerido de Distribuição nos Municípios de Maior Índice de Vulnerabilidade ($Z$-score)")
    st.dataframe(
        top_prioritarios[[
            "municipio", "uf", "regiao", "nivel_vulnerabilidade",
            "indice_vulnerabilidade_z", "pct_esc_sem_agua_ou_esgoto",
            "taxa_internacoes_clinicas_1k", "Creches_Alocadas", "UBS_Alocadas"
        ]].head(30),
        use_container_width=True
    )

with aba4:
    st.subheader("Consulta Detalhada por Município")
    busca = st.text_input("Pesquisar nome do município:")
    df_tabela = df_filtrado.copy()
    if busca:
        df_tabela = df_tabela[df_tabela["municipio"].str.contains(busca, case=False, na=False)]

    st.dataframe(
        df_tabela.sort_values("indice_vulnerabilidade_z", ascending=False)[[
            "cod_ibge_7", "municipio", "uf", "regiao", "nivel_vulnerabilidade",
            "indice_vulnerabilidade_z", "populacao_2024", "pib_per_capita",
            "taxa_internacoes_1k", "taxa_internacoes_clinicas_1k",
            "deficit_coleta_esgoto_pct", "ibge_saneamento_inadequado_pct",
            "pct_esc_sem_agua_ou_esgoto", "alunos_por_sala"
        ]],
        use_container_width=True
    )
