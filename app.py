import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Vulnerabilidade Territorial - IESB", layout="wide")

@st.cache_data
def carregar_dados():
    df_mun = pd.read_csv("municipios_clusterizados.csv", dtype={"cod_ibge_7": str, "cod_ibge_6": str})
    df_esc = pd.read_csv("escolas_georreferenciadas.csv", dtype={"cod_ibge_7": str})
    return df_mun, df_esc

df_mun, df_esc = carregar_dados()

CORES = {
    "1 - Baixa Vulnerabilidade": "#2ca02c",
    "2 - Vulnerabilidade Moderada": "#f1c40f",
    "3 - Alta Vulnerabilidade": "#e67e22",
    "4 - Vulnerabilidade Crítica (Prioridade Máxima)": "#d62728"
}

st.sidebar.title("Filtros Territoriais")
regioes = sorted(df_mun["regiao"].dropna().unique())
reg_sel = st.sidebar.multiselect("Macrorregião", regioes, default=regioes)

ufs = sorted(df_mun[df_mun["regiao"].isin(reg_sel)]["uf"].dropna().unique())
uf_sel = st.sidebar.multiselect("UF", ufs, default=ufs)

niveis = sorted(df_mun["nivel_vulnerabilidade"].dropna().unique())
niv_sel = st.sidebar.multiselect("Cluster", niveis, default=niveis)

df_f = df_mun[
    (df_mun["regiao"].isin(reg_sel)) &
    (df_mun["uf"].isin(uf_sel)) &
    (df_mun["nivel_vulnerabilidade"].isin(niv_sel))
].copy()

st.title("Planejamento de Recursos Públicos por Vulnerabilidade Territorial")
st.markdown("Cruzamento SUS • Censo Escolar 2024 • SNIS/IBGE | Modelo K-Means (K=4)")

c1, c2, c3, c4 = st.columns(4)
qtd_crit = len(df_f[df_f["nivel_vulnerabilidade"].str.startswith("4")])
c1.metric("Municípios Filtrados", f"{len(df_f):,}".replace(",", "."))
c2.metric("Prioridade Máxima (Cluster 4)", f"{qtd_crit:,}".replace(",", "."))
c3.metric("Internações / 1k hab.", f"{df_f['taxa_internacoes_1k'].mean():.1f}")
c4.metric("Déficit Médio Esgoto (%)", f"{df_f['deficit_coleta_esgoto_pct'].mean():.1f}%")

aba1, aba2, aba3 = st.tabs(["🗺️ Mapa Interativo", "📊 Análise dos Clusters", "🎯 Simulador Orçamentário"])

with aba1:
    fig_map = px.scatter_mapbox(
        df_f.dropna(subset=["latitude", "longitude"]),
        lat="latitude", lon="longitude", color="nivel_vulnerabilidade",
        size="populacao_2024", size_max=20, hover_name="municipio",
        hover_data={"uf": True, "taxa_internacoes_1k": ":.1f", "deficit_coleta_esgoto_pct": ":.1f", "latitude": False, "longitude": False},
        color_discrete_map=CORES, zoom=3.5, center={"lat": -14.2, "lon": -51.9},
        mapbox_style="carto-positron", height=550
    )
    st.plotly_chart(fig_map, use_container_width=True)

with aba2:
    col_a, col_b = st.columns(2)
    with col_a:
        fig_pca = px.scatter(df_f, x="pca_1", y="pca_2", color="nivel_vulnerabilidade", color_discrete_map=CORES, hover_name="municipio")
        st.plotly_chart(fig_pca, use_container_width=True)
    with col_b:
        df_r = df_f.groupby(["regiao", "nivel_vulnerabilidade"]).size().reset_index(name="municipios")
        fig_bar = px.bar(df_r, x="regiao", y="municipios", color="nivel_vulnerabilidade", color_discrete_map=CORES, barmode="stack")
        st.plotly_chart(fig_bar, use_container_width=True)

with aba3:
    orcamento = st.number_input("Orçamento Disponível (R$ Milhões)", 10.0, 5000.0, 300.0, 10.0)
    pct_edu = st.slider("% Destinado a Creches / Reformas Escolares", 0, 100, 50)
    creches = int((orcamento * (pct_edu / 100)) // 3.5)
    ubs = int((orcamento * (1 - pct_edu / 100)) // 2.2)
    m1, m2 = st.columns(2)
    m1.metric("Creches Viabilizadas (R$ 3,5 Mi/un)", f"{creches} unidades")
    m2.metric("UBS Viabilizadas (R$ 2,2 Mi/un)", f"{ubs} unidades")
    st.dataframe(df_f.sort_values("indice_vulnerabilidade_z", ascending=False)[["municipio", "uf", "regiao", "nivel_vulnerabilidade", "pct_esc_sem_agua_ou_esgoto", "taxa_internacoes_clinicas_1k"]].head(20), use_container_width=True)
