
import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
import os
warnings.filterwarnings("ignore")

# ------------------------------
# 1) CONFIG PAGE
# ------------------------------
st.set_page_config(
    page_title="IRVE Analyze By Jm - Analyse des Stations de Recharge",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("IRVE Analyzer")
st.markdown("""
**Analyse interactive des données publiques de recharge électrique en France**  
Source : [data.gouv.fr](https://www.data.gouv.fr) · Mise à jour 2025
""")

# ------------------------------
# 2) CHARGEMENT + NETTOYAGE (INTELLIGENCE CONSERVÉE)
# ------------------------------
@st.cache_data(show_spinner="Chargement et nettoyage des données...")
def load_and_clean(file):
    df = pd.read_csv(file, low_memory=False)
    
    # Colonnes attendues
    cols_needed = ['nom_operateur','nom_amenageur','nbre_pdc','puissance_nominale',
                   'prise_type_ef','prise_type_combo_ccs','gratuit','consolidated_latitude','consolidated_longitude']
    missing = [c for c in cols_needed if c not in df.columns]
    if missing:
        st.error(f"Colonnes manquantes : {missing}")
        st.stop()
    
    df = df[cols_needed].copy()

    # Nettoyage intelligent (conservé)
    def clean_bool_column(col):
        col = col.astype(str).str.strip().str.upper()
        mapping = {'TRUE':1, 'OUI':1, '1':1, 'YES':1, 'FALSE':0, 'NON':0, '0':0, 'NO':0, 'NAN':0}
        return col.map(mapping).fillna(0).astype(int)

    def clean_numeric_column(col):
        return pd.to_numeric(col, errors='coerce').fillna(0)

    df['puissance_nominale'] = clean_numeric_column(df['puissance_nominale'])
    df['nbre_pdc'] = clean_numeric_column(df['nbre_pdc'])
    df['prise_type_ef'] = clean_bool_column(df['prise_type_ef'])
    df['prise_type_combo_ccs'] = clean_bool_column(df['prise_type_combo_ccs'])
    df['gratuit'] = clean_bool_column(df['gratuit'])
    df['consolidated_latitude'] = clean_numeric_column(df['consolidated_latitude'])
    df['consolidated_longitude'] = clean_numeric_column(df['consolidated_longitude'])

    df_geo = df[
        (df['consolidated_latitude'].between(-90, 90)) &
        (df['consolidated_longitude'].between(-180, 180))
    ].copy()

    for col in ['nom_operateur', 'nom_amenageur']:
        df_geo[col] = df_geo[col].astype(str).str.upper().str.strip().replace({'NAN': 'INCONNU'})

    return df_geo

uploaded_file = st.file_uploader("Charge ton fichier IRVE (CSV)", type=["csv"])
if not uploaded_file:
    st.info("Charge ton fichier pour commencer l’analyse.")
    st.stop()

df_geo = load_and_clean(uploaded_file)
st.success(f"{len(df_geo):,} stations chargées et validées")

# ------------------------------
# 3) KPI NEUTRES
# ------------------------------
st.markdown("## État du réseau national")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Stations totales", f"{len(df_geo):,}")
k2.metric("Puissance moyenne", f"{df_geo['puissance_nominale'].mean():.1f} kW")
k3.metric("Points de charge moyen", f"{df_geo['nbre_pdc'].mean():.1f}")
k4.metric("Stations gratuites", f"{df_geo['gratuit'].sum():,}")

# ------------------------------
# 4) FILTRES ANALYTIQUES
# ------------------------------
st.sidebar.header("Filtres d’analyse")
min_puiss = st.sidebar.slider("Puissance minimale (kW)", 0, 400, 0)
operateurs = st.sidebar.multiselect("Opérateurs", options=sorted(df_geo['nom_operateur'].unique()))

filtered = df_geo[df_geo['puissance_nominale'] >= min_puiss].copy()
if operateurs:
    filtered = filtered[filtered['nom_operateur'].isin(operateurs)]

# ------------------------------
# 5) PRÉDICTION IA (pédagogique, conservée)
# ------------------------------
@st.cache_resource
def train_model():
    df_ml = filtered.copy()
    if len(df_ml) < 10:
        return None, None, 0, 0
    
    le = LabelEncoder()
    df_ml['op_code'] = le.fit_transform(df_ml['nom_operateur'].astype(str))
    
    X = df_ml[['nbre_pdc', 'op_code', 'prise_type_ef', 'prise_type_combo_ccs']].copy()
    y = df_ml['puissance_nominale']
    
    if len(X) < 2:
        return None, None, 0, 0
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, le, mean_absolute_error(y_test, pred), r2_score(y_test, pred)

model, le, mae, r2 = train_model()

if model is not None:
    try:
        X_pred = filtered[['nbre_pdc']].copy()
        X_pred['op_code'] = le.transform(filtered['nom_operateur'].astype(str))
        X_pred['prise_type_ef'] = filtered['prise_type_ef']
        X_pred['prise_type_combo_ccs'] = filtered['prise_type_combo_ccs']
        filtered['puissance_predite'] = model.predict(X_pred)
    except:
        filtered['puissance_predite'] = filtered['puissance_nominale']
else:
    filtered['puissance_predite'] = filtered['puissance_nominale']

# ------------------------------
# 6) TOUS LES GRAPHIQUES SEABORN (CONSERVÉS)
# ------------------------------
# ------------------------------
# 6) TOUS LES GRAPHIQUES SEABORN (CORRIGÉ)
# ------------------------------
st.subheader("Analyse visuelle détaillée")

# Échantillon principal (max 2000)
sample = filtered.sample(min(2000, len(filtered)), random_state=42)

tab1, tab2, tab3 = st.tabs(["Boxplot & Violin", "Barplot & Count", "Scatter & Swarm"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Boxplot : Puissance par opérateur (top 10)**")
        top_op = sample['nom_operateur'].value_counts().head(10).index
        data_box = sample[sample['nom_operateur'].isin(top_op)]
        if not data_box.empty:
            fig, ax = plt.subplots(figsize=(9,5))
            sns.boxplot(data=data_box, x='nom_operateur', y='puissance_nominale', palette='Set2', ax=ax)
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Pas assez de données pour le boxplot.")

    with col2:
        st.write("**Violinplot : Distribution du nombre de PDC**")
        if len(sample) > 0:
            fig, ax = plt.subplots(figsize=(9,5))
            sns.violinplot(data=sample, y='nbre_pdc', palette='Pastel1', ax=ax)
            st.pyplot(fig)
            plt.close()

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Barplot : Puissance moyenne par opérateur (top 10)**")
        bar_data = sample.groupby('nom_operateur')['puissance_nominale'].mean().sort_values(ascending=False).head(10)
        if not bar_data.empty:
            fig, ax = plt.subplots(figsize=(9,5))
            sns.barplot(x=bar_data.values, y=bar_data.index, palette='rocket', ax=ax)
            ax.set_xlabel("Puissance moyenne (kW)")
            st.pyplot(fig)
            plt.close()

    with col2:
        st.write("**Countplot : Top 10 opérateurs**")
        top10 = sample['nom_operateur'].value_counts().head(10)
        if not top10.empty:
            fig, ax = plt.subplots(figsize=(9,5))
            sns.barplot(y=top10.index, x=top10.values, palette='magma', ax=ax)
            st.pyplot(fig)
            plt.close()

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Scatter : Puissance vs PDC (coloré par gratuit)**")
        scatter_sample = sample.sample(min(1000, len(sample)), random_state=42)
        if len(scatter_sample) > 1:
            fig, ax = plt.subplots(figsize=(9,5))
            sns.scatterplot(data=scatter_sample, x='nbre_pdc', y='puissance_nominale', 
                            hue='gratuit', palette={0: 'gray', 1: 'green'}, alpha=0.7, ax=ax)
            ax.legend(title="Gratuit", labels=['Non', 'Oui'])
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Pas assez de données pour le scatter.")

    with col2:
        st.write("**Swarmplot : Puissance par Combo CCS**")
        n_swarm = min(300, len(filtered))
        if n_swarm > 1:
            swarm_sample = filtered.sample(n=n_swarm, random_state=42)
            fig, ax = plt.subplots(figsize=(9,5))
            sns.swarmplot(data=swarm_sample, x='prise_type_combo_ccs', y='puissance_nominale', 
                          palette='deep', ax=ax)
            ax.set_xticklabels(['Non', 'Oui'])
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Pas assez de données pour le swarmplot.")
# ------------------------------
# 7) CARTE ULTRA-VISIBLE (CONSERVÉE)
# ------------------------------
st.subheader("Carte interactive du réseau")

if filtered.empty:
    st.info("Aucune station avec ces critères.")
else:
    def get_color(p):
        if p < 50: return [255, 200, 0, 240]
        elif p < 150: return [50, 200, 50, 240]
        else: return [200, 50, 50, 240]

    filtered['color'] = filtered['puissance_nominale'].apply(get_color)
    filtered['radius'] = (filtered['nbre_pdc'] * 80).clip(100, 600)

    view = pdk.ViewState(
        latitude=filtered['consolidated_latitude'].mean(),
        longitude=filtered['consolidated_longitude'].mean(),
        zoom=6, pitch=45
    )

    layer = pdk.Layer("ScatterplotLayer", data=filtered,
                      get_position="[consolidated_longitude, consolidated_latitude]",
                      get_color="color", get_radius="radius", pickable=True,
                      stroked=True, line_width_min_pixels=2, line_color=[255,255,255,200])

    tooltip = {"html": "<b>Puissance:</b> {puissance_nominale} kW<br><b>Prédite:</b> {puissance_predite:.0f} kW<br><b>PDC:</b> {nbre_pdc}"}
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tooltip))

# ------------------------------
# 8) PRÉDICTION PÉDAGOGIQUE (CONSERVÉE)
# ------------------------------
st.sidebar.header("Prédiction IA (pédagogique)")
pdc_input = st.sidebar.slider("Nombre de PDC", 1, 20, 4)
op_input = st.sidebar.selectbox("Opérateur", options=sorted(df_geo['nom_operateur'].unique()))
ef_input = st.sidebar.checkbox("Prise EF", True)
ccs_input = st.sidebar.checkbox("Combo CCS", True)

if model is not None:
    try:
        input_pred = pd.DataFrame([{
            'nbre_pdc': pdc_input,
            'op_code': le.transform([op_input])[0],
            'prise_type_ef': 1 if ef_input else 0,
            'prise_type_combo_ccs': 1 if ccs_input else 0
        }])
        pred = model.predict(input_pred)[0]
        st.sidebar.success(f"**Puissance estimée : {pred:.0f} kW**")
    except ValueError:
        st.sidebar.info("Opérateur non vu dans l’entraînement")
    except Exception:
        st.sidebar.info("Erreur lors de la prédiction")
else:
    st.sidebar.info("Pas assez de données pour prédire")

# ------------------------------
# 9) EXPORT LOCAL (SUR TON PC)
# ------------------------------
st.subheader("Export des données filtrées")
csv = filtered.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Télécharger le fichier CSV (sur ton PC)",
    data=csv,
    file_name=f"irve_analyse_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
    mime="text/csv"
)

# ------------------------------
# 10) FOOTER
# ------------------------------
st.markdown("---")
st.markdown("""
**IRVE Analyze by jm** · Analyse publique des données de recharge électrique  
Source : [data.gouv.fr](https://www.data.gouv.fr) · 2025  
Outil d’exploration · Export local · Intelligence algorithmique conservée
""")