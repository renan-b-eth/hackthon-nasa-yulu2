import streamlit as st
import pandas as pd
import joblib
import base64

# --- Configuração da Página ---
st.set_page_config(
    page_title="Detector de Exoplanetas",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Funções de Cache ---
@st.cache_resource
def load_model():
    """Carrega o modelo treinado de forma eficiente."""
    try:
        model = joblib.load('exoplanet_model.pkl')
        return model
    except FileNotFoundError:
        st.error("Erro: O arquivo 'exoplanet_model.pkl' não foi encontrado. Certifique-se de que ele está na mesma pasta que o 'app.py'.")
        return None

# --- Layout da Barra Lateral (Sidebar) ---
with st.sidebar:
    st.header("🌌 Classificador de Exoplanetas")
    st.markdown("Insira os parâmetros abaixo para classificar um objeto astronômico como um possível exoplaneta ou um falso positivo.")

    # Lista de características
    features = [
        'koi_period', 'koi_time0bk', 'koi_impact', 'koi_duration',
        'koi_depth', 'koi_prad', 'koi_teq', 'koi_model_snr'
    ]

    # Dicionário para armazenar as entradas do usuário
    input_data = {}
    st.subheader("Parâmetros do Objeto")

    # Campos de entrada de dados com sliders para uma melhor experiência
    for feature in features:
        input_data[feature] = st.slider(f"**{feature.replace('_', ' ').title()}**", 
                                       min_value=0.0, 
                                       max_value=1000.0, 
                                       value=1.0, 
                                       step=0.01)
        st.info(f"O valor atual é: **{input_data[feature]}**")
    
    # Botão de Classificação
    if st.button('Classificar Objeto', use_container_width=True, type="primary"):
        # Garante que o modelo está carregado antes de prosseguir
        model = load_model()
        if model:
            # Converte os dados de entrada em um DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Faz a predição
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]
            
            # --- Exibição do Resultado na Página Principal ---
            st.markdown("---")
            st.header("Resultados da Classificação")
            
            if prediction == 1:
                st.success("## 🎉 É um possível Exoplaneta!")
                st.write("A inteligência artificial classificou este objeto como um candidato a exoplaneta.")
                st.metric("Probabilidade", f"{probability*100:.2f}%")
                st.balloons()
            else:
                st.error("## ⚠️ Falso Positivo")
                st.write("A inteligência artificial classificou este objeto como um falso positivo.")
                st.metric("Probabilidade", f"{(1-probability)*100:.2f}%")
                st.snow()

# --- Exibição de Informações na Página Principal ---
st.header("Bem-vindo ao Detector de Exoplanetas")
st.markdown("""
Esta é uma aplicação interativa que utiliza um modelo de **Machine Learning** para classificar objetos astronômicos com base em seus parâmetros. O modelo foi treinado com dados reais da Missão Kepler da NASA.

### Como funciona:
1.  **Ajuste os parâmetros** na barra lateral (esquerda) usando os sliders.
2.  **Clique em 'Classificar Objeto'**.
3.  **Visualize o resultado** e a probabilidade na seção principal.

Isso é um ótimo exemplo de como a IA pode acelerar a pesquisa científica.
""")