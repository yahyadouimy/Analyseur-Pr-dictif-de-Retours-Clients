# ==============================================================================
# 1. Importations
# ==============================================================================
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import joblib
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
from prophet import Prophet
import nltk
from nltk.corpus import stopwords
from collections import Counter
import seaborn as sns

# ==============================================================================
# 2. Configuration & Fonctions
# ==============================================================================
st.set_page_config(layout="wide", page_title="Analyseur de Retours Clients")

@st.cache_resource
def download_nltk_resources():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
download_nltk_resources()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.pkl"

@st.cache_resource
def load_models(model_path, vectorizer_path):
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return model, vectorizer
    except Exception:
        return None, None

model, vectorizer = load_models(MODEL_PATH, VECTORIZER_PATH)

all_stopwords = set(stopwords.words("english")).union(set(STOPWORDS))
custom_stopwords_for_all_analysis = [
    'fantastic', 'excellent', 'great', 'good', 'bad', 'poor', 'average', 
    'amazing', 'awesome', 'terrible', 'horrible', 'very', 'much', 'really',
    'just', 'like', 'get', 'got', 'would', 'one', 'use', 'used', 'make', 'made',
    'know', 'said', 'say', 'go', 'went', 'see', 'seen', 'also', 'even', 'still',
    'well', 'little', 'big', 'small', 'new', 'old', 'first', 'last', 'etc',
    'thing', 'things', 'much', 'many', 'always', 'never', 'ever', 'though',
    'however', 'etc', 'could', 'should', 'would', 'can', 'cant', 'will', 'wont',
    'really', 'pretty', 'quite', 'enough', 'something', 'anything', 'everything', 'nothing'
]
all_stopwords.update(custom_stopwords_for_all_analysis)

def clean_text(text):
    tokens = str(text).lower().split()
    tokens = [word for word in tokens if word not in all_stopwords and len(word) > 2]
    return " ".join(tokens)

@st.cache_data
def run_final_vision_pipeline(df, text_col, date_col, category_col):
    results = {}
    
    df['sentiment'] = model.predict(vectorizer.transform(df[text_col].astype(str)))
    results['sentiment_counts'] = df['sentiment'].value_counts()
    
    stop_words_sentiment = all_stopwords.copy()
    wc_results = {}
    for sentiment_label in ['Positive', 'Negative']:
        text = " ".join(review for review in df[df.sentiment == sentiment_label][text_col] if isinstance(review, str))
        if text:
            wordcloud = WordCloud(width=800, height=400, background_color="white", 
                                  stopwords=stop_words_sentiment, collocations=True).generate(text)
            wc_results[sentiment_label] = wordcloud
    results['wordclouds'] = wc_results
    
    results['top_5_positive'] = df[df['sentiment'] == 'Positive'][[text_col]].head(5)
    results['top_5_negative'] = df[df['sentiment'] == 'Negative'][[text_col]].head(5)
    
    if category_col != "None":
        sentiment_by_category = df.groupby([category_col, 'sentiment']).size().reset_index(name='count')
        fig_category = px.bar(sentiment_by_category, x=category_col, y='count', color='sentiment',
                              title=f"Sentiments par '{category_col}'", barmode='group',
                              color_discrete_map={'Positive':'#2ca02c', 'Negative':'#d62728', 'Neutral':'#7f7f7f'})
        results['category_fig'] = fig_category

    if date_col != "None":
        df['date'] = pd.to_datetime(df[date_col], errors='coerce').dt.tz_localize(None)
        df_time = df.dropna(subset=['date'])
        
        time_series_data = df_time.set_index('date').groupby('sentiment').resample('ME').size().reset_index(name='count')
        fig_time = px.line(time_series_data, x='date', y='count', color='sentiment', 
                           title="Analyse: Évolution des sentiments dans le passé")
        results['time_analysis_fig'] = fig_time
        
        df_prophet = df_time.groupby(pd.Grouper(key='date', freq='ME')).size().reset_index(name='count')
        df_prophet.columns = ['ds', 'y']
        
        if len(df_prophet) > 12:
            prophet_model = Prophet()
            prophet_model.fit(df_prophet)
            future = prophet_model.make_future_dataframe(periods=6, freq='ME')
            forecast = prophet_model.predict(future)
            results['history_df'] = df_prophet
            results['forecast_df'] = forecast

            df_time["cleaned_text"] = df_time[text_col].apply(clean_text)
            all_words_future = " ".join(df_time["cleaned_text"]).split()
            word_freq_future = Counter(all_words_future).most_common(15)
            results['future_topics_df'] = pd.DataFrame(word_freq_future, columns=["Mot", "Fréquence"])
            # 'future_topics_text' n'est plus nécessaire car le WordCloud est supprimé
    
    return results

# ==============================================================================
# 5. Interface Utilisateur (UI) & Dashboard
# ==============================================================================
st.title("📊 Analyseur Prédictif de Retours Clients")
st.sidebar.header("📂 Configurez votre Analyse")
uploaded_file = st.sidebar.file_uploader("1. Importez votre fichier", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file, encoding='utf-8')
    except UnicodeDecodeError:
        st.warning("Échec avec UTF-8. Tentative avec 'latin-1'...")
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding='latin-1')
    except Exception as e:
        st.error(f"Impossible de lire le fichier: {e}")
        st.stop()

    st.sidebar.subheader("2. Mappez vos colonnes")
    col_options = df.columns.tolist()
    text_col = st.sidebar.selectbox("Colonne Avis (Obligatoire)", col_options)
    date_col = st.sidebar.selectbox("Colonne Date (Obligatoire)", ["None"] + col_options)
    category_col = st.sidebar.selectbox("Colonne Catégorie (Optionnel)", ["None"] + col_options)
    
    if st.sidebar.button("🚀 Lancer l'Analyse", type="primary"):
        with st.spinner("Analyse et prédiction en cours..."):
            st.session_state.results = run_final_vision_pipeline(df, text_col, date_col, category_col)
            st.session_state.run = True
else:
    st.info("📥 Veuillez importer un fichier CSV pour commencer.")
    st.session_state.run = False

if st.session_state.get('run', False):
    results = st.session_state.results
    
    tab1, tab2 = st.tabs(["🔎 Analyse des Sentiments", "📈 Analyse & Prédiction des Tendances"])

    with tab1:
        st.header("Analyse des Sentiments: Quelle est l'opinion de vos clients?")
        
        sentiment_counts = results.get('sentiment_counts', pd.Series())
        total_reviews = sentiment_counts.sum()
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total des Avis", total_reviews)
        col2.metric("Avis Positifs", sentiment_counts.get('Positive', 0), 
                    f"{round(sentiment_counts.get('Positive', 0)*100/total_reviews)}%")
        col3.metric("Avis Négatifs", sentiment_counts.get('Negative', 0), 
                    f"{round(sentiment_counts.get('Negative', 0)*100/total_reviews)}%")
        col4.metric("Avis Neutres", sentiment_counts.get('Neutral', 0))

        st.plotly_chart(px.pie(sentiment_counts, values=sentiment_counts.values, 
                               names=sentiment_counts.index, 
                               title="Distribution Générale des Sentiments"), 
                        use_container_width=True)

        st.markdown("---")
        st.subheader("Pourquoi sont-ils contents ou mécontents ?")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Thèmes principaux des avis positifs:**")
            if 'Positive' in results.get('wordclouds', {}):
                fig, ax = plt.subplots(); ax.imshow(results['wordclouds']['Positive'], interpolation='bilinear'); ax.axis("off"); st.pyplot(fig)
            st.write("**Exemples d'avis positifs:**")
            st.dataframe(results.get('top_5_positive', pd.DataFrame()))
        with col2:
            st.write("**Thèmes principaux des avis négatifs:**")
            if 'Negative' in results.get('wordclouds', {}):
                fig, ax = plt.subplots(); ax.imshow(results['wordclouds']['Negative'], interpolation='bilinear'); ax.axis("off"); st.pyplot(fig)
            st.write("**Exemples d'avis négatifs:**")
            st.dataframe(results.get('top_5_negative', pd.DataFrame()))
            
        if 'category_fig' in results:
            st.markdown("---")
            st.subheader("Comment les sentiments varient-ils par catégorie ?")
            st.plotly_chart(results['category_fig'], use_container_width=True)

    with tab2:
        st.header("Analyse & Prédiction des Tendances: Comment la situation évolue-t-elle ?")
        
        if 'time_analysis_fig' in results:
            st.subheader("Analyse: Évolution des sentiments dans le passé")
            st.plotly_chart(results['time_analysis_fig'], use_container_width=True)
        else:
            st.warning("Veuillez fournir une colonne de date pour effectuer l'analyse des tendances.")
        
        st.markdown("---")
        st.subheader("Prédiction: Quelle sera la tendance du volume d'avis dans le futur ?")
        
        if 'forecast_df' in results and 'history_df' in results:
            history_df = results['history_df']
            forecast_df = results['forecast_df']
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat_upper'], mode='lines',
                                     line_color='rgba(0,100,80,0.2)', name='Intervalle Sup.'))
            fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat_lower'], mode='lines',
                                     line_color='rgba(0,100,80,0.2)', fill='tonexty', name='Intervalle Inf.'))
            fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat'], mode='lines',
                                     name='Prédiction', line=dict(color='green', dash='dash')))
            fig.add_trace(go.Scatter(x=history_df['ds'], y=history_df['y'], mode='lines',
                                     name='Historique Réel', line=dict(color='blue')))
            fig.update_layout(title="Prédiction du Volume d'Avis: Passé vs. Futur", showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

            st.info("Ce graphique montre l'historique (bleu), la prédiction (vert pointillé), et l'intervalle de confiance (zone verte).")

            # ***** MODIFICATIONS FAITES ICI *****
            if 'future_topics_df' in results:
                st.markdown("---")
                
                # 1. Le titre a été changé et est maintenant le seul titre pour cette section
                st.subheader("🔮 Sujets probables dans les futurs avis prédits")

                # 2. Le code pour le WordCloud a été complètement supprimé

                # 3. Seul le code pour le Bar Chart reste
                plt.figure(figsize=(10,5))
                sns.barplot(x="Mot", y="Fréquence", data=results['future_topics_df'], palette="Set2")
                plt.xticks(rotation=45)
                st.pyplot(plt)

        else:
            st.warning("Veuillez fournir une colonne de date avec assez de données (min. 1 an) pour activer la prédiction.")