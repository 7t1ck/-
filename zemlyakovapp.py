import requests
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

# Настройка страницы
st.set_page_config(
    page_title="WeatherWise | Прогноз опадів",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Кастомные CSS стили
st.markdown("""
<style>
    /* Основные цвета и стили */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #f6f9fc 0%, #e6f0f5 100%);
        padding: 2rem;
        border-radius: 20px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
    }
    
    .weather-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 50px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
    }
    
    .sidebar-content {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 15px;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        background: #f8f9fa;
        border-radius: 15px;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Заголовок с анимацией
st.markdown("""
<div class="main-header">
    <h1>🌤️ WeatherWise: Интеллектуальный прогноз осадков</h1>
    <p style="font-size: 1.2rem; opacity: 0.9;">Анализ исторических данных и прогнозирование с помощью машинного обучения</p>
</div>
""", unsafe_allow_html=True)

# Константы
DEFAULT_LAT = 50.45
DEFAULT_LON = 30.52
feature_cols = ["temperature_2m_max", "temperature_2m_min", "wind_speed_10m_max", "rain_sum"]

# Функции для получения данных
def fetch_weather_data(latitude, longitude, start_date, end_date):
    """Получение исторических данных"""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_sum,rain_sum",
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        df = pd.DataFrame(data["daily"])
        return df
    except Exception as e:
        st.error(f"Ошибка при получении данных: {str(e)}")
        return None

def fetch_forecast(latitude, longitude):
    """Получение прогноза"""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_sum,rain_sum",
        "forecast_days": 7,
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        df = pd.DataFrame(data["daily"])
        return df
    except Exception as e:
        st.error(f"Ошибка при получении прогноза: {str(e)}")
        return None

def prepare_data(df):
    """Подготовка данных для модели"""
    df = df.copy()
    df["target"] = (df["precipitation_sum"] > 0).astype(int)
    X = df[feature_cols]
    y = df["target"]
    return X, y

def train_model(X, y):
    """Обучение модели"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred)
    }
    
    return model, metrics, X_test, y_test, pred

# Боковая панель с параметрами
with st.sidebar:
    st.markdown("<h2 style='text-align: center;'>⚙️ Параметры</h2>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-content'>", unsafe_allow_html=True)
    
    # Выбор города или ручной ввод
    location_option = st.radio("Выберите способ указания локации:", 
                               ["Предустановленные города", "Ручной ввод координат"])
    
    if location_option == "Предустановленные города":
        city = st.selectbox("Выберите город:", 
                           ["Киев", "Львов", "Одесса", "Харьков", "Днепр"])
        city_coords = {
            "Киев": (50.45, 30.52),
            "Львов": (49.84, 24.03),
            "Одесса": (46.48, 30.73),
            "Харьков": (50.0, 36.23),
            "Днепр": (48.47, 35.04)
        }
        latitude, longitude = city_coords[city]
    else:
        col1, col2 = st.columns(2)
        with col1:
            latitude = st.number_input("Широта", value=DEFAULT_LAT, format="%.2f")
        with col2:
            longitude = st.number_input("Долгота", value=DEFAULT_LON, format="%.2f")
    
    st.markdown("---")
    
    # Выбор периода
    st.subheader("📅 Период обучения")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("От", datetime.now() - timedelta(days=365))
    with col2:
        end_date = st.date_input("До", datetime.now())
    
    st.markdown("</div>", unsafe_allow_html=True)

# Инициализация session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None

# Основной контент - вкладки
tab1, tab2, tab3, tab4 = st.tabs(["📊 Данные", "🤖 Обучение модели", "📈 Анализ", "🔮 Прогноз"])

with tab1:
    st.header("Получение исторических данных")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if st.button("📥 Загрузить данные из Open-Meteo", use_container_width=True):
            with st.spinner("Загрузка данных..."):
                df = fetch_weather_data(latitude, longitude, start_date, end_date)
                if df is not None:
                    st.session_state.data = df
                    st.success(f"✅ Данные загружены! Получено {len(df)} записей")
                    
                    # Сохраняем в CSV
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="💾 Скачать CSV",
                        data=csv,
                        file_name=f"weather_data_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
    
    with col2:
        uploaded = st.file_uploader("Или загрузите свой CSV файл", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
            st.session_state.data = df
            st.success(f"✅ Файл загружен! Получено {len(df)} записей")
    
    if st.session_state.data is not None:
        st.subheader("Просмотр данных")
        
        # Статистика по данным
        df = st.session_state.data
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Всего записей", len(df))
        with col2:
            st.metric("Макс температура", f"{df['temperature_2m_max'].max():.1f}°C")
        with col3:
            st.metric("Мин температура", f"{df['temperature_2m_min'].min():.1f}°C")
        with col4:
            rainy_days = (df['precipitation_sum'] > 0).sum()
            st.metric("Дождливых дней", f"{rainy_days} ({rainy_days/len(df)*100:.1f}%)")
        
        # График температуры и осадков
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['time'],
            y=df['temperature_2m_max'],
            name='Макс температура',
            line=dict(color='red', width=2)
        ))
        fig.add_trace(go.Scatter(
            x=df['time'],
            y=df['temperature_2m_min'],
            name='Мин температура',
            line=dict(color='blue', width=2)
        ))
        fig.add_trace(go.Bar(
            x=df['time'],
            y=df['precipitation_sum'],
            name='Осадки',
            yaxis='y2',
            marker_color='lightblue',
            opacity=0.5
        ))
        
        fig.update_layout(
            title='Температура и осадки за период',
            xaxis_title='Дата',
            yaxis_title='Температура (°C)',
            yaxis2=dict(title='Осадки (мм)', overlaying='y', side='right'),
            hovermode='x unified',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Таблица данных
        with st.expander("Показать таблицу данных"):
            st.dataframe(df, use_container_width=True)

with tab2:
    st.header("Обучение модели машинного обучения")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if st.button("🚀 Начать обучение", use_container_width=True, disabled=st.session_state.data is None):
            if st.session_state.data is not None:
                with st.spinner("Обучение модели... Это может занять несколько секунд"):
                    # Прогресс бар
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                    
                    X, y = prepare_data(st.session_state.data)
                    model, metrics, X_test, y_test, pred = train_model(X, y)
                    
                    st.session_state.model = model
                    st.session_state.metrics = metrics
                    
                    progress_bar.empty()
                    st.success("✅ Модель успешно обучена!")
    
    with col2:
        if st.session_state.model is not None:
            st.info("Модель готова к использованию")
    
    if st.session_state.metrics is not None:
        st.subheader("📊 Метрики качества модели")
        
        metrics = st.session_state.metrics
        
        # Метрики в красивых карточках
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 Accuracy</h3>
                <h2 style="color: #667eea;">{metrics['accuracy']:.3f}</h2>
                <p>Точность прогноза</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>⚡ Precision</h3>
                <h2 style="color: #764ba2;">{metrics['precision']:.3f}</h2>
                <p>Точность предсказания</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 Recall</h3>
                <h2 style="color: #667eea;">{metrics['recall']:.3f}</h2>
                <p>Полнота</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📊 F1-score</h3>
                <h2 style="color: #764ba2;">{metrics['f1']:.3f}</h2>
                <p>Гармоническое среднее</p>
            </div>
            """, unsafe_allow_html=True)

with tab3:
    st.header("Анализ данных и важность признаков")
    
    if st.session_state.model is not None and st.session_state.data is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            # Важность признаков
            feature_importance = pd.DataFrame({
                'Признак': feature_cols,
                'Важность': st.session_state.model.feature_importances_
            }).sort_values('Важность', ascending=False)
            
            fig = px.bar(feature_importance, 
                        x='Важность', 
                        y='Признак',
                        orientation='h',
                        title='Важность признаков в модели',
                        color='Важность',
                        color_continuous_scale='Viridis')
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Корреляционная матрица
            df = st.session_state.data[feature_cols + ['precipitation_sum']]
            corr_matrix = df.corr()
            
            fig = px.imshow(corr_matrix,
                           text_auto=True,
                           aspect="auto",
                           title='Корреляционная матрица',
                           color_continuous_scale='RdBu_r')
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Распределение осадков
        st.subheader("Распределение осадков")
        
        fig = px.histogram(st.session_state.data, 
                          x='precipitation_sum',
                          nbins=50,
                          title='Гистограмма распределения осадков',
                          labels={'precipitation_sum': 'Количество осадков (мм)'},
                          color_discrete_sequence=['#667eea'])
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Прогноз осадков")
    
    if st.session_state.model is not None:
        if st.button("🔮 Получить прогноз на 7 дней", use_container_width=True):
            with st.spinner("Получение прогноза..."):
                forecast = fetch_forecast(latitude, longitude)
                
                if forecast is not None:
                    # Делаем предсказания для каждого дня
                    predictions = []
                    probabilities = []
                    
                    for i in range(len(forecast)):
                        day_data = forecast.iloc[[i]]
                        pred, proba = predict(st.session_state.model, day_data)
                        predictions.append(pred)
                        probabilities.append(proba)
                    
                    forecast['prediction'] = predictions
                    forecast['probability'] = probabilities
                    
                    st.subheader("📅 Прогноз на неделю")
                    
                    # Создаем карточки для каждого дня
                    cols = st.columns(len(forecast))
                    
                    for i, (idx, row) in enumerate(forecast.iterrows()):
                        with cols[i]:
                            date = pd.to_datetime(row['time'])
                            
                            if row['prediction'] == 1:
                                icon = "☔" if row['probability'] > 0.7 else "🌦️"
                                status = "Ожидаются осадки"
                                color = "#667eea"
                            else:
                                icon = "☀️"
                                status = "Без осадков"
                                color = "#28a745"
                            
                            st.markdown(f"""
                            <div style="background: {color}10; padding: 1rem; border-radius: 15px; border: 2px solid {color};">
                                <div style="font-size: 2rem; text-align: center;">{icon}</div>
                                <h4 style="text-align: center;">{date.strftime('%d.%m')}</h4>
                                <p style="text-align: center; font-weight: bold;">{status}</p>
                                <p style="text-align: center;">{row['temperature_2m_max']:.0f}°C / {row['temperature_2m_min']:.0f}°C</p>
                                <p style="text-align: center;">Вероятность: {row['probability']:.1%}</p>
                            </div>
                            <br>
                            """, unsafe_allow_html=True)
                    
                    # Детальный прогноз
                    with st.expander("Детальная информация"):
                        st.dataframe(forecast, use_container_width=True)
                    
                    # График прогноза
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=forecast['time'],
                        y=forecast['temperature_2m_max'],
                        name='Макс температура',
                        line=dict(color='red', width=3)
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=forecast['time'],
                        y=forecast['temperature_2m_min'],
                        name='Мин температура',
                        line=dict(color='blue', width=3)
                    ))
                    
                    # Добавляем вероятности осадков
                    colors = ['#667eea' if p == 1 else '#28a745' for p in forecast['prediction']]
                    
                    fig.add_trace(go.Bar(
                        x=forecast['time'],
                        y=forecast['probability'] * 100,
                        name='Вероятность осадков',
                        yaxis='y2',
                        marker_color=colors,
                        opacity=0.6
                    ))
                    
                    fig.update_layout(
                        title='Прогноз на 7 дней',
                        xaxis_title='Дата',
                        yaxis_title='Температура (°C)',
                        yaxis2=dict(title='Вероятность осадков (%)', overlaying='y', side='right', range=[0, 100]),
                        hovermode='x unified',
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ Сначала обучите модель во вкладке 'Обучение модели'")

# Футер
st.markdown("""
<div class="footer">
    <p>WeatherWise © 2024 | Интеллектуальный прогноз осадков с использованием машинного обучения</p>
    <p style="font-size: 0.8rem; opacity: 0.7;">Данные предоставлены Open-Meteo.com</p>
</div>
""", unsafe_allow_html=True)

# Добавим функцию predict, которая была пропущена
def predict(model, df):
    """Предсказание для одного дня"""
    X = df[feature_cols]
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][1]
    return pred, proba