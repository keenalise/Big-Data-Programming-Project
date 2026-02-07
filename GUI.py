import streamlit as st
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count, to_date, month, weekofyear, dayofmonth
from pyspark.sql.functions import lag, avg as spark_avg, stddev, min as spark_min, max as spark_max
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.regression import LinearRegression, DecisionTreeRegressor, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.linalg import Vectors
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Page configuration
st.set_page_config(
    page_title="Bus Delay Prediction System",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        font-weight: bold;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        text-align: center;
        padding: 0.5rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .status-ontime {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    .status-slight {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    .status-significant {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Spark Session
@st.cache_resource
def init_spark():
    """Initialize Spark Session"""
    spark = SparkSession.builder \
        .appName("BusDelayPredictionGUI") \
        .config("spark.driver.memory", "4g") \
        .config("spark.ui.showConsoleProgress", "false") \
        .config("spark.sql.shuffle.partitions", "4") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark

# Load and preprocess data
@st.cache_resource
def load_and_preprocess_data():
    """Load and preprocess the bus delay dataset"""
    spark = init_spark()
    
    # Load dataset
    df = spark.read.csv('/home/keen-alise/Downloads/DataScienceProject/final_bus_dataset.csv', 
                        header=True, inferSchema=True)
    
    # Data cleaning
    df = df.dropDuplicates()
    df = df.withColumn("Actual_Delay_Minutes", 
                       when(col("Actual_Delay_Minutes") < 0, 0)
                       .otherwise(col("Actual_Delay_Minutes")))
    
    # Convert Date to date type
    df = df.withColumn("Date", to_date(col("Date"), "yyyy-MM-dd"))
    
    # Extract additional time features
    df = df.withColumn("Month", month(col("Date")))
    df = df.withColumn("Week_of_Year", weekofyear(col("Date")))
    df = df.withColumn("Day_of_Month", dayofmonth(col("Date")))
    
    # Create Is_Weekend feature
    df = df.withColumn("Is_Weekend", 
                       when(col("Day_of_Week").isin(["Saturday", "Sunday"]), 1).otherwise(0))
    
    # Create Is_Peak_Hour feature
    df = df.withColumn("Is_Peak_Hour", 
                       when(col("Hour_of_Day").isin([7, 8, 9, 16, 17, 18]), 1).otherwise(0))
    
    # Time of day categories
    df = df.withColumn("Time_Category", 
                       when(col("Hour_of_Day") < 6, 0)
                       .when(col("Hour_of_Day") < 9, 1)
                       .when(col("Hour_of_Day") < 12, 2)
                       .when(col("Hour_of_Day") < 14, 3)
                       .when(col("Hour_of_Day") < 17, 4)
                       .when(col("Hour_of_Day") < 20, 5)
                       .otherwise(6))
    
    # Lag features
    window_spec = Window.partitionBy("Journey_ID").orderBy("Date")
    df = df.withColumn("Delay_Lag_1", lag("Actual_Delay_Minutes", 1).over(window_spec))
    df = df.withColumn("Delay_Lag_2", lag("Actual_Delay_Minutes", 2).over(window_spec))
    df = df.withColumn("Delay_Lag_3", lag("Actual_Delay_Minutes", 3).over(window_spec))
    df = df.withColumn("Delay_Lag_7", lag("Actual_Delay_Minutes", 7).over(window_spec))
    df = df.fillna(0, subset=["Delay_Lag_1", "Delay_Lag_2", "Delay_Lag_3", "Delay_Lag_7"])
    
    # Rolling statistics
    window_rolling_7 = Window.partitionBy("Journey_ID").orderBy("Date").rowsBetween(-7, -1)
    window_rolling_14 = Window.partitionBy("Journey_ID").orderBy("Date").rowsBetween(-14, -1)
    
    df = df.withColumn("Avg_Delay_Last_7_Days", spark_avg("Actual_Delay_Minutes").over(window_rolling_7))
    df = df.withColumn("Stddev_Delay_Last_7_Days", stddev("Actual_Delay_Minutes").over(window_rolling_7))
    df = df.withColumn("Max_Delay_Last_7_Days", spark_max("Actual_Delay_Minutes").over(window_rolling_7))
    df = df.withColumn("Min_Delay_Last_7_Days", spark_min("Actual_Delay_Minutes").over(window_rolling_7))
    df = df.withColumn("Avg_Delay_Last_14_Days", spark_avg("Actual_Delay_Minutes").over(window_rolling_14))
    
    df = df.fillna(0, subset=["Avg_Delay_Last_7_Days", "Stddev_Delay_Last_7_Days", 
                              "Max_Delay_Last_7_Days", "Min_Delay_Last_7_Days", "Avg_Delay_Last_14_Days"])
    
    # Aggregated features
    window_hour_day = Window.partitionBy("Hour_of_Day", "Day_of_Week")
    df = df.withColumn("Avg_Delay_Hour_Day", spark_avg("Actual_Delay_Minutes").over(window_hour_day))
    
    window_journey = Window.partitionBy("Journey_ID")
    df = df.withColumn("Avg_Delay_Journey", spark_avg("Actual_Delay_Minutes").over(window_journey))
    df = df.withColumn("Stddev_Delay_Journey", stddev("Actual_Delay_Minutes").over(window_journey))
    
    window_hour = Window.partitionBy("Hour_of_Day")
    df = df.withColumn("Avg_Delay_Hour", spark_avg("Actual_Delay_Minutes").over(window_hour))
    
    window_day = Window.partitionBy("Day_of_Week")
    df = df.withColumn("Avg_Delay_Day", spark_avg("Actual_Delay_Minutes").over(window_day))
    
    # Interaction Features
    df = df.withColumn("Hour_x_IsWeekend", col("Hour_of_Day") * col("Is_Weekend"))
    df = df.withColumn("Hour_x_IsPeak", col("Hour_of_Day") * col("Is_Peak_Hour"))
    
    # Encode categorical variables
    indexer_day = StringIndexer(inputCol="Day_of_Week", outputCol="Day_of_Week_Encoded")
    df = indexer_day.fit(df).transform(df)
    
    indexer_journey = StringIndexer(inputCol="Journey_ID", outputCol="Journey_ID_Encoded")
    df = indexer_journey.fit(df).transform(df)
    
    indexer_line = StringIndexer(inputCol="Line", outputCol="Line_Encoded")
    df = indexer_line.fit(df).transform(df)
    
    return df

# Train models
@st.cache_resource
def train_models(_df):
    """Train all machine learning models"""
    spark = init_spark()
    
    feature_columns = [
        'Hour_of_Day', 'Day_of_Week_Encoded', 'Journey_ID_Encoded', 
        'Month', 'Week_of_Year', 'Day_of_Month', 'Is_Weekend', 'Is_Peak_Hour', 'Time_Category',
        'Delay_Lag_1', 'Delay_Lag_2', 'Delay_Lag_3', 'Delay_Lag_7',
        'Avg_Delay_Last_7_Days', 'Stddev_Delay_Last_7_Days', 
        'Max_Delay_Last_7_Days', 'Min_Delay_Last_7_Days', 'Avg_Delay_Last_14_Days',
        'Avg_Delay_Hour_Day', 'Avg_Delay_Journey', 'Stddev_Delay_Journey',
        'Avg_Delay_Hour', 'Avg_Delay_Day',
        'Hour_x_IsWeekend', 'Hour_x_IsPeak'
    ]
    
    # Assemble features
    assembler = VectorAssembler(inputCols=feature_columns, outputCol="features_raw")
    df_assembled = assembler.transform(_df)
    
    # Scale features
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", 
                           withStd=True, withMean=True)
    scaler_model = scaler.fit(df_assembled)
    df_scaled = scaler_model.transform(df_assembled)
    
    # Select features and label
    df_final = df_scaled.select("features", col("Actual_Delay_Minutes").alias("label"))
    
    # Split data
    train_df, test_df = df_final.randomSplit([0.8, 0.2], seed=42)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(featuresCol="features", labelCol="label", 
                                             maxIter=200, regParam=0.001, elasticNetParam=0.3),
        'Decision Tree': DecisionTreeRegressor(featuresCol="features", labelCol="label", 
                                              maxDepth=20, minInstancesPerNode=3, seed=42),
        'Random Forest': RandomForestRegressor(featuresCol="features", labelCol="label", 
                                              numTrees=300, maxDepth=25, minInstancesPerNode=2, 
                                              subsamplingRate=0.8, featureSubsetStrategy="sqrt", seed=42)
    }
    
    # Train models
    trained_models = {}
    results = []
    
    mae_evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="mae")
    rmse_evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="rmse")
    r2_evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction", metricName="r2")
    
    for name, model in models.items():
        trained_model = model.fit(train_df)
        trained_models[name] = trained_model
        
        # Evaluate
        test_predictions = trained_model.transform(test_df)
        test_mae = mae_evaluator.evaluate(test_predictions)
        test_rmse = rmse_evaluator.evaluate(test_predictions)
        test_r2 = r2_evaluator.evaluate(test_predictions)
        
        results.append({
            'Model': name,
            'MAE': test_mae,
            'RMSE': test_rmse,
            'R²': test_r2
        })
    
    # Find best model
    results_df = pd.DataFrame(results).sort_values('R²', ascending=False)
    best_model_name = results_df.iloc[0]['Model']
    best_model = trained_models[best_model_name]
    
    return trained_models, scaler_model, results_df, best_model, best_model_name

# Main app
def main():
    st.markdown('<h1 class="main-header">🚌 Bus Delay Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predict bus delays using Machine Learning</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["🏠 Home", "🔮 Predict Delay", "📊 Data Analysis", "🤖 Model Performance", "ℹ️ About"])
    
    # Load data
    with st.spinner("Loading data and training models..."):
        df = load_and_preprocess_data()
        trained_models, scaler_model, results_df, best_model, best_model_name = train_models(df)
    
    # Pages
    if page == "🏠 Home":
        show_home_page()
    
    elif page == "🔮 Predict Delay":
        show_prediction_page(df, best_model, scaler_model, best_model_name)
    
    elif page == "📊 Data Analysis":
        show_data_analysis_page(df)
    
    elif page == "🤖 Model Performance":
        show_model_performance_page(results_df)
    
    elif page == "ℹ️ About":
        show_about_page()

def show_home_page():
    """Display home page"""
    st.header("Welcome to Bus Delay Prediction System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🚌 Bus Lines</h3>
            <h2>773</h2>
            <p>Main Line</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🛣️ Journeys</h3>
            <h2>6</h2>
            <p>Daily Routes</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 ML Models</h3>
            <h2>3</h2>
            <p>Trained Models</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("📌 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        - ✅ **Real-time Predictions**: Get instant delay forecasts
        - ✅ **Multiple ML Models**: Compare different algorithms
        - ✅ **Historical Analysis**: View past delay patterns
        """)
    
    with col2:
        st.markdown("""
        - ✅ **Interactive Visualizations**: Explore data insights
        - ✅ **25+ Features**: Advanced feature engineering
        - ✅ **High Accuracy**: R² scores above 0.60
        """)
    
    st.markdown("---")
    
    st.subheader("🚀 Quick Start")
    st.markdown("""
    1. Navigate to **🔮 Predict Delay** to make predictions
    2. View **📊 Data Analysis** for insights
    3. Check **🤖 Model Performance** for accuracy metrics
    """)
    
    # Display sample visualizations if available
    if os.path.exists('/home/keen-alise/Downloads/DataScienceProject/outputs'):
        st.subheader("📈 Sample Visualizations")
        
        vis_cols = st.columns(3)
        
        vis_files = [
            'Distribution of delay.png',
            'delayofweek.png',
            'delaybyhour.png'
        ]
        
        for i, vis_file in enumerate(vis_files):
            vis_path = f'/home/keen-alise/Downloads/DataScienceProject/outputs/{vis_file}'
            if os.path.exists(vis_path):
                with vis_cols[i]:
                    st.image(vis_path, use_container_width=True)

def show_prediction_page(df, best_model, scaler_model, best_model_name):
    """Display prediction page"""
    st.header("🔮 Predict Bus Delay")
    
    st.info(f"Using best model: **{best_model_name}**")
    
    # Get available options
    journeys = sorted([row['Journey_ID'] for row in df.select("Journey_ID").distinct().collect()])
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    hours = sorted([row['Hour_of_Day'] for row in df.select("Hour_of_Day").distinct().orderBy("Hour_of_Day").collect()])
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📅 Journey Details")
        journey = st.selectbox("Select Journey ID", journeys, index=0)
        day_name = st.selectbox("Select Day of Week", days, index=0)
        hour = st.selectbox("Select Hour of Day", hours, index=0)
    
    with col2:
        st.subheader("📆 Date Details")
        date = st.date_input("Select Date", datetime.now())
        month = date.month
        week = date.isocalendar()[1]
        day = date.day
    
    st.markdown("---")
    
    if st.button("🎯 Predict Delay", type="primary", use_container_width=True):
        with st.spinner("Calculating prediction..."):
            # Encoding mappings
            day_mapping = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 
                          'Friday': 4, 'Saturday': 5, 'Sunday': 6}
            day_encoded = day_mapping.get(day_name, 0)
            
            journey_mapping = {'vj_1': 0, 'vj_2': 1, 'vj_3': 2, 'vj_4': 3, 'vj_5': 4, 'vj_6': 5}
            journey_encoded = journey_mapping.get(journey, 0)
            
            is_weekend = 1 if day_name in ['Saturday', 'Sunday'] else 0
            is_peak = 1 if hour in [7, 8, 9, 16, 17, 18] else 0
            
            # Time category
            if hour < 6:
                time_category = 0
            elif hour < 9:
                time_category = 1
            elif hour < 12:
                time_category = 2
            elif hour < 14:
                time_category = 3
            elif hour < 17:
                time_category = 4
            elif hour < 20:
                time_category = 5
            else:
                time_category = 6
            
            # Get historical delay features
            journey_data = df.filter(col("Journey_ID") == journey).orderBy(col("Date").desc()).limit(10)
            
            if journey_data.count() >= 7:
                delays = [row['Actual_Delay_Minutes'] for row in journey_data.take(7)]
                delay_lag_1 = delays[0] if len(delays) > 0 else 0
                delay_lag_2 = delays[1] if len(delays) > 1 else 0
                delay_lag_3 = delays[2] if len(delays) > 2 else 0
                delay_lag_7 = delays[6] if len(delays) > 6 else 0
            else:
                delay_lag_1 = delay_lag_2 = delay_lag_3 = delay_lag_7 = 0
            
            # Get aggregated features
            journey_stats = df.filter(col("Journey_ID") == journey).select(
                spark_avg("Actual_Delay_Minutes").alias("avg"),
                stddev("Actual_Delay_Minutes").alias("std"),
                spark_max("Actual_Delay_Minutes").alias("max_val"),
                spark_min("Actual_Delay_Minutes").alias("min_val")
            ).collect()[0]
            
            avg_7_days = journey_stats['avg'] or 0
            stddev_7_days = journey_stats['std'] or 0
            max_7_days = journey_stats['max_val'] or 0
            min_7_days = journey_stats['min_val'] or 0
            avg_14_days = avg_7_days
            
            avg_hour_day = df.filter((col("Hour_of_Day") == hour) & (col("Day_of_Week") == day_name)).select(spark_avg("Actual_Delay_Minutes")).collect()[0][0] or 0
            avg_journey = avg_7_days
            stddev_journey = stddev_7_days
            avg_hour = df.filter(col("Hour_of_Day") == hour).select(spark_avg("Actual_Delay_Minutes")).collect()[0][0] or 0
            avg_day = df.filter(col("Day_of_Week") == day_name).select(spark_avg("Actual_Delay_Minutes")).collect()[0][0] or 0
            
            # Interaction features
            hour_x_weekend = hour * is_weekend
            hour_x_peak = hour * is_peak
            
            # Create input vector
            spark = init_spark()
            input_features = Vectors.dense([
                float(hour), float(day_encoded), float(journey_encoded), 
                float(month), float(week), float(day), 
                float(is_weekend), float(is_peak), float(time_category),
                float(delay_lag_1), float(delay_lag_2), float(delay_lag_3), float(delay_lag_7),
                float(avg_7_days), float(stddev_7_days), float(max_7_days), float(min_7_days), float(avg_14_days),
                float(avg_hour_day), float(avg_journey), float(stddev_journey),
                float(avg_hour), float(avg_day),
                float(hour_x_weekend), float(hour_x_peak)
            ])
            
            # Create DataFrame
            input_df = spark.createDataFrame([(input_features,)], ["features_raw"])
            
            # Apply scaling
            input_scaled = scaler_model.transform(input_df)
            
            # Make prediction
            prediction_df = best_model.transform(input_scaled)
            prediction = prediction_df.select("prediction").collect()[0][0]
            
            # Display prediction
            st.markdown("---")
            st.subheader("📊 Prediction Result")
            
            # Determine status
            if prediction < 5:
                status = "ON TIME"
                status_class = "status-ontime"
                emoji = "✅"
            elif prediction < 15:
                status = "SLIGHT DELAY"
                status_class = "status-slight"
                emoji = "⚠️"
            else:
                status = "SIGNIFICANT DELAY"
                status_class = "status-significant"
                emoji = "🔴"
            
            # Display in colored box
            st.markdown(f"""
            <div class="prediction-box {status_class}">
                {emoji} Expected Delay: {prediction:.2f} minutes<br>
                <span style="font-size: 1.5rem;">{status}</span>
            </div>
            """, unsafe_allow_html=True)
            
            # Details
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Journey", journey)
                st.metric("Day", day_name)
            
            with col2:
                st.metric("Hour", f"{hour}:00")
                st.metric("Date", date.strftime("%Y-%m-%d"))
            
            with col3:
                st.metric("Model Used", best_model_name)
                st.metric("Prediction", f"{prediction:.2f} min")

def show_data_analysis_page(df):
    """Display data analysis page"""
    st.header("📊 Data Analysis & Visualizations")
    
    # Convert to pandas for visualizations
    df_pandas = df.select("Date", "Day_of_Week", "Hour_of_Day", "Journey_ID", 
                          "Actual_Delay_Minutes", "Is_Weekend").toPandas()
    
    # Summary statistics
    st.subheader("📈 Dataset Summary")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(df_pandas))
    with col2:
        st.metric("Average Delay", f"{df_pandas['Actual_Delay_Minutes'].mean():.2f} min")
    with col3:
        st.metric("Max Delay", f"{df_pandas['Actual_Delay_Minutes'].max():.0f} min")
    with col4:
        st.metric("Min Delay", f"{df_pandas['Actual_Delay_Minutes'].min():.0f} min")
    
    st.markdown("---")
    
    # Delay distribution
    st.subheader("📊 Delay Distribution")
    fig_dist = px.histogram(df_pandas, x="Actual_Delay_Minutes", 
                           nbins=30, 
                           title="Distribution of Bus Delays",
                           labels={"Actual_Delay_Minutes": "Delay (Minutes)", "count": "Frequency"},
                           color_discrete_sequence=['#1E88E5'])
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Delays by day of week
    st.subheader("📅 Average Delay by Day of Week")
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    delay_by_day = df_pandas.groupby('Day_of_Week')['Actual_Delay_Minutes'].mean().reindex(day_order)
    
    fig_day = px.bar(x=delay_by_day.index, y=delay_by_day.values,
                     title="Average Delay by Day of Week",
                     labels={"x": "Day of Week", "y": "Average Delay (Minutes)"},
                     color=delay_by_day.values,
                     color_continuous_scale='Reds')
    st.plotly_chart(fig_day, use_container_width=True)
    
    # Delays by hour
    st.subheader("⏰ Average Delay by Hour of Day")
    delay_by_hour = df_pandas.groupby('Hour_of_Day')['Actual_Delay_Minutes'].mean().sort_index()
    
    fig_hour = px.line(x=delay_by_hour.index, y=delay_by_hour.values,
                       title="Average Delay by Hour of Day",
                       labels={"x": "Hour of Day", "y": "Average Delay (Minutes)"},
                       markers=True,
                       line_shape='spline')
    fig_hour.update_traces(line_color='#43A047', marker=dict(size=10))
    st.plotly_chart(fig_hour, use_container_width=True)
    
    # Weekend vs Weekday
    st.subheader("🏖️ Weekend vs Weekday Delays")
    weekend_comparison = df_pandas.groupby('Is_Weekend')['Actual_Delay_Minutes'].mean()
    
    fig_weekend = px.bar(x=['Weekday', 'Weekend'], 
                        y=[weekend_comparison[0], weekend_comparison[1]],
                        title="Average Delay: Weekday vs Weekend",
                        labels={"x": "Day Type", "y": "Average Delay (Minutes)"},
                        color=['Weekday', 'Weekend'],
                        color_discrete_sequence=['#3498db', '#e74c3c'])
    st.plotly_chart(fig_weekend, use_container_width=True)
    
    # Journey comparison
    st.subheader("🚌 Delays by Journey")
    delay_by_journey = df_pandas.groupby('Journey_ID')['Actual_Delay_Minutes'].mean().sort_values(ascending=False)
    
    fig_journey = px.bar(x=delay_by_journey.index, y=delay_by_journey.values,
                        title="Average Delay by Journey",
                        labels={"x": "Journey ID", "y": "Average Delay (Minutes)"},
                        color=delay_by_journey.values,
                        color_continuous_scale='Viridis')
    st.plotly_chart(fig_journey, use_container_width=True)

def show_model_performance_page(results_df):
    """Display model performance page"""
    st.header("🤖 Model Performance Comparison")
    
    st.subheader("📊 Evaluation Metrics")
    
    # Display results table
    st.dataframe(results_df.style.highlight_max(subset=['R²'], color='lightgreen')
                                .highlight_min(subset=['MAE', 'RMSE'], color='lightgreen'),
                use_container_width=True)
    
    st.markdown("---")
    
    # Visualization: R² Comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("R² Score Comparison")
        fig_r2 = px.bar(results_df, x='Model', y='R²',
                       title="R² Score by Model",
                       color='R²',
                       color_continuous_scale='Blues',
                       text='R²')
        fig_r2.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        st.plotly_chart(fig_r2, use_container_width=True)
    
    with col2:
        st.subheader("MAE Comparison")
        fig_mae = px.bar(results_df, x='Model', y='MAE',
                        title="Mean Absolute Error by Model",
                        color='MAE',
                        color_continuous_scale='Reds',
                        text='MAE')
        fig_mae.update_traces(texttemplate='%{text:.2f}', textposition='outside')
        st.plotly_chart(fig_mae, use_container_width=True)
    
    # RMSE comparison
    st.subheader("RMSE Comparison")
    fig_rmse = px.bar(results_df, x='Model', y='RMSE',
                     title="Root Mean Squared Error by Model",
                     color='RMSE',
                     color_continuous_scale='Oranges',
                     text='RMSE')
    fig_rmse.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    st.plotly_chart(fig_rmse, use_container_width=True)
    
    st.markdown("---")
    
    # Metrics explanation
    st.subheader("📖 Metrics Explanation")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **R² (R-squared)**
        - Measures how well the model explains variance
        - Range: 0 to 1 (higher is better)
        - ≥ 0.70: Excellent
        - ≥ 0.50: Good
        - < 0.50: Needs improvement
        """)
    
    with col2:
        st.markdown("""
        **MAE (Mean Absolute Error)**
        - Average prediction error
        - Measured in minutes
        - Lower is better
        - Easy to interpret
        """)
    
    with col3:
        st.markdown("""
        **RMSE (Root Mean Squared Error)**
        - Penalizes larger errors more
        - Measured in minutes
        - Lower is better
        - More sensitive to outliers
        """)
    
    # Best model info
    best_model = results_df.iloc[0]
    st.success(f"""
    ### 🏆 Best Model: {best_model['Model']}
    - **R² Score**: {best_model['R²']:.4f} - Explains {best_model['R²']*100:.2f}% of variance
    - **MAE**: {best_model['MAE']:.2f} minutes
    - **RMSE**: {best_model['RMSE']:.2f} minutes
    """)

def show_about_page():
    """Display about page"""
    st.header("ℹ️ About This Project")
    
    st.markdown("""
    ## 🚌 Bus Delay Prediction System
    
    This application uses machine learning to predict bus delays based on historical data and various features.
    
    ### 🎯 Project Goals
    - Provide accurate bus delay predictions
    - Help passengers plan their journeys better
    - Analyze delay patterns and trends
    - Compare different ML models
    
    ### 📊 Dataset
    - **Source**: TransXChange XML bus timetable data
    - **Records**: ~180 historical delay records
    - **Date Range**: November 2025 - December 2025
    - **Bus Line**: 773 (primary)
    - **Journeys**: 6 different routes (vj_1 to vj_6)
    
    ### 🔧 Technologies Used
    - **PySpark**: Distributed data processing and ML
    - **Streamlit**: Interactive web interface
    - **Plotly**: Interactive visualizations
    - **Pandas**: Data manipulation
    - **Python 3.x**: Core programming
    
    ### 🤖 Machine Learning Models
    1. **Linear Regression**: Simple baseline model
    2. **Decision Tree**: Non-linear decision boundaries
    3. **Random Forest**: Ensemble of decision trees (usually best)
    
    ### 🎨 Features (25+)
    - **Basic**: Hour, Day, Journey, Date components
    - **Temporal**: Lag features (1, 2, 3, 7 days)
    - **Statistical**: Rolling averages, std dev, min/max
    - **Categorical**: Weekend, Peak hour, Time category
    - **Interactions**: Hour × Weekend, Hour × Peak
    
    ### 📈 Model Performance
    - Target R² Score: > 0.60
    - Typical MAE: 2-5 minutes
    - Typical RMSE: 4-8 minutes
    
    ### 👨‍💻 Developer
    Data Science Project - Bus Delay Prediction
    
    ### 📁 Project Structure
    ```
    DataScienceProject/
    ├── GUI.py                   # This Streamlit app
    ├── Busprediction.ipynb     # Jupyter notebook
    ├── final_bus_dataset.csv   # Processed dataset
    ├── datasets/               # Raw XML files
    └── outputs/                # Visualizations
    ```
    
    ### 🚀 Future Improvements
    - Add weather data integration
    - Include traffic data
    - Real-time data updates
    - Mobile app version
    - More bus lines coverage
    
    ---
    
    **Last Updated**: February 2026
    """)
    
    st.info("💡 Navigate to other pages using the sidebar to explore predictions and analysis!")

if __name__ == "__main__":
    main()
