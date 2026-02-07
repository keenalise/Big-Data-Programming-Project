# Bus Delay Prediction System

A machine learning project that predicts bus delays using PySpark and various regression models. This system analyzes historical bus data to forecast potential delays based on multiple factors including time of day, day of week, and historical patterns.

## 📋 Project Overview

This project implements a comprehensive bus delay prediction system using real-world bus schedule data. The system processes TransXChange XML timetable data and applies multiple machine learning algorithms to predict bus delays with high accuracy.

### Key Features
- **Data Processing**: Converts XML timetable data to structured CSV format
- **Feature Engineering**: Creates 25+ advanced features including lag features, rolling statistics, and interaction terms
- **Multiple ML Models**: Implements and compares Linear Regression, Decision Tree, Random Forest, and Gradient Boosting
- **Interactive Predictions**: Provides a user-friendly interface for real-time delay predictions
- **Comprehensive Visualizations**: Generates insightful charts and graphs for data analysis

## 📊 Dataset

### Source Files
- **Timetable Data**: 23 XML files in `datasets/` folder (TransXChange format)
- **Processed Data**: `final_bus_dataset.csv` containing historical delay records
- **Features**: Date, Day of Week, Journey ID, Line, Scheduled Departure, Hour of Day, Actual Delay Minutes

### Dataset Statistics
- **Size**: ~180 records
- **Date Range**: November 2025 - December 2025
- **Bus Lines**: Line 773 (primary), plus N12, N20, N30, N31, N32, N44, N49, N50, N53, N63, N65, N70, N71, N72, N73, N75
- **Journey IDs**: 6 different journeys (vj_1 to vj_6)
- **Time Coverage**: Hourly intervals from 8:00 to 18:00

## 🔧 Technologies Used

- **Apache PySpark** - Distributed data processing and machine learning
- **Python 3.x** - Core programming language
- **Pandas** - Data manipulation for visualizations
- **Matplotlib & Seaborn** - Data visualization
- **PySpark MLlib** - Machine learning algorithms

## 🚀 Getting Started

### Prerequisites

```bash
# Install required packages
pip install pyspark pandas matplotlib seaborn
```

### Running the Project

1. **Clone or navigate to the project directory**
   ```bash
   cd /path/to/DataScienceProject
   ```

2. **Open the Jupyter notebook**
   ```bash
   jupyter notebook Busprediction.ipynb
   ```

3. **Run all cells sequentially** to:
   - Load and clean the data
   - Engineer features
   - Generate visualizations
   - Train models
   - Make predictions

## 📁 Project Structure

```
DataScienceProject/
├── Busprediction.ipynb          # Main analysis notebook
├── fileconvert.py               # XML to CSV converter
├── final_bus_dataset.csv        # Processed dataset
├── final_bus.csv                # Alternative dataset format
├── final.xml                    # Sample XML timetable
├── timetable_converted.csv      # Converted timetable data
├── Untitled.ipynb 
|── Readme.md  
|            # Additional notebook
├── datasets/                    # Raw XML timetable files
│   ├── PVRN_773_*.xml
│   ├── PVRN_N12_*.xml
│   └── ... (23 XML files total)
└── outputs/                     # Generated visualizations
    ├── delaybyhour.png
    ├── delayofweek.png
    ├── Distribution of delay.png
    ├── featurecorrelationheatmap.png
    └── weekendvsweekday.png
```

## 🎯 Features Engineering

The system creates 25+ features categorized as:

### Basic Features
- Hour of Day
- Day of Week (Encoded)
- Journey ID (Encoded)
- Month, Week of Year, Day of Month
- Is Weekend (Binary)
- Is Peak Hour (Binary)
- Time Category (0-6)

### Historical Features (Lag Features)
- Delay Lag 1, 2, 3, 7 days

### Rolling Statistics
- Average Delay Last 7/14 Days
- Standard Deviation Last 7 Days
- Max/Min Delay Last 7 Days

### Aggregated Features
- Average Delay by Hour & Day combination
- Average Delay by Journey
- Average Delay by Hour
- Average Delay by Day of Week

### Interaction Features
- Hour × Is Weekend
- Hour × Is Peak Hour

## 🤖 Machine Learning Models

### Models Implemented

1. **Linear Regression**
   - MaxIter: 200
   - RegParam: 0.001
   - ElasticNet: 0.3

2. **Decision Tree Regressor**
   - Max Depth: 20
   - Min Instances Per Node: 3

3. **Random Forest Regressor**
   - Number of Trees: 300
   - Max Depth: 25
   - Min Instances Per Node: 2
   - Subsampling Rate: 0.8

4. **Gradient Boosting Trees** (Optional)
   - Max Iterations: 100
   - Max Depth: 10
   - Step Size: 0.05

### Evaluation Metrics
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R²** (Coefficient of Determination)

## 📈 Visualizations

The project generates five key visualizations saved in the `outputs/` folder:

1. **Distribution of delay.png** - Histogram and box plot showing delay distribution
2. **delayofweek.png** - Bar chart of average delays by day of week
3. **delaybyhour.png** - Line plot showing delay patterns throughout the day
4. **featurecorrelationheatmap.png** - Correlation matrix of features
5. **weekendvsweekday.png** - Comparison of weekend vs weekday delays

## 🎯 Model Performance

The models are evaluated on a 80-20 train-test split:

- **Best Model**: Random Forest Regressor
- **Target R² Score**: > 0.60
- **Typical MAE**: 2-5 minutes
- **Typical RMSE**: 4-8 minutes

### Performance Interpretation
- **R² ≥ 0.70**: Excellent performance
- **R² ≥ 0.50**: Good performance
- **R² < 0.50**: Needs improvement

## 💡 Interactive Prediction System

The notebook includes an interactive prediction interface that allows users to:

1. Select a journey ID (vj_1 to vj_6)
2. Choose day of week
3. Enter hour of day
4. Specify date details (month, week, day)

The system then predicts the expected delay and provides:
- ✅ **ON TIME** (< 5 minutes)
- ⚠️ **SLIGHT DELAY** (5-15 minutes)
- 🔴 **SIGNIFICANT DELAY** (> 15 minutes)

## 📝 Data Preprocessing Steps

1. **Data Loading**: Read CSV with proper schema inference
2. **Data Cleaning**: 
   - Remove duplicates
   - Handle missing values
   - Convert negative delays to 0
3. **Feature Engineering**: Create 25+ derived features
4. **Feature Scaling**: StandardScaler with mean centering
5. **Train-Test Split**: 80-20 ratio with random seed

## 🔍 Key Insights

Based on the analysis:
- Bus delays show clear patterns based on time of day
- Peak hours (7-9 AM, 4-6 PM) tend to have higher delays
- Historical delay patterns are strong predictors of future delays
- Weekend delays differ significantly from weekday patterns
- Specific journeys have characteristic delay profiles

## 🤝 Contributing

This is an academic/research project. For improvements or suggestions:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Contact

For questions or collaborations, please reach out through the project repository.

## 📜 License

This project is available for educational and research purposes.

## 🙏 Acknowledgments

- TransXChange format for UK public transport timetables
- Apache Spark community for excellent documentation
- Bus service data providers

---

**Last Updated**: February 2026
