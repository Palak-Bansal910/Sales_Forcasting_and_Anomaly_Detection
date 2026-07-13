# 📈 End-to-End Sales Forecasting & Demand Intelligence System

## 📌 Project Overview

This project presents a complete end-to-end sales forecasting pipeline using historical Superstore sales data. It combines classical time series forecasting, machine learning, anomaly detection, customer segmentation, and an interactive dashboard to provide actionable business insights for inventory planning and demand forecasting.

The project was developed as part of an AI/Data Science internship.

---

## 🎯 Objectives

- Forecast future sales using multiple forecasting models.
- Compare forecasting performance using evaluation metrics.
- Identify seasonal sales patterns and long-term trends.
- Forecast sales at product category and regional levels.
- Detect anomalous sales behavior.
- Segment customers using clustering techniques.
- Build an interactive Streamlit dashboard for business users.

---

## 📂 Dataset

### Primary Dataset
- Superstore Sales Dataset (`train.csv`)

### Secondary Dataset
- Video Game Sales Dataset (`vgsales.csv`)

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Statsmodels
- Prophet
- XGBoost
- Streamlit
- Plotly

---

## 📋 Project Workflow

### Task 1 – Data Preprocessing & Exploratory Data Analysis

- Data loading
- Missing value handling
- Date preprocessing
- Feature engineering
- Business KPI analysis
- Revenue analysis
- Shipping analysis
- Monthly and yearly sales analysis

---

### Task 2 – Time Series Analysis

- Monthly aggregation
- Trend visualization
- Seasonal decomposition
- Augmented Dickey-Fuller (ADF) Test
- Stationarity analysis
- Differencing

---

### Task 3 – Sales Forecasting

Implemented and compared:

- SARIMA
- Prophet
- XGBoost

Evaluation Metrics:

- MAE
- RMSE
- MAPE

---

### Task 4 – Category & Region Forecasting

Forecasts generated for:

- Furniture
- Technology
- Office Supplies
- East Region
- West Region

Comparison of future sales growth across different business segments.

---

### Task 5 – Anomaly Detection

- Isolation Forest
- Detection of unusual sales transactions
- Visualization of anomalies

---

### Task 6 – Customer Segmentation

- Feature preparation
- K-Means Clustering
- Customer group identification
- Cluster visualization

---

### Task 7 – Interactive Dashboard

Developed using Streamlit.

Dashboard includes:

- Sales KPIs
- Monthly trends
- Forecast visualization
- Regional performance
- Product category analysis
- Customer segmentation
- Anomaly detection

---

## 📊 Machine Learning Models

| Model | Purpose |
|--------|---------|
| SARIMA | Classical Time Series Forecasting |
| Prophet | Seasonality & Trend Forecasting |
| XGBoost | Machine Learning Forecasting |
| Isolation Forest | Anomaly Detection |
| K-Means | Customer Segmentation |

---

## 📈 Evaluation Metrics

The forecasting models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

The best-performing model was selected based on these evaluation metrics.

---

## 📁 Project Structure

```
Sales-Forecasting-System/
│
├── data/
│   ├── train.csv
│   └── vgsales.csv
│
├
│-- analysis.ipynb
│
├── app.py
├── requirements.txt
├── README.md
└── charts/
    ├── forecast_plots/
    ├── anomaly_detection/
    └── clustering/
```

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Sales_Forecasting_and_Anolmaly_Detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Streamlit dashboard

```bash
streamlit run app.py
```

---

## 📊 Results

- Successfully analyzed historical sales trends.
- Identified strong seasonal patterns.
- Built multiple forecasting models.
- Compared forecasting performance.
- Forecasted sales for categories and regions.
- Detected unusual sales transactions.
- Segmented customers using K-Means clustering.
- Developed an interactive business dashboard.

---

## 🚀 Future Improvements

- Integrate real-time sales data.
- Deploy forecasting models using cloud services.
- Implement automated model retraining.
- Add deep learning models such as LSTM.
- Integrate inventory optimization recommendations.

---

## 👨‍💻 Author

**Palak Bansal**

B.Tech Computer Science Engineering & Applied Mathematics

AI | Machine Learning | Data Science | Time Series Forecasting

---

## 📜 License

This project is developed for educational and internship purposes.