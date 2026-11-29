# ⚡ AI-Based Household Electricity Consumption Forecasting System

An end-to-end **Data Science, Machine Learning and Interactive Dashboard Development** project designed to analyze historical household electricity consumption, develop predictive models, and forecast hourly energy usage through data-driven techniques.

The system combines a complete Python-based machine-learning pipeline with a modern, responsive **Energy Intelligence Dashboard**, transforming raw electricity measurements into analytical insights, model evaluations, and interactive forecasting visualizations.

The project focuses on two major development areas:

- **Backend – Data Science & Machine Learning:** Data preprocessing, exploratory data analysis, feature engineering, regression models, model evaluation, feature importance and electricity consumption forecasting.
- **Frontend – Interactive Dashboard Development:** A custom dark-themed user interface, responsive layouts, dynamic visualizations, interactive data filtering, KPI cards, and analytical screens built with Streamlit, Plotly and CSS.

---

## 📌 Project Overview

Understanding household electricity consumption is important for identifying usage patterns, analyzing energy demand and supporting data-driven energy management.

This project explores how historical electricity measurements can be transformed into structured datasets and used to develop machine-learning models for hourly energy consumption forecasting.

The backend implements the complete machine-learning workflow, from raw data processing to predictive model development and evaluation.

The frontend provides an interactive platform where users can explore consumption trends, compare machine-learning models, understand feature importance and analyze actual versus predicted electricity consumption.

The final application brings together data science, machine learning and modern dashboard development in one integrated system.

## 🎯 Project Objectives

- Analyze historical household electricity consumption patterns.
- Process and transform large-scale minute-level electricity measurements.
- Perform exploratory data analysis and statistical investigation.
- Develop meaningful temporal and historical predictive features.
- Implement and compare multiple machine-learning regression algorithms.
- Evaluate model performance using standard regression metrics.
- Analyze feature importance and model behavior.
- Generate next-hour electricity consumption forecasts.
- Develop a professional, responsive analytics dashboard.
- Present machine-learning results through interactive visualizations and data-driven insights.

---

# 🧠 PART 1 — BACKEND DEVELOPMENT: DATA SCIENCE & MACHINE LEARNING

The backend is the core analytical component of the project. It processes historical electricity consumption data, develops predictive features, trains machine-learning models and generates forecasting results.

## 1. Data Collection and Preprocessing

**Dataset:** Individual Household Electric Power Consumption

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

The dataset contains approximately 2 million minute-level electricity measurements collected from a household between December 2006 and November 2010.

### Data preprocessing operations

- Loading and inspecting raw electricity measurements.
- Handling missing and invalid measurement values.
- Converting date and time fields into timestamps.
- Removing duplicate timestamps.
- Sorting observations chronologically.
- Converting measurement columns into numeric values.
- Aggregating minute-level measurements into hourly records.
- Applying a minimum valid-reading threshold to hourly observations.
- Calculating hourly energy consumption in kWh.

After preprocessing, the system generated **34,151 quality-filtered hourly observations**.

## 2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand electricity consumption characteristics and identify meaningful patterns.

### Analytical areas

- Overall electricity consumption trends.
- Hourly consumption patterns.
- Daily consumption trends.
- Weekly consumption patterns.
- Monthly consumption variations.
- Consumption distribution analysis.
- Statistical summaries.
- Correlation analysis between electrical measurements.

### Generated analytical visualizations

- Electricity consumption over time.
- Average consumption by hour.
- Consumption by weekday.
- Monthly consumption trends.
- Consumption distribution.
- Consumption boxplot.
- Correlation heatmap.
- Daily consumption trends.

These analyses help identify variations in household electricity demand across different hours and calendar periods.

## 3. Feature Engineering

Feature engineering was implemented to extract useful temporal and historical information for machine-learning models.

A total of **16 predictive features** were developed.

### Time-based features

- Hour
- Day
- DayOfWeek
- Month
- Year
- IsWeekend

### Lag features

- Lag_1
- Lag_2
- Lag_3
- Lag_24
- Lag_48
- Lag_168

### Rolling statistical features

- Rolling_Mean_3
- Rolling_Mean_24
- Rolling_Mean_168
- Rolling_Std_24

These features capture short-term consumption behavior, daily and weekly patterns, historical trends and recent consumption variability.

To reduce data leakage, lag features use previous observations, while rolling statistics are calculated using shifted historical consumption values.

## 4. Machine Learning Model Development

Three supervised machine-learning regression algorithms were implemented and compared.

| Algorithm | Implementation |
|---|---|
| Linear Regression | Baseline regression model for learning linear relationships between predictive features and electricity consumption. |
| Random Forest Regressor | Ensemble learning algorithm using multiple decision trees to capture nonlinear relationships. |
| Gradient Boosting Regressor | Sequential ensemble learning algorithm that builds decision trees to improve prediction performance. |

### Training and testing strategy

The engineered dataset was divided chronologically:

- Training data: 27,186 observations (approximately 80%).
- Testing data: 6,797 observations (approximately 20%).

A chronological split was used instead of random shuffling to preserve the time-series order and evaluate the models on later observations.

## 5. Model Evaluation and Performance Comparison

The models were evaluated using three standard regression metrics.

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted consumption.
- **Root Mean Squared Error (RMSE):** Measures prediction error while giving greater weight to larger errors.
- **R² Score:** Measures how much variation in the target variable is explained by the model.

### Model Performance Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Gradient Boosting | **0.3406** | **0.4834** | **0.5772** |
| Random Forest | 0.3447 | 0.4928 | 0.5607 |
| Linear Regression | 0.3686 | 0.5177 | 0.5150 |

<ins>Best-performing model: Gradient Boosting Regressor</ins>

Gradient Boosting achieved the lowest MAE and RMSE and the highest R² score among the three evaluated models.

The results demonstrate that historical consumption and temporal information provide useful signals for predicting hourly electricity usage.

## 6. Feature Importance Analysis

Feature importance analysis was performed using the trained Random Forest and Gradient Boosting models.

This analysis identifies which predictive features contribute most to the models' forecasting decisions.

### Key findings

- Previous-hour consumption (Lag_1) was the most influential feature in both models.
- Hour of the day was the second most important feature.
- Previous-week consumption (Lag_168) also contributed significantly.
- Historical consumption patterns provided stronger predictive information than several calendar-based features.

Feature importance provides an additional way to understand the behavior of the trained machine-learning models.

## 7. Electricity Consumption Forecasting

The trained Gradient Boosting model was saved as the best-performing model.

The prediction module:

- Loads historical hourly consumption data.
- Loads the trained best-performing model.
- Constructs the required temporal, lag and rolling statistical features.
- Generates a forecast for the next hour.
- Compares the predicted consumption with historical average consumption.

The system also stores test-set predictions from all three trained models for comparative prediction analysis.

**Implemented forecasting capability:** One-step-ahead, next-hour electricity consumption prediction.

---

# 🎨 PART 2 — FRONTEND DEVELOPMENT: ENERGY INTELLIGENCE DASHBOARD

A dedicated frontend experience was developed to present the machine-learning pipeline outputs through a modern and interactive analytics interface.

Rather than presenting results as ordinary Python outputs or static reports, the project includes a custom-designed **Energy Intelligence Dashboard** that makes electricity consumption analysis and forecasting results easier to explore and understand.

The dashboard was developed using Streamlit, Plotly and custom CSS, with a focus on professional visual presentation, usability, responsiveness and data-driven interactivity.

## 1. UI/UX Design and Visual Identity

The dashboard follows a custom **Dark Energy Intelligence** design theme.

### Design characteristics

- Modern dark-themed interface.
- Navy and deep-blue background palette.
- Cyan and blue highlights for analytical visualizations.
- Purple, orange and teal accents for KPI cards.
- Gradient effects and subtle visual glows.
- Rounded dashboard cards and refined borders.
- Consistent typography and spacing.
- Custom sidebar branding and navigation.
- Clear visual hierarchy for headings, metrics and charts.

The interface uses a consistent design language across all five dashboard screens.

### Dashboard branding

The application uses the **Energy Intelligence** identity, featuring a lightning-based visual theme that represents electricity consumption, energy analytics and forecasting.

Custom CSS and inline SVG artwork are used to enhance the dashboard's visual appearance.

## 2. Responsive Frontend Layout

The dashboard was designed to adapt to different screen sizes rather than relying on a fixed desktop layout.

### Responsive implementation

- Flexible dashboard containers.
- Responsive KPI card grids.
- Adaptive chart layouts.
- Sidebar navigation with collapsible behavior.
- Responsive date-range controls.
- Mobile-friendly layout adjustments.
- Horizontal overflow handling.
- Responsive Plotly chart rendering.

CSS media queries are used at multiple viewport breakpoints to adjust the dashboard layout.

The KPI layout adapts from four columns to two and then one column as the available screen width decreases. Chart sections also stack vertically on narrower screens.

## 3. Interactive Sidebar Navigation

A custom sidebar provides navigation across the five main dashboard modules.

### Navigation sections

1. Overview
2. Consumption Analysis
3. Model Performance
4. Feature Importance
5. Prediction Analysis

The sidebar includes custom branding, navigation styling and decorative energy-themed SVG artwork.

Users can move between analytical sections without opening separate applications.

## 4. Dynamic KPI Cards and Data Visualization

The dashboard uses data-driven KPI cards and interactive Plotly charts to present electricity consumption information.

### KPI cards

The Overview screen includes:

- Total Energy Consumption.
- Average Hourly Consumption.
- Maximum Hourly Consumption.
- Total Data Points.

The KPI values are calculated from the selected consumption dataset rather than being hardcoded.

The cards use individual accent colors, styled icons and dynamically generated sparkline visualizations.

### Interactive Plotly visualizations

The dashboard includes:

- Interactive time-series charts.
- Daily consumption bar charts.
- Average hourly consumption charts.
- Model comparison charts.
- Feature importance bar charts.
- Actual-versus-predicted charts.
- Prediction error distributions.
- Prediction error over time.

Plotly provides interactive chart capabilities such as hover information, zooming, panning and resetting the chart view.

## 5. Interactive Date-Range Filtering

A global date-range selector allows users to explore electricity consumption over different historical periods.

The selected date range dynamically updates:

- Overview KPI values.
- Hourly consumption trends.
- Daily consumption summaries.
- Weekly consumption totals.
- Consumption distribution.
- Average hourly patterns.
- Day-of-week analysis.
- Prediction analysis results.

The final selected date is included in the filtering range.

Model performance and feature importance display the saved model evaluation and feature analysis results independently of the global date filter.

## 6. Five Dashboard Modules

### 1. Overview Dashboard

Provides a high-level summary of household electricity consumption.

**Features:**

- Total energy consumption.
- Average hourly consumption.
- Maximum hourly consumption.
- Total data points.
- Electricity consumption over time.
- Daily energy consumption.
- Average consumption by hour.
- Dynamic KPI cards and sparklines.

<ins>Purpose:</ins> Give users an immediate understanding of the selected household electricity consumption period.

### 2. Consumption Analysis

Provides a more detailed investigation of historical electricity consumption patterns.

**Features:**

- Hourly consumption trends.
- Daily consumption statistics.
- Weekly energy consumption.
- Consumption distribution.
- Average hourly consumption patterns.
- Consumption by day of the week.
- Detailed daily statistics table.

<ins>Purpose:</ins> Help users explore consumption behavior at different time intervals.

### 3. Model Performance

Presents the evaluation results of the three trained machine-learning models.

**Features:**

- Model evaluation results table.
- MAE comparison chart.
- RMSE comparison chart.
- R² score comparison.
- Best-performing model identification.
- Best model MAE display.

<ins>Purpose:</ins> Provide a clear comparison of the predictive performance of the implemented algorithms.

### 4. Feature Importance

Visualizes the contribution of predictive features in the Random Forest and Gradient Boosting models.

**Features:**

- Random Forest feature importance chart.
- Gradient Boosting feature importance chart.
- Horizontal feature-ranking visualizations.
- Feature importance tables.
- Descending feature rankings.

<ins>Purpose:</ins> Help users understand which historical and temporal features are most influential in the forecasting models.

### 5. Prediction Analysis

Provides an analytical view of actual and predicted electricity consumption.

**Features:**

- Prediction dataset preview.
- Model selection.
- Actual versus predicted consumption chart.
- Prediction error distribution.
- Prediction error over time.
- Mean Absolute Error.
- Root Mean Squared Error.
- Average prediction error.

<ins>Purpose:</ins> Evaluate the behavior of saved test-set predictions and understand the differences between actual and predicted electricity consumption.

## 7. Frontend and Backend Integration

The dashboard connects the presentation layer with the outputs generated by the Python data science and machine-learning pipeline.

The frontend reads processed datasets, model evaluation results, prediction outputs and feature importance files.

| Dashboard module | Backend data source |
|---|---|
| Overview | hourly_consumption.csv |
| Consumption Analysis | hourly_consumption.csv |
| Model Performance | model_results.csv |
| Feature Importance | random_forest_feature_importance.csv, gradient_boosting_feature_importance.csv |
| Prediction Analysis | model_predictions.csv |

The integration allows the dashboard to present the results of data preprocessing, machine-learning training and forecasting without requiring users to interact directly with Python scripts.

The main dashboard uses Streamlit's data caching for efficient data loading and Plotly for interactive chart rendering.

**Important:** The dashboard displays saved model outputs; changing the date filter does not retrain models or generate new predictions.

---

# 🛠️ TECHNOLOGY STACK

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Science | Exploratory Data Analysis, Statistical Analysis, Feature Engineering |
| Machine Learning | Scikit-learn |
| Regression Algorithms | Linear Regression, Random Forest, Gradient Boosting |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Model Serialization | Joblib |
| Database | SQLite |
| Frontend Framework | Streamlit |
| Interactive Visualization | Plotly |
| Frontend Styling | Custom CSS |
| UI Artwork | Inline SVG |
| Development Assistance | AI-assisted coding with Codex |

---

# 🏗️ SYSTEM ARCHITECTURE

The project follows a modular architecture with separate data-processing, machine-learning and dashboard responsibilities.

```mermaid
flowchart TD
    A["Raw UCI Electricity Dataset"] --> B["Data Inspection and Cleaning"]
    B --> C["Hourly Data Aggregation"]
    C --> D["SQLite Database and Processed CSV"]
    D --> E["Exploratory Data Analysis"]
    D --> F["Feature Engineering"]
    F --> G["Chronological Train/Test Split"]
    G --> H["Machine Learning Model Training"]
    H --> I["Linear Regression"]
    H --> J["Random Forest"]
    H --> K["Gradient Boosting"]
    I --> L["Model Evaluation"]
    J --> L
    K --> L
    L --> M["Predictions and Feature Importance"]
    M --> N["Next-Hour Forecasting"]
    D --> O["Energy Intelligence Dashboard"]
    L --> O
    M --> O
    O --> P["Interactive Analytics and Forecasting Interface"]
```

---

# 📁 PROJECT STRUCTURE

```text
energy-consumption-forecasting/
│
├── dashboard/
│   ├── app.py
│   ├── app2.py
│   └── styles.css
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── hourly_consumption.csv
│       ├── engineered_dataset.csv
│       ├── model_results.csv
│       ├── model_predictions.csv
│       ├── random_forest_feature_importance.csv
│       ├── gradient_boosting_feature_importance.csv
│       ├── energy_data.db
│       ├── eda_plots/
│       └── model_evaluation_plots/
│
├── models/
│   ├── linear_regression.joblib
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   └── best_model.joblib
│
├── src/
│   ├── inspect_data.py
│   ├── clean_data.py
│   ├── database.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── prepare_ml_data.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   └── predict_next_hour.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# ⚙️ INSTALLATION AND SETUP

## Prerequisites

- Python 3.12 recommended.
- pip.
- Git.
- Windows, Linux or macOS.

## 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd energy-consumption-forecasting
```

## 2. Create a Virtual Environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install seaborn
```

Seaborn is required by the EDA module but is not currently listed in the project's requirements.txt.

## 4. Download the Dataset

Download the Individual Household Electric Power Consumption dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

Place the downloaded file here:

```text
data/raw/household_power_consumption.txt
```

## 5. Execute the Machine Learning Pipeline

Run the following commands in sequence:

```bash
python src/clean_data.py
python src/database.py
python src/eda.py
python src/feature_engineering.py
python src/prepare_ml_data.py
python src/train_models.py
python src/evaluate_models.py
```

To generate a next-hour forecast:

```bash
python src/predict_next_hour.py
```

## 6. Launch the Energy Intelligence Dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

**Note:** If processed CSV files and trained model artifacts are not included in the repository, run the processing and training pipeline before launching the dashboard.

---

# 📈 KEY PROJECT RESULTS

### Data Science and Machine Learning

- Processed more than 2 million minute-level electricity observations.
- Generated 34,151 quality-filtered hourly consumption records.
- Developed 16 engineered predictive features.
- Trained and evaluated three machine-learning regression algorithms.
- Achieved an MAE of 0.3406 kWh using Gradient Boosting.
- Identified historical consumption and time-of-day features as major predictive contributors.
- Implemented next-hour electricity consumption forecasting.

### Frontend and Dashboard Development

- Developed a five-screen Energy Intelligence Dashboard.
- Implemented a custom dark-themed interface.
- Created responsive layouts using custom CSS.
- Integrated interactive Plotly charts.
- Implemented dynamic KPI cards and data-driven sparklines.
- Added global date-range filtering.
- Developed dedicated model performance and feature importance screens.
- Integrated saved machine-learning predictions into an interactive analysis interface.

---

# ⚠️ LIMITATIONS

- The dataset represents a single household and historical observations from 2006–2010.
- Model performance has not been externally validated on other households.
- Forecasting is limited to one hour ahead.
- No live smart-meter integration is currently implemented.
- Weather, occupancy, holidays and external contextual information are not included.
- Model retraining and automated deployment are not implemented.
- Dashboard visualizations use locally generated datasets and saved model outputs.
- Prediction accuracy may vary across different households and consumption environments.

# 🚀 FUTURE IMPROVEMENTS

Potential areas for further development include:

### Machine Learning and Forecasting
- Multi-step electricity consumption forecasting.
- Hyperparameter optimization.
- Time-series cross-validation and rolling backtesting.
- Additional forecasting algorithms.
- Weather and calendar-based external features.
- Prediction uncertainty and confidence intervals.
- Automated model retraining and monitoring.

### Frontend and Application Development
- Real-time smart-meter data integration.
- Backend API integration for live predictions.
- User authentication and personalized dashboards.
- Cloud deployment.
- Advanced dashboard filters and reporting.
- Exportable analytical reports.
- Model monitoring and forecasting history.

---

# 🎓 PROJECT LEARNING OUTCOMES

This project provided practical experience in combining Data Science, Machine Learning and software application development to solve a real-world energy consumption forecasting problem.

### Data Science and Machine Learning
- Large-scale time-series data processing.
- Data cleaning and preprocessing.
- Exploratory data analysis.
- Statistical analysis and correlation.
- Time-based feature engineering.
- Supervised machine-learning regression.
- Model training and performance evaluation.
- Feature importance interpretation.
- Predictive analytics and forecasting.

### Software and Frontend Development
- Python application development.
- Interactive dashboard architecture.
- Responsive UI layout development.
- Custom CSS styling and visual design.
- Interactive Plotly chart integration.
- Dynamic data-driven components.
- Dashboard navigation and filtering.
- Integration of machine-learning outputs into a user-facing application.

---

# 🙏 ACKNOWLEDGEMENTS

**Dataset:** [Individual Household Electric Power Consumption — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

**Libraries and frameworks:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit and Joblib.

---

**Project:** AI-Based Household Electricity Consumption Forecasting System

**Focus:** Data Science | Machine Learning | Time-Series Forecasting | Interactive Dashboard Development | Data Visualization

**Developed as an end-to-end practical Data Science, Machine Learning and Software Development project.**
