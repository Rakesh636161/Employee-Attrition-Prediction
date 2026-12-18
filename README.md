# Employee Attrition Prediction

## Project Overview

**Employee Attrition Prediction** is a Machine Learning project developed to estimate whether an employee is likely to leave an organization.

Employee attrition can affect workforce stability, productivity, recruitment costs, and business performance. This project uses the IBM HR Analytics Employee Attrition & Performance dataset to explore employee information, train classification models, and build an application that predicts attrition for an individual employee.

The final selected model is **Logistic Regression**. It is integrated into an interactive web application built with **Streamlit**. Users enter an employee's details and receive an estimated attrition probability, retention probability, and risk category.

## Project Objectives

- Perform Exploratory Data Analysis (EDA) on employee data.
- Explore patterns and factors associated with employee attrition.
- Clean and preprocess the dataset for Machine Learning.
- Train and compare classification models.
- Select and save a suitable model.
- Develop an interactive Streamlit application.
- Predict attrition probability for an individual employee.

## Dataset

This project uses the **IBM HR Analytics Employee Attrition & Performance dataset**.

The dataset contains employee-related information such as demographic details, job information, salary-related information, work experience, and other workplace attributes.

The target variable is **Attrition**, which indicates whether an employee left the organization (`Yes` or `No`).

The dataset is stored in the `dataset/` folder.

## Project Workflow

### 1. Data Collection

- Used the IBM HR Analytics Employee Attrition & Performance dataset.
- Loaded the dataset using Pandas.
- Examined its structure, columns, and data types.

### 2. Exploratory Data Analysis (EDA)

Explored the dataset to understand employee characteristics and patterns related to attrition. This included examining dataset dimensions, data types, statistical summaries, attrition distribution, relationships between employee attributes and attrition, and visualizations.

### 3. Data Cleaning and Preprocessing

Prepared the data for Machine Learning. This included checking for missing values, handling unnecessary columns where appropriate, encoding categorical variables, preparing numerical and categorical features, and scaling features where required.

### 4. Model Training and Comparison

Trained and compared Machine Learning classification models to identify a suitable model for employee attrition prediction. **Logistic Regression** was selected as the final model used in the application.

### 5. Model Saving

Saved the trained model as a `.pkl` file using Joblib. The Streamlit application loads this saved model to make predictions without retraining it every time the application starts.

### 6. Streamlit Application Development

Developed an interactive web application that accepts details for one employee at a time and displays the prediction results.

## Machine Learning Model

**Selected algorithm: Logistic Regression**

Logistic Regression is a supervised classification algorithm that estimates the probability of an outcome belonging to a particular class. In this project, it estimates the probability of employee attrition.

| Component | Description |
|---|---|
| Algorithm | Logistic Regression |
| Preprocessing | StandardScaler |
| Model file format | `.pkl` |
| Model loading | Joblib |
| Probability prediction | `predict_proba()` |
| Input features | 44 features |

## Application Features

### Individual Employee Prediction

Enter the required information for an individual employee through the Streamlit interface.

### Attrition Probability

Displays the model-estimated probability that the employee may leave the organization.

### Retention Probability

Displays the complementary probability that the employee may stay.

### Attrition Risk Classification

The application groups the predicted attrition probability into these application-defined categories:

- **LOW RISK:** Probability below 35%.
- **MODERATE RISK:** Probability from 35% to below 65%.
- **HIGH RISK:** Probability of 65% or above.

### Prediction Result

Displays the predicted class using a probability threshold of 0.50.

### Visual Representation

Uses a Plotly doughnut chart to visualize attrition and retention probabilities.

### Suggested Next Steps

Displays suggested next steps based on the predicted risk category.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| Scikit-learn | Machine Learning and preprocessing |
| Logistic Regression | Classification model |
| StandardScaler | Feature scaling |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |
| Plotly | Probability visualization |
| Jupyter Notebook | Data analysis and model development |
| Visual Studio Code | Development environment |
| Git and GitHub | Version control and project hosting |

## Project Folder Structure

The project is organized as follows:

```text
Employee-Attrition-Prediction/
│
├── dataset/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── models/
│   └── logistic_regression_model.pkl
│
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   └── employee_attrition_model_development.ipynb
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

**Note:** The screenshot confirms the `dataset`, `models`, and `notebooks` folders, along with `app.py`. The notebook and model filenames above are examples where the full names are not visible. Keep the actual filenames from your project. The model file must be in a location that matches the paths configured in `app.py`.

## Installation and Setup

Follow these steps to run the project on your computer.

### Prerequisites

Install:

- Python
- Visual Studio Code
- Git (optional, if cloning the repository)

### Step 1: Get the Project

If the project is hosted on GitHub, clone it:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd Employee-Attrition-Prediction
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual repository URL.

Alternatively, download the repository as a ZIP file and extract it.

### Step 2: Open the Project in Visual Studio Code

Open the project folder in Visual Studio Code. You can also run:

```bash
code .
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

From the main project folder, run:

```bash
pip install -r requirements.txt
```

Alternatively, install the packages individually:

```bash
pip install streamlit pandas numpy scikit-learn joblib plotly matplotlib seaborn
```

### Step 5: Run the Application

From the main project folder, run:

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser to use the application.

**Compatibility note:** The installed scikit-learn version should be compatible with the version used to train and save the `.pkl` model. A version mismatch can cause model-loading errors.

## How to Use the Application

1. Start the application with `streamlit run app.py`.
2. Open the local URL provided by Streamlit.
3. Enter the required details for an individual employee.
4. Submit the information for prediction.
5. Review the attrition probability and retention probability.
6. Check the displayed risk category and suggested next steps.

**Note:** The application is designed for individual employee prediction. It does not require users to upload an HR CSV file through the application.

## Model Evaluation

Multiple Machine Learning classification models were trained and compared during development. Logistic Regression was selected as the final model and integrated into the Streamlit application.

The application displays an AUC value of **80.79%**. Confirm this value against the final held-out test evaluation in the project notebook before treating it as the verified model performance.

## Limitations

- Predictions are estimates based on patterns learned from the IBM HR Analytics dataset; they are not guarantees of employee behavior.
- The risk categories are application-defined probability ranges.
- Model performance may vary when applied to different organizations or datasets.
- The dataset may not represent every factor that influences an employee's decision to leave.
- Predictions should not be used as the sole basis for employment-related decisions.
- The trained model file and compatible dependencies are required to run the application.

## Possible Future Improvements

- Evaluate the model using additional and more recent employee datasets.
- Explore further Machine Learning approaches.
- Add model explainability to help users understand factors influencing predictions.
- Improve application reporting and visualizations.
- Evaluate fairness and potential bias before real-world use.

## Conclusion

Employee Attrition Prediction demonstrates the application of Machine Learning to a Human Resource Analytics problem. The project covers data collection, Exploratory Data Analysis, data preprocessing, model training and comparison, model saving, and Streamlit application development.

Users can enter individual employee details and view an estimated attrition probability and risk category through the interactive application.

---

**Project:** Employee Attrition Prediction  
**Selected Model:** Logistic Regression  
**Application Framework:** Streamlit
