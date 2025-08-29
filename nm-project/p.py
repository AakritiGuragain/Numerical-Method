import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns # Required for generating heatmaps
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# --- Data Loading ---
# The file is named 'seattle-weather.csv.xls'. We'll try to read it first as CSV,
# then as an Excel file with different engines, to handle potential format ambiguities.
try:
    df = pd.read_csv('seattle-weather.csv.xls')
    print("Dataset loaded successfully as CSV.")
except Exception as e_csv:
    print(f"Attempt to read as CSV failed: {e_csv}. Trying to read as Excel with 'xlrd' engine.")
    try:
        df = pd.read_excel('seattle-weather.csv.xls', engine='xlrd') # For .xls files
        print("Dataset loaded successfully as Excel with 'xlrd' engine.")
    except Exception as e_xlrd:
        print(f"Attempt to read as Excel with 'xlrd' failed: {e_xlrd}. Trying with 'openpyxl' engine.")
        try:
            df = pd.read_excel('seattle-weather.csv.xls', engine='openpyxl') # For .xlsx files (sometimes works for .xls too)
            print("Dataset loaded successfully as Excel with 'openpyxl' engine.")
        except Exception as e_openpyxl:
            print(f"Attempt to read as Excel with 'openpyxl' failed: {e_openpyxl}. "
                  "Please ensure the file is a valid Excel or CSV format.")
            raise # Re-raise the last exception if all attempts fail

print("\nFirst 5 rows of the dataset:")
print(df.head())
print("\nInformation about the dataset:")
print(df.info())

# --- Data Preprocessing for Linear Regression ---
# Drop the 'date' column as it's not directly useful for numerical regression.
# Check if 'date' column exists before dropping to prevent errors.
if 'date' in df.columns:
    df_cleaned = df.drop('date', axis=1)
    print("\n'date' column dropped for numerical analysis.")
else:
    df_cleaned = df.copy() # Use a copy if 'date' column doesn't exist
    print("\n'date' column not found, proceeding with original DataFrame for numerical analysis.")

# Select numerical columns for linear regression.
# We will predict 'temp_max' based on 'temp_min'.
if 'temp_min' in df_cleaned.columns and 'temp_max' in df_cleaned.columns:
    X = df_cleaned[['temp_min']] # Independent variable (features), needs to be 2D
    y = df_cleaned['temp_max']   # Dependent variable (target)
    print("Selected 'temp_min' as feature (X) and 'temp_max' as target (y).")
else:
    raise ValueError("Required columns 'temp_min' or 'temp_max' not found in the dataset after initial loading and cleaning.")

# Split the data into training and testing sets for model evaluation.
# 80% for training, 20% for testing. `random_state` ensures reproducibility.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split into training and testing sets.")

# --- Linear Regression Model Training and Evaluation ---
model = LinearRegression() # Create a Linear Regression model instance
model.fit(X_train, y_train) # Train the model on the training data

y_pred = model.predict(X_test) # Make predictions on the test set

rmse = np.sqrt(mean_squared_error(y_test, y_pred)) # Calculate Root Mean Squared Error
r2 = r2_score(y_test, y_pred) # Calculate R-squared score

print(f"\n--- Linear Regression Results ---")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.2f}")
print(f"Model Intercept: {model.intercept_:.2f}")
print(f"Model Coefficient (for temp_min): {model.coef_[0]:.2f}")

# --- Plotting Linear Regression Results ---
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', label='Actual Max Temperature')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted Max Temperature (Linear Regression)')
plt.title('Linear Regression: Predicting Max Temperature from Min Temperature')
plt.xlabel('Minimum Temperature ($^\circ$C)')
plt.ylabel('Maximum Temperature ($^\circ$C)')
plt.legend()
plt.grid(True)
plt.savefig('linear_regression_prediction.png')
print("Linear regression prediction plot saved as 'linear_regression_prediction.png'")
plt.clf() # Clear the current figure to prepare for the next plot

# --- Heatmap Generation ---
# Select only numerical columns for correlation calculation.
# We use the original 'df' here to include 'precipitation' and 'wind' if they are numerical,
# to provide a broader correlation view.
numerical_df_for_heatmap = df.select_dtypes(include=[np.number])

# Calculate the correlation matrix
correlation_matrix = numerical_df_for_heatmap.corr()

# Generate the heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Correlation Heatmap of Numerical Weather Data')
plt.savefig('correlation_heatmap.png')
print("Correlation heatmap generated and saved as 'correlation_heatmap.png'")
plt.clf() # Clear the figure after saving the heatmap