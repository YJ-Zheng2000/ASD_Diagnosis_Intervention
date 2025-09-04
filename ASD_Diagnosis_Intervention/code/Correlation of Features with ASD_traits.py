import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import scienceplots
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the data
file_path = 'data_csv.csv'  # Replace with your file path
df = pd.read_csv(file_path)

# 移除案例编号特征 "CASE_NO_PATIENT'S"
df = df.drop(columns=["CASE_NO_PATIENT'S"])

# Extract the target variable 'ASD_traits' and convert to numerical (Yes -> 1, No -> 0)
target = df['ASD_traits'].replace({'Yes': 1, 'No': 0})

# Find categorical and numerical columns
categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
numerical_columns = df.select_dtypes(exclude=['object']).columns.tolist()

# Remove the target variable from categorical columns
categorical_columns.remove('ASD_traits')

# Define numerical data preprocessor (missing values and standardization)
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),  # Impute missing values with mean
    ('scaler', StandardScaler())  # Standardize numerical data
])

# Define categorical data preprocessor (missing values and one-hot encoding)
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),  # Impute missing values with mode
    ('onehot', OneHotEncoder(handle_unknown='ignore'))  # One-hot encode categorical data
])

# Combine preprocessing steps for numerical and categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_columns),
        ('cat', categorical_transformer, categorical_columns)
    ])

# Apply preprocessing steps to the dataset (excluding the target variable 'ASD_traits')
preprocessed_data = preprocessor.fit_transform(df.drop(columns=['ASD_traits']))

# Get the names of one-hot encoded categorical variables
onehot_columns = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_columns)

# Create the final feature names list (numerical + one-hot encoded categorical)
final_columns = numerical_columns + list(onehot_columns)

# Convert the preprocessed data to a DataFrame and add column names
preprocessed_df = pd.DataFrame(preprocessed_data, columns=final_columns)

# Add the target variable 'ASD_traits' to the DataFrame
preprocessed_df['ASD_traits'] = target.values

# Calculate the correlation with the target variable 'ASD_traits'
correlation_with_target = preprocessed_df.corr()['ASD_traits'].drop('ASD_traits')

# Filter features with a correlation magnitude greater than 0.1
filtered_correlation = correlation_with_target[correlation_with_target.abs() > 0.1]

# Set IEEE style for the plot
plt.style.use(['science', 'ieee'])
plt.figure(figsize=(10, 8))

# Sort the correlations in descending order
filtered_correlation = filtered_correlation.sort_values(ascending=False)

# Create a bar plot for correlation with ASD_traits
ax = sns.barplot(
    y=filtered_correlation.index,
    x=filtered_correlation.values,
    palette="Blues_d"
)

# Customize the plot to make it suitable for SCI journals
ax.set_title('Correlation of Features with ASD_traits', fontsize=16, weight='bold')
ax.set_xlabel('Correlation Coefficient', fontsize=14)
ax.set_ylabel('Features', fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()

# Save the figure with high DPI for publication quality
plt.savefig(r'C:\Users\19828\Desktop\Frontiers_LaTeX_Templates\2.jpg', dpi=500, bbox_inches='tight')

# Display the plot
plt.show()
