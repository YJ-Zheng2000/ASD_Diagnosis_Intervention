import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import scienceplots
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LassoCV

file_path = 'data_csv.csv'
df = pd.read_csv(file_path)

df = df.drop(columns=["CASE_NO_PATIENT'S"])

target = df['ASD_traits'].replace({'Yes': 1, 'No': 0})

categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
numerical_columns = df.select_dtypes(exclude=['object']).columns.tolist()

categorical_columns.remove('ASD_traits')

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_columns),
        ('cat', categorical_transformer, categorical_columns)
    ])

preprocessed_data = preprocessor.fit_transform(df.drop(columns=['ASD_traits']))

onehot_columns = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_columns)
final_columns = numerical_columns + list(onehot_columns)
preprocessed_df = pd.DataFrame(preprocessed_data, columns=final_columns)

preprocessed_df['ASD_traits'] = target.values

X = preprocessed_df.drop(columns=['ASD_traits'])
y = preprocessed_df['ASD_traits']

plt.style.use(['science', 'ieee'])

lasso = LassoCV(cv=5, random_state=42).fit(X, y)
lasso_coef = lasso.coef_

lasso_feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': lasso_coef
}).sort_values(by='Importance', key=lambda x: np.abs(x), ascending=False).head(15)

plt.figure(figsize=(12, 8))
sns.barplot(y=lasso_feature_importance['Feature'], x=lasso_feature_importance['Importance'], palette="Set2", edgecolor="black")
plt.title("LASSO Regression Feature Coefficients", fontsize=16, weight='bold')
plt.xlabel("Coefficient Value", fontsize=14)
plt.ylabel("Feature Name", fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.savefig(r'C:\Users\19828\Desktop\Frontiers_LaTeX_Templates\lasso_coefficients.jpg', dpi=500, bbox_inches='tight')
plt.show()
