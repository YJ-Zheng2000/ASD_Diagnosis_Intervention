import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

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

rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)
feature_importances = rf.feature_importances_

rf_feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': feature_importances
}).sort_values(by='Importance', ascending=False).head(15)

plt.figure(figsize=(12, 8))
sns.barplot(y=rf_feature_importance['Feature'], x=rf_feature_importance['Importance'], palette="coolwarm", edgecolor="black")
plt.title("Random Forest Feature Importance", fontsize=16, weight='bold')
plt.xlabel("Feature Importance Score", fontsize=14)
plt.ylabel("Feature Name", fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.savefig(r'C:\Users\19828\Desktop\Frontiers_LaTeX_Templates\rf_importance.jpg', dpi=500, bbox_inches='tight')
plt.show()
