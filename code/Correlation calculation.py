import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

file_path = 'data_csv.csv'
df = pd.read_csv(file_path)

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

correlation_with_target = preprocessed_df.corr()['ASD_traits'].drop('ASD_traits')

print(correlation_with_target)
