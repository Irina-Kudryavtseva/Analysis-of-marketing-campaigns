import datetime

import dill


from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import FunctionTransformer


def filter_data(df_new):
    columns_to_drop = [
        'id',
        'url',
        'region',
        'region_url',
        'price',
        'manufacturer',
        'image_url',
        'description',
        'posting_date',
        'lat',
        'long']
    return df_new.drop(columns_to_drop, axis=1)


def removing_outliers(df_new):
    def calculate_outliers(df_new):
        q25 = df_new.quantile(0.25)
        q75 = df_new.quantile(0.75)
        iqr = q75 - q25
        boundaries = (q25 - 1.5 * iqr, q75 + 1.5 * iqr)

        return boundaries

    boundaries = calculate_outliers(df_new.year)
    df_new.loc[df_new['year'] < boundaries[0], 'year'] = round(boundaries[0])
    df_new.loc[df_new['year'] > boundaries[1], 'year'] = round(boundaries[1])

    return df_new


def new_predictors(df_new):
    def short_model(x):
        import pandas as pd
        if not pd.isna(x):
            return x.lower().split(' ')[0]
        else:
            return x
    df_new.loc[:, 'short_model'] = df_new['model'].apply(short_model)
    df_new.loc[:, 'age_category'] = df_new['year'].apply(lambda x: 'new' if x > 2013 else ('old' if x < 2006 else 'average'))

    return df_new


def main():
    import pandas as pd
    df = pd.read_csv('data/homework.csv')
    df_new = df.copy()
    X = df.drop('price_category', axis=1)
    Y = df['price_category']


    filtred_df = Pipeline(steps=[
        ('filter', FunctionTransformer(filter_data)),
        ('removing_outliers', FunctionTransformer(removing_outliers)),
        ('new_predictors', FunctionTransformer(new_predictors))
    ])

    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('numerical', numerical_transformer, make_column_selector(dtype_include=['int64', 'float64'])),
        ('categorical', categorical_transformer, make_column_selector(dtype_include=['object']))
    ])

    models = (
        LogisticRegression(solver='liblinear'),
        RandomForestClassifier(),
        SVC()
    )

    best_score = .0
    best_pipe = None
    for model in models:
        pipe = Pipeline(steps=[
            ('filtred', filtred_df),
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        score = cross_val_score(pipe, X, Y, cv=4, scoring='accuracy')
        print(f'model: {type(model).__name__}, acc_mean: {score.mean():.4f}, acc_std: {score.std():.4f}')

        if score.mean() > best_score:
            best_score = score.mean()
            best_pipe = pipe

    best_pipe.fit(X, Y)
    print(f'best model: {type(best_pipe.named_steps["classifier"]).__name__}, accuracy: {best_score:.4f}')


    with open('cars_pipe.pkl', 'wb') as file:
        dill.dump({
            'model': best_pipe,
            'metadata': {
                "name": "Car price prediction model",
                "author": "Irina Kudryavtseva",
                "version": 1,
                "date": datetime.datetime.now(),
                "type": type(best_pipe.named_steps["classifier"]).__name__,
                "accuracy": best_score}
            },
             file, recurse=True)



if __name__ == '__main__':
    main()

