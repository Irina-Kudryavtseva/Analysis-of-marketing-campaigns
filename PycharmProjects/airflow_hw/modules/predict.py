import os
from datetime import datetime
from glob import glob

import dill
import json
import pandas as pd


path = os.environ.get('PROJECT_PATH', '..')
# '/opt/airflow/plugins'

models = path + '/data/models'


def last_model():
    dates = []
    for files in os.listdir(models):
        dates = dates + [files.split('_')[-1].split('.')[0]]
    return os.listdir(models)[dates.index(max(dates))]

# models + "/" +
def predict():
    model_filename = models + "/" + last_model()
    print(model_filename)
    with open(model_filename, 'rb') as file:
        model = dill.load(file)

        def loading_data():
            data = {}
            data['id'] = []
            data['predict'] = []
            data['price'] = []

            for datapath in glob(f'{path}/data/test/*.json'):
                with open(datapath, 'rb') as datafile:
                    df = pd.json_normalize(json.load(datafile))
                    y = model.predict(df)
                    data['id'].extend(df['id'].tolist())
                    data['predict'].extend(y.tolist())
                    data['price'].extend(df['price'].tolist())

            return data

        def saving_data(data):
            final_df = pd.DataFrame(data)
            final_df.to_csv(f'{path}/data/predictions/predictions.csv', encoding='utf-8')

        saving_data(loading_data())
    pass


if __name__ == '__main__':
    predict()
