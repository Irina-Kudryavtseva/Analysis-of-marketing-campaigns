import dill
import pandas as pd
from apscheduler.schedulers.blocking import BlockingScheduler
import tzlocal

sched = BlockingScheduler(timezone=tzlocal.get_localzone_name())


@sched.scheduled_job('cron', second='*/5')
def on_time():
    df = pd.read_csv('model/data/homework.csv')
    with open('model/cars_pipe.pkl', 'rb') as file:
        model = dill.load(file)

    data = df.sample(n=5)
    data['predicted_price_cat'] = model['model'].predict(data)
    print(data[['id', 'price', 'predicted_price_cat']])




if __name__ == '__main__':
    sched.start()
