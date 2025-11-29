# import
import pandas as panda
import numpy as numpy
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# data extraction and shape
data_extract = panda.read_csv("./heart_disease_data.csv")
data_extract.head() 
print(data_extract.head())
data_extract.tail()
print(data_extract.tail())
data_extract.shape
print(data_extract.shape)
print("\n=== DESCRIBE ===")
data_extract.describe()
print(data_extract.describe())
data_extract["target"].value_counts()
print(data_extract["target"].value_counts())
x = data_extract.drop(columns = "target", axis =1)
x
y = data_extract["target"]
y
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.2, stratify = y ,random_state = 23)
print(x_test.shape, x_train.shape)

# creating model
model = LogisticRegression()
# training
model.fit(x_train, y_train)
prediction = model.predict(x_test)
y_train
score = accuracy_score(y_test, prediction)
# take data and predict 
user_age = int(input("سن: "))
user_sex = int(input("جنسیت (1=مرد، 0=زن): "))
user_cp = int(input("نوع درد قفسه سینه (0 تا 3): "))
user_trestbps = int(input("فشار خون استراحت: "))
user_chol = int(input("کلسترول: "))
user_fbs = int(input("قند خون ناشتا (>120=1): "))
user_restecg = int(input("نتیجه ECG: "))
user_thalach = int(input("حداکثر ضربان قلب: "))
user_exang = int(input("درد قفسه سینه هنگام ورزش (1/0): "))
user_oldpeak = float(input("oldpeak: "))
user_slope = int(input("slope: "))
user_ca = int(input("تعداد عروق رنگ‌شده (0–3): "))
user_thal = int(input("thal (1,2,3): "))
user_data =panda.DataFrame ([{
    "age": user_age,
    "sex": user_sex,
    "cp": user_cp,
    "trestbps": user_trestbps,
    "chol": user_chol,
    "fbs": user_fbs,
    "restecg": user_restecg,
    "thalach": user_thalach,
    "exang": user_exang,
    "oldpeak": user_oldpeak,
    "slope": user_slope,
    "ca": user_ca,
    "thal": user_thal
}])
predict_pationt = model.predict(user_data)
print(predict_pationt)