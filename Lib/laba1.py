import pandas as pd
df = pd.read_csv("titanic.csv")

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 20)

#Вывод данных из датасета
print("Данные из датасета:")
print(df.head())

#Количество пропущенных значений (пропущенных значений не было, поэтому удалил 8 строк Age)
missing_values = df.isnull()
print("\nКоличество пропущенных значений для каждого столбца в датасете:")
print(missing_values.sum())

#Заполнение пропущенных значений модой
df["Age"] = df["Age"].fillna(df["Age"].mean())
missing_values = df.isnull()
print("\nКоличество пропущенных значений для каждого столбца в датасете после заполнения:")
print(missing_values.sum())

# Нормализация данных
from sklearn.preprocessing import StandardScaler
numeric_features = ['Age', 'Siblings/Spouses Aboard', 'Parents/Children Aboard', 'Fare']
scaler = StandardScaler()
df[numeric_features] = scaler.fit_transform(df[numeric_features])
print("\nСтатистика после нормализации:")
print(df[numeric_features].describe())

# Преобразование категориальных данных
categorical_cols = ['Sex', 'Pclass']
drop_cols = ['Name']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, prefix=categorical_cols)
df.drop(drop_cols, axis=1, inplace=True, errors='ignore')
print("\nПервые 5 строк:")
print(df.head())