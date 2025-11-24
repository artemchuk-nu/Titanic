import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = sns.load_dataset('titanic')

# Задача 1.
# А) Преобразуем столбец fare в массив NumPy и очистим от пропусков.
fare_array = df['fare'].to_numpy()
fare_cleaned = fare_array[~np.isnan(fare_array)]

# Б) Рассчитываем среднее, медиану и стандартное отклонение стоимости билета.
fare_mean = np.nanmean(fare_cleaned)
fare_median  = np.median(fare_cleaned)
fare_std = np.std(fare_cleaned)

print(f'Статистика стоимости билетов:')
print(f'Среднее: {fare_mean:.2f}')
print(f'Медиана: {fare_median:.2f}')
print(f'Стандартное отклонение: {fare_std:.2f}')

# Задача 2.
# Определяем, сколько мужчин и сколько женщин было в каждом из трёх пассажирских классов.
gender_class_table = pd.crosstab(df['pclass'], df['sex'])
print('Распределение пассажиров по полу и классу:')
print(gender_class_table)

gender_class_grouped = df.groupby(['pclass', 'sex']).size().unstack()
print('\nАльтернативный вариант:')
print(gender_class_grouped)

# Задача 3.
# А) Заполняем пропуски в столбце возраста средним возрастом по группе пассажиров того же класса.
df['age'] = df.groupby('pclass')['age'].transform(lambda x:x.fillna(x.mean()))

# Б) Создаём возрастные группы.
def get_age_group(age):
    if age < 18:
        return 'ребёнок'
    elif age <= 60:
        return 'взрослый'
    else:
        return 'пожилой'

df['age_group'] = df['age'].apply(get_age_group)

print('Проверка заполнения пропусков.')
print(f'Осталось пропусков в возрасте:{df['age'].isnull().sum()}')
print('\nРаспределение по возрастным группам:')
print(df['age_group'].value_counts())

# Задача 4.
# Построение графиков.
fig, ax = plt.subplots(1,3, figsize=(18,5))
ax[0].hist(df['age'],bins=20)
ax[0].set_title('Возраст')
ax[1].boxplot(df['fare'].dropna())
ax[1].set_title('Билеты')
surv = df.groupby('pclass')['survived'].mean()
ax[2].bar(surv.index.astype(str), surv.values)
ax[2].set_title('Выживаемость')
plt.tight_layout()
plt.show()

# Задача 5.
# Преобразование изображения.
import cv2
img = cv2.imread('titanic.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

plt.subplot(121)
plt.imshow(img)
plt.title('Цветное изображение')
plt.axis('off')

plt.subplot(122)
plt.imshow(gray_img, cmap='gray')
plt.title('Чёрно-белое изображение')
plt.axis('off')

plt.tight_layout()
plt.show()









