# Импорт библиотек
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Импорт моделей
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
# Импорт метрик
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
# Загрузка датасета
df = sns.load_dataset('titanic')

# Вывод первых строк
print("═" * 80)
print(df.head())

# Предобработка
# Определение количества пропусков
total_missing = df.isnull().sum()
print("═" * 80)
print(f'Всего пропусков: \n{total_missing}')

# Заполнение пропусков в столбце age средним значением по классам
df['age'] = df.groupby('pclass')['age'].transform(lambda x:x.fillna(x.mean()))

# Удаление строк с пропусками в стобце embarked
df = df.dropna(subset=['embarked'])

# Заполнение пропусков в столбце deck на основе зависимости палубы от цены билета и пассажирского класса
# Визуализация зависимостей в столбцах pclass и deck
print("═" * 80)
print('Распределение классов по палубам')
print(df.groupby('pclass')['deck'].value_counts(dropna=False))
sns.countplot(data = df, x='deck', hue='pclass')
plt.title('Распределение классов по палубам')
plt.tight_layout()
plt.show()
# Визуализация зависимостей в столбцах fare и deck
print("═" * 80)
print('Стоимость билетов по палубам')
print(df.groupby('fare')['deck'].value_counts(dropna=False))
plt.figure(figsize = (10,10))
sns.barplot(x = 'fare', y = 'deck', data = df)
plt.title('Распределение стоимости билетов по палубам')
plt.tight_layout()
plt.show()
# Анализ распределения по классам и ценам
def impute_deck_from_fare_and_class(row):
    if pd.notna(row['deck']):
        return row['deck']
    if pd.isna(row['fare']):
        return np.nan
    fare = row['fare']
    pclass = row['pclass']
    if pclass == 1:
        if fare >= 80: return 'B'
        elif fare >= 60: return 'C'
        elif fare >= 40: return 'D'
        else: return 'E'
    elif pclass == 2:
        if fare >= 25: return 'D'
        elif fare >= 15: return 'E'
        else: return 'F'
    else:
        if fare >= 12:return 'F'
        else: return 'G'

df['deck'] = df.apply(impute_deck_from_fare_and_class, axis=1)


# Проверка отсутствия пропусков
total_missing_1 = df.isnull().sum()
print("═" * 80)
print(f'Всего пропусков после удаления и замены в столбцах age, embarked, deck: \n{total_missing_1}')

# Преобразование категориальных признаков sex, embarked, class в числовые (Label Encoding)
# Sex
sex_mapping = {'male': 0, 'female': 1}
df['sex_encoded'] = df['sex'].map(sex_mapping)
# Embarked
embarked_mapping = {'S': 0, 'C': 1, 'Q': 2}
df['embarked_encoded'] = df['embarked'].map(embarked_mapping)
# Class
class_mapping = {'Third': 3, 'Second': 2, 'First': 1}
df['class_encoded'] = df['class'].map(class_mapping)
# Deck
deck_mapping = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6}
df['deck_encoded'] = df['deck'].map(deck_mapping)

print("═" * 80)
print("Преобразование категориальных признаков в числовые:")
print(df[['sex', 'sex_encoded', 'embarked', 'embarked_encoded', 'class', 'class_encoded', 'deck', 'deck_encoded']].head())

#Разбиение на тренировочную и тестовую выборки
X = df[['class_encoded', 'sex_encoded', 'age', 'sibsp', 'parch', 'fare', 'embarked_encoded', 'deck_encoded']]
y = df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 42)

# Обучение моделей
# Логистическая регрессия
model_LR = LogisticRegression(max_iter = 1000)
model_LR.fit(X_train, y_train)
predictions_LR = model_LR.predict(X_test)

# Случайный лес
model_RF = RandomForestClassifier(n_estimators = 100)
model_RF.fit(X_train, y_train)
predictions_RF = model_RF.predict(X_test)

# Метод опорных векторов
model_SVM = svm.SVC(kernel = 'linear', C = 1.0, gamma = 1.0)
model_SVM.fit(X_train, y_train)
predictions_SVM = model_SVM.predict(X_test)

print("═" * 80)

# Оценка
# Логическая регрессия
print('Результаты оценки по метрикам. Логическая регрессия')
print(f'accuracy_LR: {accuracy_score(y_test, predictions_LR):.3f}')
print(f'precision_LR: {precision_score(y_test, predictions_LR):.3f}')
print(f'recall_LR: {recall_score(y_test, predictions_LR):.3f}')
print(f'f1_LR: {f1_score(y_test, predictions_LR):.3f}')
print(f'roc_auc_LR: {roc_auc_score(y_test, predictions_LR):.3f}')

print("═" * 80)

# Случайный лес
print('Результаты оценки по метрикам. Случайный лес')
print(f'accuracy_RF: {accuracy_score(y_test, predictions_RF):.3f}')
print(f'precision_RF: {precision_score(y_test, predictions_RF):.3f}')
print(f'recall_RF: {recall_score(y_test, predictions_RF):.3f}')
print(f'f1_RF: {f1_score(y_test, predictions_RF):.3f}')
print(f'roc_auc_RF: {roc_auc_score(y_test, predictions_RF):.3f}')

print("═" * 80)

# Метод опорных векторов
print('Результаты оценки по метрикам. Метод опорных векторов')
print(f'accuracy_SVM: {accuracy_score(y_test, predictions_SVM):.3f}')
print(f'precision_SVM: {precision_score(y_test, predictions_SVM):.3f}')
print(f'recall_SVM: {recall_score(y_test, predictions_SVM):.3f}')
print(f'f1_SVM: {f1_score(y_test, predictions_SVM):.3f}')
print(f'roc_auc_SVM: {roc_auc_score(y_test, predictions_SVM):.3f}')

# Построение ROC-кривых на одном графике
y_pred_prob_LR = model_LR.predict_proba(X_test)[:, 1]
y_pred_prob_RF = model_RF.predict_proba(X_test)[:, 1]
y_pred_prob_SVM = model_SVM.decision_function(X_test)

fpr_LR, tpr_LR, _ = roc_curve(y_test, y_pred_prob_LR)
fpr_RF, tpr_RF, _ = roc_curve(y_test, y_pred_prob_RF)
fpr_SVM, tpr_SVM, _ = roc_curve(y_test, y_pred_prob_SVM)

roc_auc_LR = auc(fpr_LR, tpr_LR)
roc_auc_RF = auc(fpr_RF, tpr_RF)
roc_auc_SVM = auc(fpr_SVM, tpr_SVM)

plt.figure(figsize=(10, 8))
plt.plot(fpr_LR, tpr_LR, color='blue', lw=2, label=f'Logistic Regression (AUC = {roc_auc_LR:.3f})')
plt.plot(fpr_RF, tpr_RF, color='green', lw=2, label=f'Random Forest (AUC = {roc_auc_RF:.3f})')
plt.plot(fpr_SVM, tpr_SVM, color='red', lw=2, label=f'SVM (AUC = {roc_auc_SVM:.3f})')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые для всех моделей')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()


# Сравнение
metrics_data = {
    'Model': ['Logistic Regression', 'Random Forest', 'SVM'],
    'Accuracy': [
        accuracy_score(y_test, predictions_LR),
        accuracy_score(y_test, predictions_RF),
        accuracy_score(y_test, predictions_SVM)
    ],
    'Precision': [
        precision_score(y_test, predictions_LR),
        precision_score(y_test, predictions_RF),
        precision_score(y_test, predictions_SVM)
    ],
    'Recall': [
        recall_score(y_test, predictions_LR),
        recall_score(y_test, predictions_RF),
        recall_score(y_test, predictions_SVM)
    ],
    'F1-Score': [
        f1_score(y_test, predictions_LR),
        f1_score(y_test, predictions_RF),
        f1_score(y_test, predictions_SVM)
    ],
    'ROC-AUC': [
        roc_auc_score(y_test, predictions_LR),
        roc_auc_score(y_test, predictions_RF),
        roc_auc_score(y_test, predictions_SVM)
    ]
}

metrics_df = pd.DataFrame(metrics_data)
print("═" * 80)
print("Сводная таблица метрик")
print("═" * 80)
print(metrics_df.round(3))
print()


print("═" * 80)
print("Анализ результатов")
print("═" * 80)

best_accuracy = metrics_df.loc[metrics_df['Accuracy'].idxmax()]
best_precision = metrics_df.loc[metrics_df['Precision'].idxmax()]
best_recall = metrics_df.loc[metrics_df['Recall'].idxmax()]
best_f1 = metrics_df.loc[metrics_df['F1-Score'].idxmax()]
best_auc = metrics_df.loc[metrics_df['ROC-AUC'].idxmax()]

print("Модели с лучшими показателями по каждой метрике:")
print(f"Accuracy:    {best_accuracy['Model']} ({best_accuracy['Accuracy']:.3f})")
print(f"Precision:   {best_precision['Model']} ({best_precision['Precision']:.3f})")
print(f"Recall:      {best_recall['Model']} ({best_recall['Recall']:.3f})")
print(f"F1-Score:    {best_f1['Model']} ({best_f1['F1-Score']:.3f})")
print(f"ROC-AUC:     {best_auc['Model']} ({best_auc['ROC-AUC']:.3f})")
print()

print("═" * 80)
print("Итоговый вывод: логическая регрессия показала наилучшую производительность во всех рассмотренных аспектах")
print("═" * 80)



