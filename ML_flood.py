import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_classification
from sklearn.metrics import fbeta_score
from sklearn.metrics import classification_report
from google.colab import drive

drive.mount('/content/drive')

path = "/content/drive/MyDrive/Colab Notebooks/Project/training_parameters.csv"
data = pd.read_csv(path)

path = "/content/drive/MyDrive/Colab Notebooks/Project/edge_info.csv"
edge_info = pd.read_csv(path)

data.head(10)

path = '/content/drive/MyDrive/Colab Notebooks/Project/training/'
all_data = []

for ObservationIndex in data.ObservationIndex:
    file_name = f'{ObservationIndex}.csv'
    csv_data = pd.read_csv(path + file_name)
    csv_data['ObservationIndex'] = ObservationIndex
    all_data.append(csv_data)

merged_data = pd.concat(all_data, ignore_index=True)
merged_data = pd.merge(merged_data, edge_info, on=['head_id', 'tail_id'])
merged_data = pd.merge(merged_data, data, on='ObservationIndex')

merged_data['flooded_init'] = merged_data['flooded_init'].astype(int)
merged_data['flooded_final'] = merged_data['flooded_final'].astype(int)

merged_data.head(10)

merged_data.columns

merged_data.shape

merged_data.duplicated()

merged_data[merged_data.duplicated()]

merged_data.isna().any()

summary_stats = merged_data.describe()

print("Min values:")
print(summary_stats.loc['min'])
print("\nMax values:")
print(summary_stats.loc['max'])
print("\nMean values:")
print(summary_stats.loc['mean'])

print(merged_data.groupby('flooded_final').size())
plt.style.use('ggplot')

sns.countplot(y='flooded_final', data=merged_data)
plt.xlabel("Conteggio di ciascuna classe")
plt.ylabel("Classi")
plt.show()

merged_data.dtypes

merged_data_categorical = merged_data[["SurfaceType"]]

df_flooded_0 = merged_data_categorical[merged_data["flooded_final"] == 0]["SurfaceType"]
df_flooded_1 = merged_data_categorical[merged_data["flooded_final"] == 1]["SurfaceType"]

counts_0 = df_flooded_0.value_counts()
counts_1 = df_flooded_1.value_counts()

categories = set(counts_0.index).union(set(counts_1.index))

bar_width = 0.35
r = np.arange(len(categories))

plt.bar(
    r,
    counts_0.reindex(categories, fill_value=0),
    color='blue',
    alpha=0.7,
    width=bar_width,
    label='flooded_final = 0'
)
plt.bar(
    r,
    counts_1.reindex(categories, fill_value=0),
    color='orange',
    alpha=0.7,
    width=bar_width,
    label='flooded_final = 1',
    bottom=counts_0.reindex(categories, fill_value=0)
)

plt.title("Histogram for SurfaceType by flooded_final")
plt.xlabel("SurfaceType")
plt.ylabel("Count")
plt.xticks(r, categories)
plt.legend()
plt.show()

merged_data_numerical = merged_data[
    [
        "longitude",
        "flooded_init",
        "latitude",
        "altitude",
        "RainfallIntensity",
        "init_max_hour",
        "DrainageSystemCapacity",
        "GreenSpaceRatio",
        "flooded_final"
    ]
]

df_flooded_0 = merged_data_numerical[merged_data_numerical['flooded_final'] == 0]
df_flooded_1 = merged_data_numerical[merged_data_numerical['flooded_final'] == 1]

num_cols = merged_data_numerical.shape[1] - 1

fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(15, 10))
fig.tight_layout()

for i, ax in zip(range(num_cols), axes.flatten()):
    ax.hist(df_flooded_0.iloc[:, i], color='blue', alpha=0.7, label='flooded_final = 0')
    ax.hist(df_flooded_1.iloc[:, i], color='orange', alpha=0.7, label='flooded_final = 1')
    ax.set_title(f'Histogram for {merged_data_numerical.columns[i]}')
    ax.legend()

plt.show()

selected_columns = [
    'flooded_init',
    'flooded_final',
    'altitude',
    'RainfallIntensity',
    'init_max_hour',
    'GreenSpaceRatio',
    'DrainageSystemCapacity'
]

selected_data = merged_data[selected_columns]

correlation_matrix = selected_data.corr()

plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Matrice di Correlazione (con colonne selezionate)')
plt.show()

num_cycles = len(merged_data) // 191 + 1

zone_values = list(range(191)) * num_cycles

merged_data.loc[:, 'zone'] = zone_values[:len(merged_data)]

merged_data.head(193)

merged_data['prob_ind'] = merged_data.groupby('zone')['flooded_final'].transform('sum')

prime_data = merged_data.head(191)

plt.bar(prime_data['zone'], prime_data['prob_ind'] - prime_data['prob_ind'].min())
plt.xlabel('Zone')
plt.ylabel('prob_ind')
plt.title('Grafico Zone vs prob_ind (Prime 191 valori)')
plt.show()

min_prob_ind = merged_data['prob_ind'].min()
max_prob_ind = merged_data['prob_ind'].max()

prob_ind_values = merged_data.head(191)['prob_ind'].values
prob_ind_values

max_indices = [i + np.argmax(prob_ind_values[i:i + 25]) for i in range(0, len(prob_ind_values), 25)]
print("Posizioni dei massimi ogni 25 valori:", max_indices)

valori = list(range(191))
dist_values = []

for valore in valori:
    indice_massimo_precedente = 0
    indice_massimo_successivo = 0

    for i, massimo in enumerate(max_indices):
        if massimo < valore:
            indice_massimo_precedente = i
        else:
            indice_massimo_successivo = i
            break

    distanza_precedente = abs(valore - max_indices[indice_massimo_precedente])
    distanza_successivo = abs(valore - max_indices[indice_massimo_successivo])

    distanza_minima = min(distanza_precedente, distanza_successivo)
    dist_values.append(distanza_minima)

print(dist_values)

dist_neg = [-x for x in dist_values]
merged_data['distanza'] = np.tile(dist_neg, int(np.ceil(len(merged_data) / len(dist_neg))))[:len(merged_data)]

merged_data.head(193)

merged_data.head(10)

Min = merged_data['RainfallIntensity'].min()
Min

count = merged_data['RainfallIntensity'].value_counts()[Min]
print(f"The undetermined values -999 shows {count} times")

mean_value = merged_data[merged_data['RainfallIntensity'] != Min]['RainfallIntensity'].mean()
merged_data.loc[merged_data['RainfallIntensity'] == Min, 'RainfallIntensity'] = mean_value

training_data = merged_data

training_data = pd.get_dummies(training_data, columns=['SurfaceType'])
training_data = pd.get_dummies(training_data, columns=['zone'])

training_data.head(10)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaled = [
    'altitude',
    'DrainageSystemCapacity',
    'GreenSpaceRatio',
    'RainfallIntensity',
    'prob_ind',
    'distanza'
]

training_data[scaled] = scaler.fit_transform(training_data[scaled])

import pickle

pickle.dump(scaler, open('scaler.pkl', 'wb'))

training_data[scaled].boxplot(rot=90)

feature = training_data.columns.values

no = [0, 1, 3, 4, 5, 6]
feature = np.delete(feature, no)

selected_columns = [
    'flooded_init',
    'flooded_final',
    'altitude',
    'RainfallIntensity',
    'init_max_hour',
    'GreenSpaceRatio',
    'DrainageSystemCapacity',
    'prob_ind',
    'distanza'
]

selected_data = training_data[selected_columns]
correlation_matrix = selected_data.corr()

plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Coorrelation Matrix (with selected columns))')
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(x='flooded_final', y='GreenSpaceRatio', data=merged_data)
plt.title('Distribution of GreenSpaceRatio against flooded_final')
plt.xlabel('flooded_final')
plt.ylabel('GreenSpaceRatio')
plt.show()

X = selected_data

from sklearn.decomposition import PCA

X_PCA = X.drop(['flooded_final'], axis=1)
pca2 = PCA()
pca2.fit(X_PCA)

data_pca = pd.DataFrame(pca2.transform(X_PCA))
data_pca

explained_var = pd.DataFrame(pca2.explained_variance_ratio_).transpose()
explained_var

component_7 = pca2.components_[7]
coefficients_df = pd.DataFrame(component_7, index=X_PCA.columns, columns=['Coefficient'])
print(coefficients_df)

import seaborn as sns

ax = sns.barplot(data=explained_var)

no = [5]
feature = np.delete(feature, no)
feature

X = training_data[feature]
y = training_data['flooded_final']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

feature
y_train.value_counts()

from imblearn.under_sampling import RandomUnderSampler
from sklearn.utils.class_weight import compute_class_weight

undersample_ratio_class_0 = 0.44

undersampler = RandomUnderSampler(
    sampling_strategy=undersample_ratio_class_0,
    random_state=42
)

X_train_res, y_train_res = undersampler.fit_resample(X_train, y_train)

print(y_train_res.value_counts())

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn import metrics
from sklearn.metrics import f1_score
from sklearn.metrics import fbeta_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_curve
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.class_weight import compute_sample_weight

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
sample_weights = compute_sample_weight(
    class_weight=dict(zip(np.unique(y_train_res), class_weights)),
    y=y_train_res
)

def hyperp_search_1(classifier, parameters):
    gs = GridSearchCV(
        classifier,
        parameters,
        cv=5,
        scoring='f1',
        verbose=0,
        n_jobs=-1,
        refit=True
    )
    gs = gs.fit(X_train, y_train)
    print("F1_train: %f using %s" % (gs.best_score_, gs.best_params_))
    best_model = gs.best_estimator_
    y_pred = best_model.predict(X_test)
    y_pred_train = best_model.predict(X_train)
    print("F1 train %.3f test %.3f" % (f1_score(y_train, y_pred_train), f1_score(y_test, y_pred)))
    print("PRECISION train %.3f test %.3f" % (precision_score(y_train, y_pred_train), precision_score(y_test, y_pred)))
    print("RECALL train %.3f test %.3f" % (recall_score(y_train, y_pred_train), recall_score(y_test, y_pred)))
    print("")
    print(confusion_matrix(y_test, y_pred))

def hyperp_search_2(classifier, parameters):
    gs = GridSearchCV(
        classifier,
        parameters,
        cv=5,
        scoring='f1',
        verbose=0,
        n_jobs=-1,
        refit=True
    )
    gs = gs.fit(X_train_res, y_train_res)
    print("F1_train: %f using %s" % (gs.best_score_, gs.best_params_))
    best_model = gs.best_estimator_
    y_pred = best_model.predict(X_test)
    y_pred_train_res = best_model.predict(X_train_res)
    print("F1 train %.3f test %.3f" % (f1_score(y_train_res, y_pred_train_res), f1_score(y_test, y_pred)))
    print("PRECISION train %.3f test %.3f" % (precision_score(y_train_res, y_pred_train_res), precision_score(y_test, y_pred)))
    print("RECALL train %.3f test %.3f" % (recall_score(y_train_res, y_pred_train_res), recall_score(y_test, y_pred)))
    print("")
    print(confusion_matrix(y_test, y_pred))

def roc(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)
    fpr, tpr, thresholds1 = metrics.roc_curve(y_test, y_probs[:, 1])
    plt.plot(fpr, tpr, label='ROC')
    plt.plot([0, 1], [0, 1], color='darkblue', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend()
    plt.show()
    auc = metrics.roc_auc_score(y_test, y_probs[:, 1])
    print('AUC: %.2f' % auc)
    return (fpr, tpr)

class_weights = {0: 0.59693718, 1: 3.07898979}

from sklearn.ensemble import RandomForestClassifier

classifier = RandomForestClassifier(class_weight=class_weights, random_state=42)

parameters = {
    'n_estimators': [25, 50, 75],
    'criterion': ['entropy', 'gini'],
    'max_depth': [2, 3],
    'min_samples_split': [4, 5, 10],
    'min_samples_leaf': [4, 5, 10]
}

print("\nNO RESAMPLING")
hyperp_search_1(classifier, parameters)

print("\nWITH RESAMPLING")
hyperp_search_2(classifier, parameters)

model_RF1 = RandomForestClassifier(
    criterion='gini',
    max_depth=3,
    min_samples_leaf=50,
    min_samples_split=100,
    n_estimators=75
)

print("\nNO RESAMPLING")
fpr7, tpr7 = roc(model_RF1, X_train, y_train, X_test, y_test)

model_RF2 = RandomForestClassifier(
    criterion='gini',
    max_depth=3,
    min_samples_leaf=50,
    min_samples_split=100,
    n_estimators=75
)

print("\nWITH RESAMPLING")
fpr_res_7, tpr_res_7 = roc(model_RF2, X_train_res, y_train_res, X_test, y_test)

from sklearn.tree import DecisionTreeClassifier

classifier = DecisionTreeClassifier()

parameters = {
    'criterion': ['entropy', 'gini'],
    'max_depth': [2, 3, 4],
    'min_samples_split': [11, 13, 15],
    'min_samples_leaf': [11, 13, 15]
}

print("\nNO RESAMPLING")
hyperp_search_1(classifier, parameters)

print("\nWITH RESAMPLING")
hyperp_search_2(classifier, parameters)

model_tree1 = DecisionTreeClassifier(
    criterion='gini',
    max_depth=4,
    min_samples_leaf=13,
    min_samples_split=11
)

print("\nNO RESAMPLING")
fpr2, tpr2 = roc(model_tree1, X_train, y_train, X_test, y_test)

model_tree2 = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=4,
    min_samples_leaf=13,
    min_samples_split=11
)

print("\nWITH RESAMPLING")
fpr_res_2, tpr_res_2 = roc(model_tree1, X_train_res, y_train_res, X_test, y_test)

from sklearn.tree import DecisionTreeClassifier
import numpy as np

classifier = DecisionTreeClassifier()

parameters = {
    'criterion': ['entropy', 'gini'],
    'max_depth': [3, 5, 10, 50],
    'min_samples_split': [5, 10],
    'min_samples_leaf': [2, 4]
}

from sklearn.neighbors import KNeighborsClassifier

classifier = KNeighborsClassifier()

parameters = {'n_neighbors': np.arange(3)}

print("\nNO RESAMPLING")
hyperp_search_1(classifier, parameters)

print("\nWITH RESAMPLING")
hyperp_search_2(classifier, parameters)

model_knn1 = KNeighborsClassifier(n_neighbors=3)

print("\nNO RESAMPLING")
fpr1, tpr1 = roc(model_knn1, X_train, y_train, X_test, y_test)

print("\nWITH RESAMPLING")
fpr_res_1, tpr_res_2 = roc(model_knn1, X_train_res, y_train_res, X_test, y_test)

from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("f1_score: ", f1_score(y_test, y_pred))
print("f1_test: ", f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

f3_score = fbeta_score(y_test, y_pred, beta=3)
print("F3_test: %f" % (f3_score))

from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train_res, y_train_res)

y_pred = model.predict(X_test)

print("f1_score: ", f1_score(y_test, y_pred))
print("f1_test: ", f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

f3_score = fbeta_score(y_test, y_pred, beta=3)
print("F3_test: %f" % (f3_score))

y_probs = model.predict_proba(X_test)

print("\nNO RESAMPLING")
fpr3, tpr3 = roc(model, X_train, y_train, X_test, y_test)

print("\nWITH RESAMPLING")
fpr_res_3, tpr_res_3 = roc(model, X_train_res, y_train_res, X_test, y_test)

from sklearn.linear_model import LogisticRegression

classifier = LogisticRegression()

parameters = {
    "C": [1e-1, 1, 10],
    "max_iter": [1000]
}

print("\nNO RESAMPLING")

print("\nWITH RESAMPLING")
hyperp_search_2(classifier, parameters)

model_lr1 = LogisticRegression(C=10, max_iter=1000)

print("\nNO RESAMPLING")
fpr4, tpr4 = roc(model_lr1, X_train, y_train, X_test, y_test)

model_lr2 = LogisticRegression(C=10, max_iter=1000)

print("\nWITH RESAMPLING")
fpr_res_4, tpr_res_4 = roc(model_lr2, X_train_res, y_train_res, X_test, y_test)

from sklearn.svm import SVC

class_weights = {0: 0.59693718, 1: 3.07898979}

classifier = SVC(class_weight=class_weights)

parameters = {
    "kernel": ['linear', 'rbf'],
    "C": [1500],
    "gamma": [1e-4]
}

print("\nNO RESAMPLING")

print("\nWITH RESAMPLING")
hyperp_search_2(classifier, parameters)

model_SVC1 = SVC(C=1500, kernel='linear', gamma=1e-4, probability=True)

print("\nNO RESAMPLING")
fpr5, tpr5 = roc(model_SVC1, X_train, y_train, X_test, y_test)

model_SVC2 = SVC(C=1500, kernel='rbf', gamma=1e-4, probability=True)

print("\nWITH RESAMPLING")
fpr_res_5, tpr_res_5 = roc(model_SVC2, X_train_res, y_train_res, X_test, y_test)

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

classifier = AdaBoostClassifier()

parameters = {
    'n_estimators': [10],
    'learning_rate': [1, 10],
    'estimator': [DecisionTreeClassifier(max_depth=3)]
}

print("\nNO RESAMPLING")

print("\nWITH RESAMPLING")
hyperp_search_2(classifier, parameters)

model_ADA1 = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=3),
    learning_rate=1,
    n_estimators=10
)

print("\nNO RESAMPLING")
fpr8, tpr8 = roc(model_ADA1, X_train, y_train, X_test, y_test)

model_ADA2 = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=3),
    learning_rate=1,
    n_estimators=10
)

print("\nWITH RESAMPLING")
fpr_res_8, tpr_res_8 = roc(model_ADA2, X_train_res, y_train_res, X_test, y_test)

from sklearn.neural_network import MLPClassifier

classifier = MLPClassifier()

parameters = {
    "hidden_layer_sizes": [(2,)],
    "activation": ["tanh"],
    "max_iter": [1000],
    "learning_rate": ["adaptive"],
    "alpha": [0.001]
}

print("\nNO RESAMPLING")
hyperp_search_1(classifier, parameters)

print("\nWITH RESAMPLING")
hyperp_search_2(classifier, parameters)

model_MLP1 = MLPClassifier(
    hidden_layer_sizes=(2,),
    alpha=0.001,
    max_iter=1000,
    learning_rate='adaptive',
    activation='tanh'
)

print("\nNO RESAMPLING")
fpr6, tpr6 = roc(model_MLP1, X_train, y_train, X_test, y_test)

model_MLP2 = MLPClassifier(
    hidden_layer_sizes=(2,),
    alpha=0.001,
    max_iter=1000,
    learning_rate='adaptive',
    activation='tanh'
)

print("\nWITH RESAMPLING")
fpr_res_6, tpr_res_6 = roc(model_MLP2, X_train_res, y_train_res, X_test, y_test)

from sklearn.neural_network import MLPClassifier

model = MLPClassifier(
    hidden_layer_sizes=(2,),
    activation="tanh",
    max_iter=1000,
    learning_rate="adaptive",
    alpha=0.001
)

model.fit(X_train_res, y_train_res)

with open('/content/drive/MyDrive/Colab Notebooks/Project/model_neural_networks.pkl', 'wb') as file:
    pickle.dump(model, file)

path = "/content/drive/MyDrive/Colab Notebooks/Project/test_parameters.csv"
data = pd.read_csv(path)

path = '/content/drive/MyDrive/Colab Notebooks/Project/test/'
new_data = []

for ObservationIndex in data.ObservationIndex:
    file_name = f'{ObservationIndex}.csv'
    csv_data = pd.read_csv(path + file_name)
    csv_data['ObservationIndex'] = ObservationIndex
    new_data.append(csv_data)

merged_data = pd.concat(new_data, ignore_index=True)
merged_data = pd.merge(merged_data, edge_info, on=['head_id', 'tail_id'])
merged_data = pd.merge(merged_data, data, on='ObservationIndex')

merged_data['flooded_init'] = merged_data['flooded_init'].astype(int)

num_cycles = len(merged_data) // 191 + 1
zone_values = list(range(191)) * num_cycles

merged_data.loc[:, 'zone'] = zone_values[:len(merged_data)]

merged_data['prob_ind'] = np.tile(
    prob_ind_values,
    int(np.ceil(len(merged_data) / len(prob_ind_values)))
)[:len(merged_data)]

merged_data['distanza'] = np.tile(
    dist_neg,
    int(np.ceil(len(merged_data) / len(dist_neg)))
)[:len(merged_data)]

merged_data.columns

training_data = merged_data

training_data = pd.get_dummies(training_data, columns=['SurfaceType'])
training_data = pd.get_dummies(training_data, columns=['zone'])

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

scaled = [
    'altitude',
    'DrainageSystemCapacity',
    'GreenSpaceRatio',
    'RainfallIntensity',
    'prob_ind',
    'distanza'
]

training_data[scaled] = scaler.fit_transform(training_data[scaled])

training_data.columns[:15]

col = training_data.columns.values
no = [0, 1, 3, 4, 5, 6, 11]

col = np.delete(col, no)

X_final = training_data[col]
y_final = model.predict(X_final)

y_bool = y_final.astype(bool)

path = '/content/drive/MyDrive/Colab Notebooks/Project/test/'

for ObservationIndex in data.ObservationIndex:
    flooded_final = y_bool[ObservationIndex * 191:(ObservationIndex + 1) * 191]
    file_name = f'{path}{ObservationIndex}.csv'

    csv_data = pd.read_csv(file_name)
    csv_data['flooded_final'] = flooded_final
    csv_data.to_csv(file_name, index=False)