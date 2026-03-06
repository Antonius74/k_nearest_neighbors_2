from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd

# Caricamento del dataset Breast Cancer
dataset = load_breast_cancer()
X = dataset.data
y = dataset.target
feature_names = dataset.feature_names
target_names = dataset.target_names

# Divisione in training set e test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Preprocessing: scaling dei dati
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Inizializzazione del modello K-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5)

# Addestramento del modello
knn.fit(X_train_scaled, y_train)

# Predizioni sul test set
y_pred = knn.predict(X_test_scaled)

# Valutazione del modello
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, target_names=target_names)

# Risultati delle metriche di valutazione
print("Accuracy: {:.4f}".format(accuracy))
print("\nMatrice di Confusione:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)

# Ricerca del k ottimale
k_range = range(1, 31)
accuracies = []

for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    y_pred_temp = knn_temp.predict(X_test_scaled)
    accuracies.append(accuracy_score(y_test, y_pred_temp))

# Trovare il k con la massima accuracy
best_k = k_range[accuracies.index(max(accuracies))]
print(f"\nK ottimale: {best_k} con accuracy: {max(accuracies):.4f}")

# Addestramento del modello finale con k ottimale
final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_train_scaled, y_train)
final_y_pred = final_knn.predict(X_test_scaled)

# Valutazione del modello finale
final_accuracy = accuracy_score(y_test, final_y_pred)
final_conf_matrix = confusion_matrix(y_test, final_y_pred)
final_class_report = classification_report(y_test, final_y_pred, target_names=target_names)

print("\n=== RISULTATI FINALI CON K OTTIMALE ===")
print("Accuracy finale: {:.4f}".format(final_accuracy))
print("\nMatrice di Confusione finale:")
print(final_conf_matrix)
print("\nClassification Report finale:")
print(final_class_report)