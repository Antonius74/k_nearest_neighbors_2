# Algoritmo K-Nearest Neighbors (K-NN)

## 1. Introduzione e Teoria

K-Nearest Neighbors (K-NN) è uno degli algoritmi di machine learning più semplici e intuitivi. Appartiene alla categoria degli algoritmi di **apprendimento supervisionato** e può essere utilizzato sia per problemi di **classificazione** che di **regressione**.

### Cos'è e come funziona

L'idea fondamentale dietro K-NN è estremamente semplice: "Dimmi con chi vai e ti dirò chi sei". In altre parole, un nuovo punto dati viene classificato in base alla maggioranza delle classificazioni dei suoi "vicini" più prossimi nello spazio delle features.

Ecco come funziona passo dopo passo:

1. **Memorizzazione**: L'algoritmo memorizza semplicemente tutti i dati di training (non "impara" un modello nel senso tradizionale)
2. **Calcolo delle distanze**: Quando arriva un nuovo dato da classificare, l'algoritmo calcola la distanza tra questo nuovo punto e tutti i punti nel dataset di training
3. **Selezione dei vicini**: Vengono selezionati i K punti più vicini (i "vicini" più prossimi)
4. **Decisione**: Per la classificazione, si assegna la classe più frequente tra i vicini; per la regressione, si calcola la media dei valori dei vicini

### Esempi pratici semplici

**Esempio 1: Classificare un frutto sconosciuto**
Immagina di avere un mercato con frutti classificati come "mela" o "arancia" basandoti su due caratteristiche: dolcezza (da 1 a 10) e colore (da 1 a 10, dove 1 è verde e 10 è arancione).

Se abbiamo un nuovo frutto con dolcezza 7 e colore 8, l'algoritmo K-NN (con K=3) cercherà i 3 frutti più vicini nel database. Se 2 sono arance e 1 è mela, classifica il nuovo frutto come "arancia".

**Esempio 2: Prevedere il prezzo di una casa**
Per un appartamento di 80m² in una certa zona, K-NN (con K=5) cercherà i 5 appartamenti più simili per metratura e zona già venduti. Se i loro prezzi sono €200.000, €210.000, €195.000, €205.000 e €190.000, il prezzo previsto sarà la media: €200.000.

La distanza viene tipicamente calcolata usando la **distanza euclidea**:

$$
d(x,y) = \sqrt{\sum_{i=1}^{n}(x_i - y_i)^2}
$$

Dove $x$ e $y$ sono due punti nello spazio n-dimensionale.

## 2. Dati utilizzati (Input/Output)

### Il dataset Iris

Lo script Python utilizza il famoso **dataset Iris**, un classico nell'apprendimento automatico. Questo dataset contiene informazioni su tre specie di fiori Iris: Setosa, Versicolor e Virginica.

### Struttura dell'input (Features)

Il dataset include 4 caratteristiche numeriche per ogni fiore:

1. **Lunghezza del sepalo** (in cm)
2. **Larghezza del sepalo** (in cm)
3. **Lunghezza del petalo** (in cm)
4. **Larghezza del petalo** (in cm)

Queste 4 features rappresentano le dimensioni fisiche dei fiori e costituiscono lo spazio 4-dimensionale in cui opererà l'algoritmo K-NN.

### Output atteso (Target)

L'output è la classificazione della specie del fiore, che può essere:
- 0: Iris Setosa
- 1: Iris Versicolor  
- 2: Iris Virginica

### Esempio numerico del dato grezzo

Ecco come appare un esempio di dato nel dataset:

```
Sepal Length: 5.1 cm
Sepal Width: 3.5 cm
Petal Length: 1.4 cm
Petal Width: 0.2 cm
Specie: Iris Setosa (0)
```

In formato vettoriale per l'algoritmo:
```
Input: [5.1, 3.5, 1.4, 0.2]
Output: 0
```

Il dataset completo contiene 150 esempi, 50 per ogni specie.

## 3. Analisi del codice

### Preprocessing dei dati

```python
iris = load_iris()
X = iris.data
y = iris.target
```

Il codice inizia caricando il dataset Iris dalla libreria scikit-learn. `X` contiene tutte le features (150 esempi × 4 caratteristiche), mentre `y` contiene le etichette delle classi (150 valori).

### Divisione train/test

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
```

Dividiamo i dati in due parti:
- **Training set** (70%): 105 esempi utilizzati per "addestrare" l'algoritmo (cioè memorizzare i dati)
- **Test set** (30%): 45 esempi utilizzati per valutare le prestazioni

Il parametro `random_state=42` garantisce che la divisione sia riproducibile.

### Creazione e training del modello

```python
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
```

Creiamo un classificatore K-NN con K=3 vicini. Il metodo `.fit()` non fa un vero "addestramento" ma semplicemente memorizza i dati di training. La complessità computazionale è praticamente nulla in questa fase.

### Predizione

```python
y_pred = knn.predict(X_test)
```

Per ogni punto nel test set, l'algoritmo:
1. Calcola la distanza euclidea tra il punto di test e tutti i punti di training
2. Seleziona i 3 punti più vicini (i "vicini")
3. Assegna la classe più frequente tra questi vicini

La formula della distanza euclidea per due punti in 4 dimensioni:

$$
d = \sqrt{(x_1 - x'_1)^2 + (x_2 - x'_2)^2 + (x_3 - x'_3)^2 + (x_4 - x'_4)^2}
$$

### Metriche di valutazione

```python
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)
```

**Accuracy**: Percentuale di classificazioni corrette

$$
Accuracy = \frac{\text{Numero di predizioni corrette}}{\text{Numero totale di predizioni}}
$$

**Matrice di confusione**: Mostra i veri positivi, falsi positivi, veri negativi e falsi negativi per ogni classe.

**Classification report**: Fornisce precision, recall e F1-score per ogni classe:

$$
Precision = \frac{\text{Veri Positivi}}{\text{Veri Positivi} + \text{Falsi Positivi}}
$$

$$
Recall = \frac{\text{Veri Positivi}}{\text{Veri Positivi} + \text{Falsi Negativi}}
$$

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
$$

### Visualizzazione dei risultati

La parte finale del codice crea visualizzazioni per:
- Mostrare come i punti vengono classificati nello spazio delle prime due dimensioni
- Evidenziare eventuali errori di classificazione
- Mostrare graficamente il confine decisionale

Questo aiuta a capire visivamente come l'algoritmo sta prendendo le sue decisioni e dove potrebbero esserci problemi di classificazione.