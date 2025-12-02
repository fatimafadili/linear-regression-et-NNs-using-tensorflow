📊 Linear Regression & Neural Networks avec TensorFlow
🎯 Introduction
Ce projet éducatif combine régression linéaire et réseaux de neurones en utilisant TensorFlow. Il couvre à la fois les implémentations manuelles (from scratch) et les approches modernes avec les frameworks de deep learning.

📁 Structure du Projet
text
linear-regression-et-NNs-using-tensorflow/
│
├── 📄 README.md                          # Ce fichier
│
├── 📁 01_linear_regression/              # Régression linéaire
│   ├── 📘 manual_implementation.ipynb    # Implémentation manuelle
│   ├── 📘 sklearn_implementation.ipynb   # Avec scikit-learn
│   └── 📘 tensorflow_implementation.ipynb # Avec TensorFlow
│
├── 📁 02_neural_networks/                # Réseaux de neurones
│   ├── 📘 basic_nn.ipynb                 # NN basique
│   ├── 📘 deep_nn.ipynb                  # NN profond
│   └── 📘 cnn_example.ipynb              # CNN exemple
│
├── 📁 03_nlp_basics/                     # NLP introduction
│   ├── 📘 tokenization.ipynb             # Tokenization
│   ├── 📘 embeddings.ipynb               # Word embeddings
│   └── 📘 text_classification.ipynb      # Classification de texte
│
├── 📁 src/                               # Code source
│   ├── 🐍 linear_regression.py
│   ├── 🐍 neural_network.py
│   └── 🐍 utils.py
│
├── 📁 data/                              # Données
│   ├── 📊 synthetic_data.csv
│   └── 📊 example_datasets/
│
└── requirements.txt                      # Dépendances
🚀 Installation
bash
# 1. Cloner le projet
git clone https://github.com/votre-username/linear-regression-NN-tensorflow.git
cd linear-regression-NN-tensorflow

# 2. Créer l'environnement virtuel
python -m venv venv

# 3. Activer l'environnement
# Windows :
venv\Scripts\activate
# Mac/Linux :
source venv/bin/activate

# 4. Installer les dépendances
pip install -r requirements.txt
requirements.txt :

text
tensorflow>=2.8.0
numpy>=1.21.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
pandas>=1.3.0
jupyter>=1.0.0
📚 Contenu Détaillé
Partie 1 : Régression Linéaire
1.1 Implémentation Manuelle (From Scratch)
python
import numpy as np
import matplotlib.pyplot as plt

# Génération de données
np.random.seed(0)
X = 2 * np.random.rand(30, 1)
y = 4 + 3 * X + np.random.randn(30, 1)

def lost_function(X, y, theta0, theta1):
    """Fonction de coût MSE"""
    m = len(X)
    y_hat = theta0 + theta1 * X
    return 1/(2*m) * np.sum((y_hat - y)**2)

def gradient_descent(X, y, theta0, theta1, alpha, n_iterations):
    """Algorithme de descente de gradient"""
    m = len(X)
    for i in range(n_iterations):
        y_hat = theta0 + theta1 * X
        theta0 = theta0 - alpha * 1/m * np.sum(y_hat - y)
        theta1 = theta1 - alpha * 1/m * np.sum((y_hat - y) * X)
    return theta0, theta1

# Entraînement
theta0 = 0
theta1 = 0
alpha = 0.1
n_iterations = 1000
theta0, theta1 = gradient_descent(X, y, theta0, theta1, alpha, n_iterations)

print(f"theta0: {theta0}")
print(f"theta1: {theta1}")
print(f"Fonction de coût: {lost_function(X, y, theta0, theta1)}")

# Visualisation
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(X, y, "b.", label="Données réelles")
plt.plot(X, theta0 + theta1 * X, "r-", label="Régression")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.title("Régression Linéaire")

plt.subplot(1, 2, 2)
loss_history = []
for i in range(100):
    theta0_temp, theta1_temp = gradient_descent(X, y, 0, 0, alpha, i)
    loss_history.append(lost_function(X, y, theta0_temp, theta1_temp))
plt.plot(range(100), loss_history)
plt.xlabel("Itérations")
plt.ylabel("Fonction de coût")
plt.title("Convergence de la descente de gradient")

plt.tight_layout()
plt.show()
1.2 Avec Scikit-learn
python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Création et entraînement du modèle
model = LinearRegression()
model.fit(X, y)

# Prédictions
y_pred = model.predict(X)

# Évaluation
mse = mean_squared_error(y, y_pred)
print(f"Scikit-learn - Coefficient: {model.coef_[0][0]}")
print(f"Scikit-learn - Intercept: {model.intercept_[0]}")
print(f"Scikit-learn - MSE: {mse}")
1.3 Avec TensorFlow/Keras
python
import tensorflow as tf
from tensorflow import keras

# Création du modèle
model = keras.Sequential([
    keras.layers.Dense(1, input_shape=(1,))
])

# Compilation
model.compile(
    optimizer='sgd',
    loss='mse',
    metrics=['mse']
)

# Entraînement
history = model.fit(
    X, y,
    epochs=100,
    verbose=0
)

# Évaluation
loss = model.evaluate(X, y, verbose=0)
print(f"TensorFlow - Loss: {loss}")

# Récupération des poids
weights = model.get_weights()
print(f"TensorFlow - theta0: {weights[1][0]}")
print(f"TensorFlow - theta1: {weights[0][0][0]}")
Partie 2 : Réseaux de Neurones
2.1 NN Basique pour Régression
python
def create_regression_nn():
    """Crée un réseau de neurones pour régression"""
    model = keras.Sequential([
        # Couche d'entrée
        keras.layers.Dense(64, activation='relu', input_shape=(1,)),
        
        # Couches cachées
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(16, activation='relu'),
        
        # Couche de sortie (pas d'activation pour régression)
        keras.layers.Dense(1)
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    return model

# Création et entraînement
nn_model = create_regression_nn()
history = nn_model.fit(
    X, y,
    epochs=200,
    validation_split=0.2,
    verbose=0
)

# Visualisation des résultats
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Courbe d'apprentissage
axes[0].plot(history.history['loss'], label='Train')
axes[0].plot(history.history['val_loss'], label='Validation')
axes[0].set_title('Courbe de perte')
axes[0].legend()

# Prédictions vs Réel
X_test = np.linspace(0, 2, 100).reshape(-1, 1)
y_pred = nn_model.predict(X_test)
axes[1].scatter(X, y, alpha=0.5, label='Données')
axes[1].plot(X_test, y_pred, 'r-', label='Prédictions')
axes[1].set_title('Prédictions du NN')
axes[1].legend()

# Distribution des erreurs
errors = y - nn_model.predict(X)
axes[2].hist(errors, bins=20, edgecolor='black')
axes[2].set_title('Distribution des erreurs')
axes[2].set_xlabel('Erreur')
axes[2].set_ylabel('Fréquence')

plt.tight_layout()
plt.show()
2.2 NN pour Classification (Exemple)
python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Génération de données de classification
X_cls, y_cls = make_classification(
    n_samples=1000,
    n_features=20,
    n_classes=2,
    random_state=42
)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

def create_classification_nn(input_dim):
    """Crée un NN pour classification binaire"""
    model = keras.Sequential([
        keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    return model

# Entraînement du modèle de classification
cls_model = create_classification_nn(X_train.shape[1])
history_cls = cls_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Évaluation
test_loss, test_acc, test_precision, test_recall = cls_model.evaluate(
    X_test, y_test, verbose=0
)
print(f"\nPerformance sur le test set:")
print(f"Accuracy: {test_acc:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
Partie 3 : NLP avec TensorFlow
3.1 Tokenization de Base
python
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Exemple de données texte
sentences = [
    'I love my dog',
    'I love my cat',
    'You love my dog!',
]

print("Sentences originales:", sentences)

# Tokenization basique
tokenizer = Tokenizer(num_words=100)
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index
print("\nVocabulaire créé:", word_index)

# Conversion en séquences
sequences = tokenizer.texts_to_sequences(sentences)
print("\nSéquences:", sequences)

# Test avec nouvelles phrases
new_sentence = ["I love my phone"]
new_sequences = tokenizer.texts_to_sequences(new_sentence)
print("\nNouvelle séquence (sans OOV):", new_sequences)
# Note: 'phone' n'est pas dans le vocabulaire

# Reconstruction en texte
sen_after = tokenizer.sequences_to_texts(new_sequences)
print("Phrase après tokenization:", sen_after)
3.2 Gestion des Mots Inconnus (OOV)
python
# Tokenizer avec OOV token
tokenizer_oov = Tokenizer(num_words=100, oov_token="<OOV>")
tokenizer_oov.fit_on_texts(sentences)

# Vocabulaire avec OOV
word_index_oov = tokenizer_oov.word_index
print("Vocabulaire avec OOV:", word_index_oov)

# Test avec la même nouvelle phrase
new_sequences_oov = tokenizer_oov.texts_to_sequences(new_sentence)
print("Nouvelle séquence (avec OOV):", new_sequences_oov)
# Maintenant 'phone' est remplacé par <OOV>
3.3 Padding des Séquences
python
# Padding pour uniformiser les longueurs
padded_sequences = pad_sequences(
    sequences,
    maxlen=10,           # Longueur maximale
    padding='post',      # Remplir à la fin
    truncating='post'    # Tronquer à la fin si nécessaire
)

print("Séquences avant padding:", sequences)
print("Séquences après padding:", padded_sequences)

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Avant padding
axes[0].imshow(np.array(sequences)[:, :, np.newaxis], cmap='viridis', aspect='auto')
axes[0].set_title('Séquences avant padding')
axes[0].set_xlabel('Position dans la séquence')
axes[0].set_ylabel('Phrase')

# Après padding
axes[1].imshow(padded_sequences[:, :, np.newaxis], cmap='viridis', aspect='auto')
axes[1].set_title('Séquences après padding')
axes[1].set_xlabel('Position dans la séquence')

plt.tight_layout()
plt.show()
🎮 Guide d'Utilisation
Mode Interactif (Jupyter)
bash
# Lancer Jupyter
jupyter notebook

# Ou utiliser les notebooks spécifiques :
# 1. Pour la régression linéaire : 01_linear_regression/manual_implementation.ipynb
# 2. Pour les réseaux de neurones : 02_neural_networks/basic_nn.ipynb
# 3. Pour le NLP : 03_nlp_basics/tokenization.ipynb
Mode Script
python
# Exécuter un script spécifique
python src/linear_regression.py
python src/neural_network.py
📊 Comparaison des Approches
Méthode	Avantages	Inconvénients	Cas d'usage
Régression Linéaire (manuelle)	Compréhension profonde, contrôle total	Lent, code verbose	Apprentissage pédagogique
Scikit-learn	Simple, rapide, beaucoup d'options	Moins flexible pour NN	Prototypage rapide
TensorFlow/Keras	Scalable, GPU support, NN avancés	Courbe d'apprentissage	Production, recherche
🧪 Exercices Pratiques
Exercice 1 : Régression Polynomiale
python
"""
Objectif : Étendre la régression linéaire à polynomiale
1. Générer des données non-linéaires
2. Ajouter des features polynomiales
3. Adapter le modèle manuel
4. Comparer avec sklearn PolynomialFeatures
"""
Exercice 2 : Régularisation
python
"""
Objectif : Implémenter Ridge et Lasso regression
1. Ajouter la régularisation L2 (Ridge)
2. Implémenter la régularisation L1 (Lasso)
3. Visualiser l'effet sur les coefficients
"""
Exercice 3 : NLP Pipeline Complet
python
"""
Objectif : Créer un pipeline NLP complet
1. Charger un dataset texte (ex: IMDB reviews)
2. Implémenter tout le preprocessing
3. Créer un modèle de classification
4. Évaluer les performances
"""
📈 Visualisation des Résultats
Fonctions Utilitaires de Visualisation
python
def plot_comparison(X, y, models_dict):
    """
    Compare plusieurs modèles de régression
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot des données et prédictions
    axes[0, 0].scatter(X, y, alpha=0.5, label='Données')
    X_plot = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    
    for name, model in models_dict.items():
        if hasattr(model, 'predict'):
            y_pred = model.predict(X_plot)
        else:
            # Pour les modèles manuels
            theta0, theta1 = model
            y_pred = theta0 + theta1 * X_plot
            
        axes[0, 0].plot(X_plot, y_pred, label=name)
    
    axes[0, 0].set_title('Comparaison des modèles')
    axes[0, 0].legend()
    axes[0, 0].set_xlabel('X')
    axes[0, 0].set_ylabel('y')
    
    # Distribution des erreurs
    for i, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, 'predict'):
            errors = y - model.predict(X)
        else:
            theta0, theta1 = model
            errors = y - (theta0 + theta1 * X)
            
        axes[0, 1].hist(errors, alpha=0.5, label=name, bins=20)
    
    axes[0, 1].set_title('Distribution des erreurs')
    axes[0, 1].legend()
    axes[0, 1].set_xlabel('Erreur')
    axes[0, 1].set_ylabel('Fréquence')
    
    # Courbe d'apprentissage (si disponible)
    if 'history' in models_dict.get('TensorFlow', {}):
        history = models_dict['TensorFlow']['history']
        axes[1, 0].plot(history.history['loss'], label='Train')
        axes[1, 0].plot(history.history['val_loss'], label='Validation')
        axes[1, 0].set_title('Courbe d\'apprentissage')
        axes[1, 0].legend()
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
    
    # Matrice de confusion (pour classification)
    # ... code pour classification ...
    
    plt.tight_layout()
    plt.show()
