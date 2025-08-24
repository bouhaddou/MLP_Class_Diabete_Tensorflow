# importation des bibliotiques
import numpy as np
import random
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproductibilité ---------------------------------------------------------
seed = 42
np.random.seed(seed)
random.seed(seed)
tf.random.set_seed(seed)
# Chargement  des données ---------------------------------
data = pd.read_csv("diabetes.csv")

# X: 8 features, y: colonne binaire "Outcome"
X = data.drop("Outcome", axis=1).values
y = data["Outcome"].values.reshape(-1, 1)

assert X.shape[0] == y.shape[0], "Le nombre d'échantillons de X et y doit correspondre."
assert X.shape[1] == 8, f"Attendu 8 features, obtenu {X.shape[1]}."
assert set(np.unique(y.ravel())).issubset({0, 1}), "y doit contenir uniquement 0/1."

# Normalisation (z-score) --------------------------------------------------
X = (X - X.mean(axis=0)) / X.std(axis=0)


# Split train/val/test: 60/20/20 ------------------------------------------
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=seed)
assert X_train.shape[0] + X_val.shape[0] + X_test.shape[0] == X.shape[0], "Les tailles train/val/test doivent sommer au total."

# Construction du modèle Keras --------------------------------------------
layer_sizes = [8, 16, 8, 1]
learning_rate = 0.01

# Vérifs d'arguments comme dans la classe originale
assert isinstance(layer_sizes, list) and len(layer_sizes) >= 2,"layer_sizes doit être une liste avec au moins 2 éléments."
assert all(isinstance(s, int) and s > 0 for s in layer_sizes),"Toutes les tailles de couches doivent être des entiers positifs."
assert isinstance(learning_rate, (int, float)) and learning_rate > 0, "Le learning rate doit être un nombre positif."

model = keras.Sequential([
layers.Input(shape=(layer_sizes[0],)),
layers.Dense(layer_sizes[1], activation="relu",kernel_initializer=keras.initializers.HeNormal(seed=seed)),
layers.Dense(layer_sizes[2], activation="relu",kernel_initializer=keras.initializers.HeNormal(seed=seed)),
layers.Dense(layer_sizes[3], activation="sigmoid")
])

# Compilation --------------------------------------------------------------
# Binary cross-entropy + accuracy, comme le code d'origine
model.compile(
optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
loss=keras.losses.BinaryCrossentropy(),
metrics=[keras.metrics.BinaryAccuracy(name="accuracy")]
)


# 7) Entraînement -------------------------------------------------------------
epochs = 100
batch_size = 32

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epochs,
    batch_size=batch_size,
    verbose=1,
    callbacks=callbacks
)

# 8) Évaluation sur train/val/test -------------------------------------------
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)

y_prob_test = model.predict(X_test)
y_pred_test = (y_prob_test >= 0.5).astype(int)

test_loss = keras.losses.binary_crossentropy(
    tf.convert_to_tensor(y_test, dtype=tf.float32),
    tf.convert_to_tensor(y_prob_test, dtype=tf.float32)
).numpy().mean()

test_acc = (y_pred_test == y_test).mean()

assert 0 <= train_acc <= 1 and 0 <= val_acc <= 1 and 0 <= test_acc <= 1,"Les accuracies doivent être dans [0, 1]."

print(f"\nRésumé des performances:")
print(f"Train   — Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
print(f"Val     — Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
print(f"Test    — Loss: {test_loss:.4f} | Acc: {test_acc:.4f}")

# 9) Rapport de classification + matrice de confusion -------------------------
print("\nRapport de classification (Test set):")
print(classification_report(y_test, y_pred_test, digits=4))

cm = confusion_matrix(y_test, y_pred_test)
print("Matrice de confusion:")
print(cm)

# 10) Courbes de loss/accuracy ------------------------------------------------
# Récupération de l'historique
hist = history.history
train_losses = hist.get("loss", [])
val_losses = hist.get("val_loss", [])
train_accuracies = hist.get("accuracy", [])
val_accuracies = hist.get("val_accuracy", [])

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label="train loss")
plt.plot(val_losses, label="val loss")
plt.title("Courbe de perte")
plt.xlabel("Époque")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label="train accuracies")
plt.plot(val_accuracies, label="val accuracies")
plt.title("Courbe d'accuracies")
plt.xlabel("Époque")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.show()

