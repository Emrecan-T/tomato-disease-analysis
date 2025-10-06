# --- Gerekli Kütüphaneler ---
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_auc_score, roc_curve

# --- Modeli Yükle ---
model = tf.keras.models.load_model('model_kayit.h5')




# --- Test Verisini Hazırla (ImageDataGenerator) ---
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

base_dir = 'data'
img_height = 128
img_width = 128
batch_size = 32

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    os.path.join(base_dir, 'test'),
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)



# --- Tahmin Yap ---
y_probs = model.predict(test_generator)  # Sigmoid çıktısı
y_true = test_generator.classes









# --- ROC AUC Hesapla ---
auc = roc_auc_score(y_true, y_probs)
print(f"ROC AUC Skoru: {auc:.4f}")





# --- ROC Eğrisi Çiz ---
fpr, tpr, thresholds = roc_curve(y_true, y_probs)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', label=f'ROC Eğrisi (AUC = {auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Eğrisi')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
