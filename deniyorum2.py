# --- GEREKLİ KÜTÜPHANELER ---
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score




# --- VERİ PARAMETRELERİ (VERİYİ ÇEKME)---
base_dir = 'data'
img_height = 128
img_width = 128
batch_size = 32








# --- VERİ ARTIRMA (AUGMENTATION) eğitim için verileri uygun hale getirme.---
train_datagen = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1. / 255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(base_dir, 'train'),
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=True
)


test_generator = test_datagen.flow_from_directory(
    os.path.join(base_dir, 'test'),
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False
)









# --- CNN MODELİ ---
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(0.001), input_shape=(img_height, img_width, 3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.3),

    layers.Conv2D(128, (3, 3), activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.4),

    layers.Flatten(),
    layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])




# --- MODEL DERLEME ---
model.compile(optimizer=Adam(learning_rate=0.00005),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()






# --- CALLBACKS: ERKEN DURDURMA + MODEL KAYIT (5 epoch boyunca iyileşmezse modeli durdurur.) ---
checkpoint_path = 'model_kayit.h5'
checkpoint = ModelCheckpoint(filepath=checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1)
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)







# --- MODELİ EĞİT ---
history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=50,
    callbacks=[early_stop, checkpoint],
    verbose=1
)






# --- EĞİTİM GRAFİKLERİ ---
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.title('Model Doğruluğu')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.legend()



plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
plt.title('Model Kaybı')
plt.xlabel('Epoch')
plt.ylabel('Kayıp')
plt.legend()
plt.tight_layout()
plt.show()





# --- PERFORMANS METRİKLERİ(hastalık, sağlık belirleme) ---
print("\n--- TEST METRİKLERİ ---")
y_probs = model.predict(test_generator)
y_pred = (y_probs > 0.5).astype(int).flatten()
y_true = test_generator.classes
class_names = list(test_generator.class_indices.keys())







# Sınıflandırma Raporu
print("\nSınıflandırma Raporu:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


# F1 Skoru
f1 = f1_score(y_true, y_pred)
print(f"F1 Skoru (macro): {f1:.4f}")


# Karışıklık Matrisi (confusion_matrix)
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()




# --- KAYIT BİLGİSİ ---
print(f"\nModel başarıyla kaydedildi: {checkpoint_path}")



#precision: modelin pozitif olarak tahmin ettiklerinin ne kadarının gerçekten doğru olduğunu gösterir.
#recall: gerçek pozitif örneklerin ne kadarının model tarafından doğru şekilde tahmin edildiğini

#Sınıflandırma Raporu:
#
#             precision    recall  f1-score   support
#
#    diseased     1.0000    0.9911    0.9955       225
#     healthy     0.9912    1.0000    0.9956       225

#    accuracy                         0.9956       450
#   macro avg     0.9956    0.9956    0.9956       450
#weighted avg     0.9956    0.9956    0.9956       450




#F1 Skoru (macro): 0.9956





