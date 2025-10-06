import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# MODELİ YÜKLE
model = load_model("model_kayit.h5")  # eğitim sırasında kaydedilen model dosyan

# SINIF İSİMLERİ (0 → diseased, 1 → healthy) — test_generator.class_indices ile aynı sırada olmalı
class_names = ['diseased', 'healthy']

# TAHMİN YAPILACAK GÖRSELLERİN DİZİNİ
prediction_folder = "data/prediction"

# Tüm görselleri sırayla tahmin et
for img_name in os.listdir(prediction_folder):
    if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue  # resim değilse atla

    img_path = os.path.join(prediction_folder, img_name)

    # Görseli yükle ve modelin beklediği boyuta getir (128x128 çünkü eğitimde o kullanıldı)
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0  # normalize et
    img_array = np.expand_dims(img_array, axis=0)  # batch boyutu ekle

    # TAHMİN
    prediction = model.predict(img_array)[0][0]  # sigmoid çıktısı (0-1)
    predicted_class = class_names[1] if prediction >= 0.5 else class_names[0]

    # SONUCU YAZDIR
    print(f"{img_name} → Tahmin: {predicted_class} ({prediction:.2%})")
