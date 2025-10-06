import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf

# Modeli yükle
model = tf.keras.models.load_model('model_kayit.h5')





# Görseli işle
def preprocess_image(image_path):
    img = Image.open(image_path).resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array





# Tahmin fonksiyonu
def predict_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = Image.open(file_path).resize((200, 200))
        tk_img = ImageTk.PhotoImage(img)
        image_label.config(image=tk_img)
        image_label.image = tk_img

        img_array = preprocess_image(file_path)
        prediction = model.predict(img_array)[0][0]

        if prediction > 0.5:
            result_label.config(text=f"Sonuç: Sağlıklı ({prediction:.2%})", fg="green")
        else:
            result_label.config(text=f"Sonuç: Hastalıklı ({(1 - prediction):.2%})", fg="red")




# Arayüz
window = tk.Tk()
window.title("Domates Hastalık Tahmini")
window.geometry("400x450")

btn = tk.Button(window, text="Görsel Seç ve Tahmin Et", command=predict_image, font=("Arial", 12))
btn.pack(pady=10)

image_label = tk.Label(window)
image_label.pack(pady=10)

result_label = tk.Label(window, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=20)

window.mainloop()
