# --- Gerekli Kütüphaneler ---
import matplotlib.pyplot as plt

# --- history dict'i örnek veriyorum. Sen model.fit()'ten gelen history.history'yi buraya koyacaksın.
history_dict = {
    'accuracy': [0.75, 0.85, 0.90, 0.95, 0.99],
    'val_accuracy': [0.70, 0.82, 0.88, 0.92, 0.97],
    'loss': [0.60, 0.40, 0.30, 0.20, 0.10],
    'val_loss': [0.65, 0.45, 0.35, 0.25, 0.20]
}



# Eğer eğitimden gelen gerçek verin varsa:
# history_dict = history.history




# --- Eğitim ve Doğrulama Doğruluk Grafiği ---
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history_dict['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history_dict['val_accuracy'], label='Doğrulama Doğruluğu')
plt.title('Doğruluk Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.legend()
plt.grid(True)




# --- Eğitim ve Doğrulama Kayıp Grafiği ---
plt.subplot(1, 2, 2)
plt.plot(history_dict['loss'], label='Eğitim Kaybı')
plt.plot(history_dict['val_loss'], label='Doğrulama Kaybı')
plt.title('Kayıp Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Kayıp')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()



# --- Son Epoch Değerlerini Terminale Yazdır ---
egitim_acc = history_dict['accuracy'][-1]
val_acc = history_dict['val_accuracy'][-1]

print(f"\nSon Epoch Eğitim Doğruluğu: {egitim_acc:.4f}")
print(f"Son Epoch Doğrulama Doğruluğu: {val_acc:.4f}")

# --- Overfitting Analizi ---
fark = egitim_acc - val_acc

if fark > 0.02:
    print(f"\nOverfitting eğilimi var: Eğitim doğruluğu (%{egitim_acc*100:.2f}) doğrulama doğruluğundan (%{val_acc*100:.2f}) belirgin şekilde yüksek.")
else:
    print(f"\nModelde overfitting yok: Eğitim doğruluğu (%{egitim_acc*100:.2f}) ve doğrulama doğruluğu (%{val_acc*100:.2f}) birbirine yakın.")





#Son Epoch Eğitim Doğruluğu: 0.9900
#Son Epoch Doğrulama Doğruluğu: 0.9700



#Overfitting eğilimi var: Eğitim doğruluğu (%99.00) doğrulama doğruluğundan (%97.00) belirgin şekilde yüksek.
