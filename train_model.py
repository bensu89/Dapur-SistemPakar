import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
import os

# --- KONFIGURASI ---
# Pastikan folder utama Anda bernama 'dataset_padi'
# Dan di dalamnya ada 4 folder penyakit tadi
DATASET_DIR = 'dataset' 
IMAGE_SIZE = (224, 224) 
BATCH_SIZE = 32
EPOCHS = 20  # Saya naikkan jadi 20 Epoch agar hasil lebih akurat

# --- CONTEXT 2: DATA LOADING ---
train_datagen = ImageDataGenerator(
    rescale=1./255,         
    rotation_range=20,      
    width_shift_range=0.2,  
    height_shift_range=0.2, 
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

print("⏳ Sedang memuat data training...")
train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

print("⏳ Sedang memuat data validasi...")
validation_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Mengambil jumlah kelas secara otomatis (Harusnya 4)
num_classes = len(train_generator.class_indices)
class_names = list(train_generator.class_indices.keys())

print(f"✅ Ditemukan {num_classes} Kelas: {class_names}")

# --- CONTEXT 3: MODEL ARCHITECTURE ---
model = Sequential([
    Input(shape=(224, 224, 3)),
    
    # Layer 1
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Layer 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Layer 3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    
    # Dense Layer
    Dense(128, activation='relu'),
    Dropout(0.5),

    # Output Layer (Dinamis mengikuti jumlah folder)
    Dense(num_classes, activation='softmax') 
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- START TRAINING ---
print("🚀 Mulai Training... (Ini mungkin memakan waktu 10-20 menit)")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator
)

# --- SIMPAN MODEL ---
model_filename = 'model_padi_final.h5'
model.save(model_filename)
print(f"🎉 SUKSES! Model disimpan sebagai: {model_filename}")

# Simpan label kelas agar urutannya tidak tertukar nanti di web
with open("labels.txt", "w") as f:
    f.write("\n".join(class_names))
print("✅ Urutan label disimpan di labels.txt")