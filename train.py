import os
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import tensorflow as tf
# Enable Metal GPU and set memory growth to prevent crashes on macOS M-series chips
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("GPU memory growth enabled.")
    except RuntimeError as e:
        print(e)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
import json

class FaceDatasetSequence(tf.keras.utils.Sequence):
    def __init__(self, dataset_dir, file_paths, batch_size=32, img_size=128):
        self.dataset_dir = dataset_dir
        self.file_paths = file_paths
        self.batch_size = batch_size
        self.img_size = img_size

    def __len__(self):
        return math.ceil(len(self.file_paths) / self.batch_size)

    def __getitem__(self, idx):
        batch_files = self.file_paths[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        images = []
        ages = []
        genders = []
        
        for filename in batch_files:
            try:
                # Filename format: age_gender_race_date.jpg or _aug_x.jpg
                parts = filename.split('_')
                age = int(parts[0]) / 100.0 # Normalize age
                gender_str = parts[1].lower()
                gender = 1 if gender_str == 'female' else 0 # 0 for male, 1 for female
                
                filepath = os.path.join(self.dataset_dir, filename)
                img = Image.open(filepath).convert('RGB')
                img = img.resize((self.img_size, self.img_size))
                img_array = np.array(img)
                # If we want to simulate BGR for OpenCV compatibility later:
                img_array = img_array[:, :, ::-1] 
                img_array = img_array / 255.0 # Normalize
                
                images.append(img_array)
                ages.append(age)
                genders.append(gender)
            except Exception as e:
                pass # Skip corrupted files or incorrect formats

        if len(images) == 0:
            return np.zeros((0, self.img_size, self.img_size, 3), dtype=np.float32), \
                   {'age_output': np.zeros((0,), dtype=np.float32), 'gender_output': np.zeros((0,), dtype=np.float32)}

        return np.array(images, dtype=np.float32), \
               {'age_output': np.array(ages, dtype=np.float32), 'gender_output': np.array(genders, dtype=np.float32)}

    def on_epoch_end(self):
        np.random.shuffle(self.file_paths)

def build_model(img_size=128):
    inputs = Input(shape=(img_size, img_size, 3))
    
    # Shared Convolutional Layers
    x = Conv2D(32, (3,3), padding='same', activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    
    x = Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    
    x = Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    
    x = Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2,2))(x)
    
    x = GlobalAveragePooling2D()(x)
    
    # Branch 1: Age Regression
    age_x = Dense(128, activation='relu')(x)
    age_x = BatchNormalization()(age_x)
    age_x = Dropout(0.5)(age_x)
    age_output = Dense(1, activation='linear', name='age_output')(age_x)
    
    # Branch 2: Gender Classification
    gender_x = Dense(128, activation='relu')(x)
    gender_x = BatchNormalization()(gender_x)
    gender_x = Dropout(0.5)(gender_x)
    gender_output = Dense(1, activation='sigmoid', name='gender_output')(gender_x)
    
    model = Model(inputs=inputs, outputs=[age_output, gender_output])
    
    model.compile(optimizer='adam',
                  loss={'age_output': 'mse', 'gender_output': 'binary_crossentropy'},
                  metrics={'age_output': 'mae', 'gender_output': 'accuracy'})
    
    return model

def save_history(history):
    with open('history.json', 'w') as f:
        json.dump(history.history, f)
    print("History saved to 'history.json'")

if __name__ == '__main__':
    dataset_dir = 'dataset'
    
    if not os.path.exists(dataset_dir) or len(os.listdir(dataset_dir)) == 0:
        print("Dataset directory is missing or empty! Please run setup_dummy_data.py first, or download the real UTKFace dataset.")
        exit(1)
        
    # Get all valid image files
    all_files = [f for f in os.listdir(dataset_dir) if f.endswith('.jpg')]
    np.random.shuffle(all_files)
    
    # Limit to 8000 images for training
    all_files = all_files[:8000]
    
    # Using 20% of data for validation
    val_split = 0.2
    val_size = int(len(all_files) * val_split)
    train_files = all_files[val_size:]
    val_files = all_files[:val_size]
    
    print(f"Total images: {len(all_files)} | Training: {len(train_files)} | Validation: {len(val_files)}")
    
    def load_data(files, img_size=128):
        images, ages, genders = [], [], []
        for filename in files:
            try:
                parts = filename.split('_')
                age = int(parts[0]) / 100.0 # Normalize age
                gender_str = parts[1].lower()
                gender = 1 if gender_str == 'female' else 0
                filepath = os.path.join(dataset_dir, filename)
                img = Image.open(filepath).convert('RGB')
                img = img.resize((img_size, img_size))
                img_array = np.array(img)
                img_array = img_array[:, :, ::-1] # Simulate BGR
                img_array = img_array / 255.0
                images.append(img_array)
                ages.append(age)
                genders.append(gender)
            except:
                pass
        return np.array(images, dtype=np.float32), \
               {'age_output': np.array(ages, dtype=np.float32), 'gender_output': np.array(genders, dtype=np.float32)}

    print("Loading training data into memory...")
    X_train, Y_train = load_data(train_files)
    print("Loading validation data into memory...")
    X_val, Y_val = load_data(val_files)
    
    model = build_model()
    model.summary()
    
    print("Starting training...")
    history = model.fit(X_train, Y_train, 
                        validation_data=(X_val, Y_val), 
                        batch_size=8,
                        epochs=20)
                        
    model.save('model.h5')
    print("Model saved to 'model.h5'")
    
    save_history(history)
    
    print("Generating training graphs...")
    # Plot Gender Accuracy
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['gender_output_accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_gender_output_accuracy'], label='Val Accuracy')
    plt.title('Gender Classification Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot Age MAE
    plt.subplot(1, 2, 2)
    plt.plot(history.history['age_output_mae'], label='Train MAE')
    plt.plot(history.history['val_age_output_mae'], label='Val MAE')
    plt.title('Age Regression MAE')
    plt.xlabel('Epoch')
    plt.ylabel('Mean Absolute Error')
    plt.legend()
    
    plt.savefig('training_graphs.png')
    print("Graphs saved to 'training_graphs.png'")
