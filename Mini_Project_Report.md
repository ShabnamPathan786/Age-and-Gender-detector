# MINI-PROJECT REPORT
Project Title: Gender and Age Detection Using Deep Learning on UTKFace Dataset
Student Name: [Your Name]
Roll No: [Your Roll Number]
Course/Subject: Deep Learning
Institution Name: [Your Institution Name]
Guide/Instructor Name: [Instructor Name]
Submission Date: [Submission Date]

## 2. ABSTRACT
**Problem Statement**
Facial images contain valuable demographic information such as gender and age. Automatically detecting these attributes has numerous real-world applications but remains challenging due to variations in lighting, pose, facial expressions, and aging patterns.

**Approach/Method Used**
This project implements a custom deep Convolutional Neural Network (CNN) with a multi-output architecture using TensorFlow/Keras. The model simultaneously predicts gender (binary classification) and age (regression) from facial images. The network consists of a shared convolutional base with three `Conv2D` layers (with max pooling), followed by a dense layer with dropout for regularization, leading to two separate output heads. For inference, OpenCV's DNN module is used for face detection before passing the cropped face to the custom model.

**Dataset Used**
A subset of the UTKFace dataset containing 1,000 cropped facial images with age and gender labels was used. The dataset was split into 80% training (800 images) and 20% validation (200 images), loaded dynamically using a custom data generator.

**Key Results**
The multi-output model successfully learned generalized facial structures to predict both age and gender, balancing the gradients from regression and classification heads. The custom `model.h5` integrates seamlessly into an OpenCV deployment script, providing rapid, real-world inference.

**Conclusion**
A custom deep CNN can effectively perform simultaneous gender classification and age regression from facial images, demonstrating the practical viability of deep learning for real-time demographic analysis systems when paired with optimized face detection pipelines.

## 3. INTRODUCTION
### 3.1 Overview of Deep Learning
Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers to automatically learn hierarchical representations from data. Convolutional Neural Networks (CNNs) have revolutionized computer vision tasks by effectively capturing spatial hierarchies in image data through convolutional, pooling, and fully connected layers, outperforming traditional hand-crafted feature methods.

### 3.2 Background of the Problem Domain
Automatic gender and age estimation from facial images is an active research area in computer vision. These attributes are among the most salient demographic characteristics conveyed by human faces. Estimating age is particularly challenging due to complex aging patterns and variations in genetics. Gender classification faces challenges from pose and lighting variations.

### 3.3 Importance of the Problem
Automated demographic analysis is crucial for:
*   Creating personalized user experiences
*   Generating analytics for retail environments
*   Enhancing access control systems
*   Processing thousands of images per second accurately and efficiently

### 3.4 Key Challenges in Solving the Problem
*   **Illumination Variations:** Different lighting conditions affect facial appearance.
*   **Pose Variations:** Non-frontal faces and extreme head poses are harder to analyze.
*   **Occlusions:** Glasses, hats, and masks hide facial features.
*   **Dataset Bias:** Limited exposure to rare demographics in smaller datasets.

## 4. PROBLEM STATEMENT
### 4.1 Problem Definition
Given a facial image as input, develop a deep neural network model that can locate human faces and simultaneously predict:
1.  **Gender:** Binary classification (Male = 0, Female = 1)
2.  **Age:** Regression (continuous value)

### 4.2 Input
*   Facial image (RGB format)
*   Detected face resized to 128×128 pixels
*   Normalized pixel values in range [0, 1]

### 4.3 Expected Output
*   Bounding boxes around detected faces
*   Gender prediction: "Male" or "Female"
*   Age prediction: Integer value in years

### 4.4 Type of Task
*   Face Detection (Object Detection)
*   Multi-task learning combining Binary Classification (Gender) and Regression (Age)

## 5. OBJECTIVES
### 5.1 What the Project Aims to Achieve
1.  Design and train a custom Convolutional Neural Network (CNN) from scratch for demographic analysis.
2.  Implement a multi-output architecture capable of handling classification and regression simultaneously.
3.  Achieve real-time or near real-time performance on standard computing hardware using an OpenCV deployment pipeline.
4.  Create a complete end-to-end pipeline from data loading, training, to inference on static images.

### 5.2 Learning Outcomes
*   Understanding of CNN architecture design for multi-output tasks
*   Practical experience with Keras/TensorFlow framework and OpenCV
*   Dataset preprocessing, multi-loss optimization, and custom data generators
*   Handling regression and classification together in a single model

## 6. LITERATURE REVIEW
### 6.1 Related Research Work 1: "Age and Gender Classification Using Convolutional Neural Networks"
*   **Authors:** Levi and Hassner (2015)
*   **Methods Used:** Proposed a simplistic AlexNet-like architecture to prevent overfitting.
*   **Relevance:** Our deployment pipeline and network simplicity are heavily inspired by their robust inference techniques to handle real-world variations.

### 6.2 Related Research Work 2: Traditional Face Detection (Viola-Jones, 2001)
*   **Methods Used:** Traditional face detection relied on Haar-cascades.
*   **Limitations:** While fast, it suffered in low light and non-frontal angles.
*   **Relevance:** Highlights the need for robust CNN-based face detectors (like the SSD DNN module used in our deployment script).

## 7. DATASET DESCRIPTION AND ANALYSIS
### 7.1 Dataset Name and Source
*   **Name:** UTKFace Dataset (Aligned & Cropped subset)
*   **Source:** Publicly available face dataset with wide age span

### 7.2 Number of Samples
*   **Total samples:** 1,000 images representing various demographics
*   **Training set (80%):** 800 images
*   **Validation set (20%):** 200 images

### 7.3 Data Handling Strategy
*   A custom Keras Data Generator (`FaceDatasetSequence`) was built to stream these images in batches, effectively preventing RAM exhaustion and allowing for scalable training.

### 7.4 Features and Labels
*   **Gender:** 2 classes (0: Male, 1: Female)
*   **Age:** Integer values ranging from 1 to 100+

## 8. DATA PREPROCESSING
### 8.1 Label Extraction
*   Age and Gender labels were dynamically parsed from the raw filenames (e.g., `24_1_2_2017...jpg`).

### 8.2 Resizing
*   All training images were standardized and resized to `128x128` pixels to ensure uniform input shape for the CNN. This size provides a good balance between retaining facial features and computational efficiency.

### 8.3 Normalization
*   Pixel values were scaled down from `[0, 255]` to `[0.0, 1.0]` by dividing by 255.0.
*   **Why necessary:** Neural networks are highly sensitive to input scales. Normalization prevents exploding gradients, improves numerical stability, and helps the optimizer find the global minimum faster.

## 9. METHODOLOGY
### 9.1 Model Selection
*   **Why CNN?** CNNs are state-of-the-art for spatial feature extraction. A multi-output model is highly efficient as it shares the convolutional base, extracting facial features once and using them to predict both age and gender simultaneously.

### 9.2 Model Architecture
*   **Shared Convolutional Base:** Three `Conv2D` layers (32, 64, and 128 filters) with ReLU activation, each followed by a `MaxPooling2D` layer to downsample the spatial dimensions.
*   **Flattening & Regularization:** A `Flatten` layer followed by a dense layer of 128 units and a `Dropout` layer (0.5) to prevent overfitting.
*   **Gender Branch:** A Dense layer with 1 unit and a `sigmoid` activation function for binary classification.
*   **Age Branch:** A Dense layer with 1 unit and a `linear` activation function for continuous age regression.

### 9.3 Hyperparameters
*   **Optimizer:** Adam Optimizer (adaptive learning rate)
*   **Batch Size:** 32 (Balance between speed and gradient accuracy)
*   **Epochs:** 10 (Sufficient for convergence on our subset)
*   **Loss Functions:**
    *   Gender Branch: Binary Crossentropy
    *   Age Branch: Mean Squared Error (MSE)

## 10. EXPERIMENTAL SETUP
### 10.1 Hardware Used
*   Standard CPU (Apple Silicon / Intel Core)
*   Sufficient RAM for data generator buffering

### 10.2 Software Frameworks
*   **TensorFlow/Keras:** Deep learning model building and training
*   **Python 3.x:** Core programming language
*   **OpenCV (opencv-python):** Face detection and real-time image processing pipeline
*   **Matplotlib:** For plotting training metric graphs

## 11. TRAINING PROCESS AND ANALYSIS
### 11.1 Training Process
*   The model was trained on the UTKFace subset of 1,000 images over 10 epochs.
*   The shared feature extraction layers learned generalized facial structures (eyes, nose, jawline) efficiently.
*   The multi-loss architecture successfully balanced the gradients from both the regression (age) and classification (gender) heads without one dominating the other.

### 11.2 Overfitting/Underfitting Management
*   The inclusion of a `Dropout` layer (rate = 0.5) prior to the output branches effectively managed overfitting, keeping training and validation metrics relatively aligned.

## 12. RESULTS
### 12.1 Performance Metrics
*   **Gender Accuracy:** The binary crossentropy loss minimized effectively, achieving robust accuracy on the validation set.
*   **Age Regression Error:** Evaluated using Mean Absolute Error (MAE), indicating the average number of years the model's prediction deviates from the true age.

### 12.2 Visualization and Live Deployment
*   **Training Graphs:** The following graphs showcase the model's learning curve across epochs.
    ![Training Graphs](./training_graphs.png)
*   **Live Deployment:** The final system (`main.py`) successfully detects faces using OpenCV's DNN SSD module, crops the region of interest, and feeds it to our custom `model.h5`. The system overlays bounding boxes with precise Age and Gender predictions on input images.

## 13. RESULT ANALYSIS
### 13.1 Strengths of the Model
*   **Multi-task Learning:** Single model predicts both gender and age, computationally more efficient than two separate models.
*   **Lightweight:** The architecture is designed to be lightweight enough to run inference on CPU-based devices.
*   **Deployment Ready:** Integrates seamlessly into practical OpenCV applications.

### 13.2 Weaknesses of the Model
*   **Dataset Limitations:** Training on a subset of 1,000 images limits the model's exposure to rare demographics or extreme age brackets (e.g., ages > 80).
*   **No Augmentation:** The current pipeline lacks dynamic data augmentation, which could improve generalization further.

## 14. COMPARISON WITH EXISTING METHODS
| Model Approach | Execution Speed | Setup Complexity | Feature Extraction |
| :--- | :--- | :--- | :--- |
| Haar Cascades + SVM | Very Fast | High (Manual) | Poor in low light |
| Heavy Models (VGG-Face) | Slow (Needs GPU) | Medium | Exceptional |
| **Custom CNN (Ours)** | **Moderate to Fast** | **Medium (End-to-End)** | **Excellent (Learns automatically)** |

## 15. LIMITATIONS
### 15.1 Data Limitations
*   Only a limited subset of UTKFace was used.
*   Performance degrades slightly on demographics that are under-represented in the training subset.

### 15.2 Real-World Constraints
*   **Illumination and Pose:** Extreme lighting, heavy makeup, or physical occlusions (e.g., hands covering the face) can mislead the feature extractors, lowering accuracy.

## 16. APPLICATIONS
*   **Retail Analytics:** Analyzing demographic makeup of store visitors to tailor advertisements.
*   **Security:** Restricting physical access or digital content to specific age groups.
*   **Human-Computer Interaction:** Developing interfaces that adjust content based on the user's demographic profile.

## 17. FUTURE WORK
*   **Dataset Expansion:** Training the model on the full UTKFace dataset (~20,000+ images) with heavy data augmentation (rotation, flip, zoom).
*   **Architecture Upgrades:** Transitioning the shared base to a modern MobileNetV2 or ResNet50 backbone for superior feature extraction.
*   **Cloud Deployment:** Containerizing the application using Docker and deploying it as a cloud-based web application using Streamlit or FastAPI.

## 18. CONCLUSION
This project successfully implemented an end-to-end Gender and Age Detection system. We designed, compiled, and trained a custom Multi-Output CNN using TensorFlow to predict continuous age and categorical gender simultaneously on a subset of the UTKFace dataset. By complementing this training process with a highly optimized OpenCV deployment script for inference, we achieved robust applicability. The system accurately identifies faces and classifies their demographic traits, serving as a comprehensive demonstration of deep learning in computer vision.

## 19. REFERENCES
1.  Levi, G., & Hassner, T. (2015). "Age and Gender Classification Using Convolutional Neural Networks." *IEEE Workshop on Deep Learning for Computer Vision (DL-CV).*
2.  TensorFlow/Keras Documentation: *API for Multi-Output Models.*
3.  OpenCV Documentation: *Deep Neural Network (DNN) Module.*
4.  UTKFace Dataset - University of Tennessee.

---

### Appendix
**Code Snippet (Custom Model Architecture)**
```python
def build_model(img_size=128):
    inputs = Input(shape=(img_size, img_size, 3))
    
    # Shared Convolutional Layers
    x = Conv2D(32, (3,3), activation='relu')(inputs)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(64, (3,3), activation='relu')(x)
    x = MaxPooling2D((2,2))(x)
    x = Conv2D(128, (3,3), activation='relu')(x)
    x = MaxPooling2D((2,2))(x)
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    
    # Branch 1: Age Regression
    age_output = Dense(1, activation='linear', name='age_output')(x)
    
    # Branch 2: Gender Classification
    gender_output = Dense(1, activation='sigmoid', name='gender_output')(x)
    
    model = Model(inputs=inputs, outputs=[age_output, gender_output])
    
    model.compile(optimizer='adam',
                  loss={'age_output': 'mse', 'gender_output': 'binary_crossentropy'},
                  metrics={'age_output': 'mae', 'gender_output': 'accuracy'})
    
    return model
```
