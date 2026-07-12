import cv2
import argparse
import numpy as np
import tensorflow as tf

def highlightFace(net, frame, conf_threshold=0.7):
    frameOpencvDnn = frame.copy()
    frameHeight = frameOpencvDnn.shape[0]
    frameWidth = frameOpencvDnn.shape[1]
    
    # Preprocess the image for face detection
    blob = cv2.dnn.blobFromImage(frameOpencvDnn, 1.0, (300, 300), [104, 117, 123], True, False)

    net.setInput(blob)
    detections = net.forward()
    
    faceBoxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            faceBoxes.append([x1, y1, x2, y2])
            cv2.rectangle(frameOpencvDnn, (x1, y1), (x2, y2), (0, 255, 0), int(round(frameHeight/150)), 8)
            
    return frameOpencvDnn, faceBoxes

def main():
    parser = argparse.ArgumentParser(description="Age and Gender Detection")
    parser.add_argument('--image', type=str, help="Path to input image. If omitted, uses webcam.")
    args = parser.parse_args()

    # Paths to the model weights and configurations
    faceProto = "models/opencv_face_detector.pbtxt"
    faceModel = "models/opencv_face_detector_uint8.pb"

    # Load the networks
    print("Loading models...")
    try:
        faceNet = cv2.dnn.readNet(faceModel, faceProto)
        custom_model = tf.keras.models.load_model('model.h5', compile=False)
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    padding = 0
    image_path = args.image
    use_webcam = False
    
    if not image_path:
        choice = input("Do you want to use the webcam? (y/n): ").strip().lower()
        if choice == 'y':
            use_webcam = True
        else:
            image_path = input("Enter the path to your image: ").strip()
            image_path = image_path.replace("'", "").replace('"', "")
            
    if use_webcam:
        video = cv2.VideoCapture(0)
        print("Starting webcam... Press 'q' or ESC in the window to exit.")
        while True:
            hasFrame, frame = video.read()
            if not hasFrame:
                print("Failed to grab frame from webcam")
                break
                
            resultImg, faceBoxes = highlightFace(faceNet, frame)
            
            for faceBox in faceBoxes:
                face = frame[max(0, faceBox[1]-padding):min(faceBox[3]+padding, frame.shape[0]-1),
                             max(0, faceBox[0]-padding):min(faceBox[2]+padding, frame.shape[1]-1)]
                if face.size == 0: continue
                
                face_resized = cv2.resize(face, (128, 128))
                face_normalized = face_resized / 255.0
                face_input = np.expand_dims(face_normalized, axis=0)
                
                predictions = custom_model.predict(face_input, verbose=0)
                age_pred = predictions[0][0][0] * 100.0 # Denormalize age
                gender_pred = predictions[1][0][0]
                
                gender = "Female" if gender_pred > 0.5 else "Male"
                age = str(int(round(age_pred)))
                
                cv2.putText(resultImg, f'{gender}, {age}', (faceBox[0], faceBox[1]-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            
            cv2.imshow("Age and Gender Detection", resultImg)
            key = cv2.waitKey(1)
            if key == 27 or key == ord('q'): # ESC or q
                break
                
        video.release()
        cv2.destroyAllWindows()
    else:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not open or find the image at '{image_path}'")
            return
            
        print(f"Processing image: {image_path}")
        
        is_dataset = input("Is this an image from the dataset (already cropped)? (y/n): ").strip().lower()
        
        if is_dataset == 'y':
            # Bypass face detection for already cropped images
            face = frame.copy()
            resultImg = frame.copy()
            
            face_resized = cv2.resize(face, (128, 128))
            face_normalized = face_resized / 255.0
            face_input = np.expand_dims(face_normalized, axis=0)
            
            predictions = custom_model.predict(face_input, verbose=0)
            age_pred = predictions[0][0][0] * 100.0 # Denormalize age
            gender_pred = predictions[1][0][0]
            
            gender = "Female" if gender_pred > 0.5 else "Male"
            age = str(int(round(age_pred)))
            
            print(f'Prediction: {gender}, Age: {age} (Raw gender score: {gender_pred:.3f})')
            cv2.putText(resultImg, f'{gender}, {age}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        else:
            resultImg, faceBoxes = highlightFace(faceNet, frame)
            if not faceBoxes:
                print("No face detected in the image.")
                
            for faceBox in faceBoxes:
                face = frame[max(0, faceBox[1]-padding):min(faceBox[3]+padding, frame.shape[0]-1),
                             max(0, faceBox[0]-padding):min(faceBox[2]+padding, frame.shape[1]-1)]
                if face.size == 0: continue
                
                # Preprocess for custom Keras model
                face_resized = cv2.resize(face, (128, 128))
                face_normalized = face_resized / 255.0
                face_input = np.expand_dims(face_normalized, axis=0)
                
                predictions = custom_model.predict(face_input, verbose=0)
                age_pred = predictions[0][0][0] * 100.0 # Denormalize age
                gender_pred = predictions[1][0][0]
                
                gender = "Female" if gender_pred > 0.5 else "Male"
                age = str(int(round(age_pred)))
                
                print(f'Prediction: {gender}, Age: {age} (Raw gender score: {gender_pred:.3f})')
                cv2.putText(resultImg, f'{gender}, {age}', (faceBox[0], faceBox[1]-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        
        cv2.imwrite("output.jpg", resultImg)
        print("Output saved to output.jpg")
        
        cv2.imshow("Age and Gender Detection", resultImg)
        print("Press any key in the image window to close it.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
