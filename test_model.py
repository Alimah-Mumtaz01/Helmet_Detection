# test_model.py
from ultralytics import YOLO
import cv2
import os

def test_trained_model():
    # Path ke model hasil training
    model_path = 'motor_helmet_training/motor_experiment_1/weights/best.pt'
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please run training first: python train_helmet_motor.py")
        return
    
    print(f"🚀 Loading trained model from {model_path}")
    model = YOLO(model_path)
    
    # Class names
    class_names = {
        0: "Driver With Helmet ✅",
        1: "Driver No Helmet ❌",
        2: "Passenger With Helmet ✅",
        3: "Passenger No Helmet ❌",
        4: "Motorcycle 🏍️"
    }
    
    # Test dengan webcam
    print("\n🎥 Testing with webcam (press 'q' to quit)...")
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Deteksi
        results = model(frame, conf=0.5)
        
        # Hitung statistik
        driver_no = 0
        driver_with = 0
        passenger_no = 0
        passenger_with = 0
        motorcycles = 0
        
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # Tentukan warna
            if cls in [1, 3]:  # No helmet
                color = (0, 0, 255)
            elif cls in [0, 2]:  # With helmet
                color = (0, 255, 0)
            else:  # Motorcycle
                color = (255, 255, 0)
            
            # Update counter
            if cls == 0:
                driver_with += 1
            elif cls == 1:
                driver_no += 1
            elif cls == 2:
                passenger_with += 1
            elif cls == 3:
                passenger_no += 1
            else:
                motorcycles += 1
            
            # Gambar bounding box
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{class_names[cls]} {conf:.2f}"
            cv2.putText(frame, label, (int(x1), int(y1)-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Tampilkan statistik
        y_pos = 30
        cv2.putText(frame, f"Driver No Helmet: {driver_no}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        y_pos += 25
        cv2.putText(frame, f"Driver With Helmet: {driver_with}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_pos += 25
        cv2.putText(frame, f"Passenger No Helmet: {passenger_no}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        y_pos += 25
        cv2.putText(frame, f"Passenger With Helmet: {passenger_with}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y_pos += 25
        cv2.putText(frame, f"Motorcycles: {motorcycles}", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        cv2.imshow('Trained Model - Motorcycle Helmet Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    test_trained_model()