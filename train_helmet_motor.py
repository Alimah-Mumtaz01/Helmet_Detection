# train_helmet_motor.py
from ultralytics import YOLO
import torch
import os

def main():
    print("="*50)
    print("🚀 HELMET DETECTION TRAINING FOR MOTORCYCLES")
    print("="*50)
    
    # Cek device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"📊 Using device: {device}")
    
    if device == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("   ⚠️  Training with CPU will be SLOW. Consider using GPU.")
    
    # Cek file konfigurasi
    config_path = 'helmet_motor_config.yaml'
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return
    
    # Load pre-trained model
    print("\n📥 Loading pre-trained YOLOv8 model...")
    model = YOLO('yolov8n.pt')  # Bisa ganti yolov8s.pt, yolov8m.pt untuk akurasi lebih
    
    # Training configuration
    print("\n🎯 Starting training for MOTORCYCLE HELMET detection...")
    print("   This may take several hours depending on your hardware...\n")
    
    results = model.train(
        data='helmet_motor_config.yaml',
        epochs=150,                    # Jumlah epoch
        imgsz=640,                      # Ukuran gambar
        batch=16,                        # Batch size (kurangi jika out of memory)
        lr0=0.001,                        # Learning rate awal
        optimizer='AdamW',                 # Optimizer
        patience=30,                        # Early stopping
        save=True,                            # Save model
        device=device,                         # CPU/GPU
        workers=4,                               # Number of workers
        pretrained=True,                           # Use pretrained
        plots=True,                                   # Generate plots
        val=True,                                      # Validate setiap epoch
        augment=True,                                    # Use augmentation
        project='motor_helmet_training',                   # Project name
        name='motor_experiment_1',                            # Experiment name
        exist_ok=True,                                          # Overwrite if exists
        
        # Augmentasi khusus untuk skenario motor
        hsv_h=0.02,      # Variasi warna
        hsv_s=0.7,       # Variasi saturasi
        hsv_v=0.4,       # Variasi value
        degrees=5.0,     # Rotasi kecil
        translate=0.1,   # Translasi
        scale=0.5,       # Scaling
        fliplr=0.5,      # Flip horizontal
        mosaic=1.0,      # Mosaic augmentation
        mixup=0.2        # Mixup augmentation
    )
    
    print("\n" + "="*50)
    print("✅ TRAINING COMPLETED!")
    print("="*50)
    
    # Evaluasi model
    print("\n📊 Evaluating model on validation set...")
    metrics = model.val()
    
    print(f"\n🎯 Training Results:")
    print(f"   Precision: {metrics.box.mp:.3f}")
    print(f"   Recall: {metrics.box.mr:.3f}")
    print(f"   mAP50: {metrics.box.map50:.3f}")
    print(f"   mAP50-95: {metrics.box.map:.3f}")
    
    # Tampilkan per kelas
    print(f"\n📈 Per-class Performance:")
    class_names = [
        'Driver_With_Helmet',
        'Driver_Without_Helmet',
        'Passenger_With_Helmet',
        'Passenger_Without_Helmet',
        'Motorcycle'
    ]
    
    for i, name in enumerate(class_names):
        if i < len(metrics.box.ap_class_index):
            idx = metrics.box.ap_class_index[i]
            ap50 = metrics.box.ap50[idx] if idx < len(metrics.box.ap50) else 0
            print(f"   {name}: mAP50 = {ap50:.3f}")
    
    # Export model
    print("\n💾 Exporting model to ONNX format...")
    model.export(format='onnx')
    
    # Tampilkan lokasi model
    model_path = 'motor_helmet_training/motor_experiment_1/weights/best.pt'
    print(f"\n📁 Model saved at: {model_path}")
    print(f"   You can now use this model in your Flask app!")
    
    print("\n" + "="*50)
    print("✅ TRAINING COMPLETE! 🎉")
    print("="*50)

if __name__ == '__main__':
    main()