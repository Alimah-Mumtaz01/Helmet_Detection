import os
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, send_from_directory
from ultralytics import YOLO
from datetime import datetime
import threading
import time
from collections import deque

app = Flask(__name__)

# Konfigurasi
FOLDER_PELANGGARAN = 'pelanggaran'  # Dari 'violations' menjadi 'pelanggaran'
os.makedirs(FOLDER_PELANGGARAN, exist_ok=True)

# ============== LOAD MODEL HASIL TRAINING 2 CLASS ==============
MODEL_PATH = 'best_2class.pt'  # Model hasil training dengan 2 class

print("="*50)
print("🚀 MEMUAT MODEL DETEKSI HELM (2 KELAS)")
print("="*50)

if os.path.exists(MODEL_PATH):
    print(f"✅ Model ditemukan: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print(f"✅ Model berhasil dimuat!")
    print(f"📊 Kelas model: {model.names}")
else:
    print(f"❌ Model tidak ditemukan di {MODEL_PATH}")
    print("⚠️ Menggunakan model YOLOv8n sebagai cadangan")
    model = YOLO('yolov8n.pt')

# ============== NAMA KELAS UNTUK 2 CLASS ==============
NAMA_KELAS = {
    0: "PAKAI HELM ✅",
    1: "TIDAK PAKAI HELM ❌"
}

print("\n📋 Pemetaan kelas untuk deteksi:")
for idx, name in NAMA_KELAS.items():
    print(f"   {idx}: {name}")

# Variabel global
kamera = None
total_jumlah_pelanggaran = 0
kunci_pelanggaran = threading.Lock()
statistik_saat_ini = {
    'tanpa_helm': 0,
    'pakai_helm': 0,
    'total_pelanggaran': 0,
    'waktu': '',
    'fps': 0
}
riwayat_fps = deque(maxlen=10)

# ============== PELACAKAN OBJEK ==============
class PelacakObjek:
    """
    Melacak setiap orang yang terdeteksi untuk menghindari penghitungan ganda
    """
    def __init__(self, max_menghilang=30, max_jarak=100):
        self.id_objek_berikutnya = 0
        self.objek = {}  # id -> (titik_tengah, kotak, pakai_helm, terakhir_terlihat)
        self.menghilang = {}  # id -> frame menghilang
        self.max_menghilang = max_menghilang
        self.max_jarak = max_jarak
        self.pelanggaran_tercatat = set()  # Set ID objek yang sudah dihitung sebagai pelanggaran
        
    def daftarkan(self, titik_tengah, kotak, pakai_helm):
        """Daftarkan objek baru"""
        self.objek[self.id_objek_berikutnya] = (titik_tengah, kotak, pakai_helm, time.time())
        self.menghilang[self.id_objek_berikutnya] = 0
        self.id_objek_berikutnya += 1
        
    def hapus_daftar(self, id_objek):
        """Hapus objek yang sudah lama hilang"""
        del self.objek[id_objek]
        del self.menghilang[id_objek]
        if id_objek in self.pelanggaran_tercatat:
            self.pelanggaran_tercatat.remove(id_objek)
        
    def perbarui(self, deteksi):
        """
        Perbarui pelacakan dengan deteksi baru
        deteksi: list of (kotak, pakai_helm)
        returns: objek yang diperbarui
        """
        if len(deteksi) == 0:
            # Tidak ada deteksi, tambah counter menghilang untuk semua objek
            for id_objek in list(self.menghilang.keys()):
                self.menghilang[id_objek] += 1
                if self.menghilang[id_objek] > self.max_menghilang:
                    self.hapus_daftar(id_objek)
            return self.objek
        
        # Hitung titik tengah untuk setiap deteksi
        titik_tengah = []
        kotak = []
        status_helm = []
        
        for (x1, y1, x2, y2), pakai_helm in deteksi:
            tengah = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            titik_tengah.append(tengah)
            kotak.append((x1, y1, x2, y2))
            status_helm.append(pakai_helm)
        
        # Jika tidak ada objek yang dilacak, daftarkan semua deteksi
        if len(self.objek) == 0:
            for i in range(len(titik_tengah)):
                self.daftarkan(titik_tengah[i], kotak[i], status_helm[i])
        else:
            # Hitung jarak antara objek yang ada dan deteksi baru
            id_objek = list(self.objek.keys())
            titik_tengah_objek = [self.objek[oid][0] for oid in id_objek]
            
            # Buat matriks jarak
            D = np.zeros((len(id_objek), len(titik_tengah)))
            for i, to in enumerate(titik_tengah_objek):
                for j, tb in enumerate(titik_tengah):
                    D[i][j] = np.sqrt((to[0] - tb[0])**2 + (to[1] - tb[1])**2)
            
            # Temukan minimum untuk setiap baris
            baris = D.min(axis=1).argsort()
            kolom = D.argmin(axis=1)[baris]
            
            baris_terpakai = set()
            kolom_terpakai = set()
            
            for bar, kol in zip(baris, kolom):
                if bar in baris_terpakai or kol in kolom_terpakai:
                    continue
                    
                if D[bar, kol] > self.max_jarak:
                    continue
                    
                id_ini = id_objek[bar]
                # Perbarui objek yang sudah ada
                self.objek[id_ini] = (titik_tengah[kol], kotak[kol], status_helm[kol], time.time())
                self.menghilang[id_ini] = 0
                
                baris_terpakai.add(bar)
                kolom_terpakai.add(kol)
            
            # Handle baris tidak terpakai (objek yang tidak terdeteksi)
            baris_tidak_terpakai = set(range(len(id_objek))) - baris_terpakai
            for bar in baris_tidak_terpakai:
                id_ini = id_objek[bar]
                self.menghilang[id_ini] += 1
                if self.menghilang[id_ini] > self.max_menghilang:
                    self.hapus_daftar(id_ini)
            
            # Handle kolom tidak terpakai (deteksi baru)
            kolom_tidak_terpakai = set(range(len(titik_tengah))) - kolom_terpakai
            for kol in kolom_tidak_terpakai:
                self.daftarkan(titik_tengah[kol], kotak[kol], status_helm[kol])
        
        return self.objek
    
    def hitung_jumlah_pelanggar(self):
        """Hitung jumlah pelanggar UNIK (tanpa helm)"""
        jumlah = 0
        for id_objek, (_, _, pakai_helm, _) in self.objek.items():
            if not pakai_helm:
                jumlah += 1
        return jumlah
    
    def catat_pelanggar_baru(self):
        """
        Catat pelanggar baru yang belum pernah dihitung
        Returns: jumlah pelanggar baru
        """
        pelanggar_baru = 0
        for id_objek, (_, _, pakai_helm, _) in self.objek.items():
            if not pakai_helm and id_objek not in self.pelanggaran_tercatat:
                self.pelanggaran_tercatat.add(id_objek)
                pelanggar_baru += 1
        return pelanggar_baru

def inisialisasi_kamera():
    global kamera
    if kamera is None:
        kamera = cv2.VideoCapture(0)
        kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        kamera.set(cv2.CAP_PROP_FPS, 30)
        kamera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return kamera

def gambar_teks_dengan_latar(img, teks, pos, ukuran_font=0.6, 
                               warna_teks=(255,255,255), warna_latar=(0,0,255), 
                               tebal=2, padding=5):
    x, y = pos
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    (lebar_teks, tinggi_teks), _ = cv2.getTextSize(teks, font, ukuran_font, tebal)
    
    cv2.rectangle(img, 
                 (x - padding, y - tinggi_teks - padding),
                 (x + lebar_teks + padding, y + padding),
                 warna_latar, -1)
    
    cv2.putText(img, teks, (x, y - padding), font, ukuran_font, warna_teks, tebal)

def simpan_gambar_pelanggaran(frame, data_pelanggar, is_otomatis=True):
    """
    Menyimpan gambar pelanggaran
    data_pelanggar: list of (x1,y1,x2,y2) untuk pelanggar
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    
    if is_otomatis:
        prefix = "otomatis"
        if len(data_pelanggar) == 0:
            return None
    else:
        prefix = "manual"
    
    filename = f"{prefix}_pelanggaran_{timestamp}_{len(data_pelanggar)}orang.jpg"
    filepath = os.path.join(FOLDER_PELANGGARAN, filename)
    
    gambar_annotasi = frame.copy()
    
    warna_header = (0, 0, 255) if is_otomatis else (255, 165, 0)
    teks_header = f"{'OTOMATIS' if is_otomatis else 'MANUAL'} PELANGGARAN! {len(data_pelanggar)} TANPA HELM"
    
    cv2.rectangle(gambar_annotasi, (0, 0), (gambar_annotasi.shape[1], 70), warna_header, -1)
    cv2.putText(gambar_annotasi, teks_header, (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(gambar_annotasi, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
               (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    for i, (x1, y1, x2, y2) in enumerate(data_pelanggar):
        cv2.rectangle(gambar_annotasi, (int(x1), int(y1)), (int(x2), int(y2)), warna_header, 3)
        gambar_teks_dengan_latar(gambar_annotasi, f"PELANGGAR {i+1}", (int(x1), int(y1)-10), 
                                 warna_latar=warna_header)
    
    cv2.imwrite(filepath, gambar_annotasi)
    print(f"✅ {'Otomatis' if is_otomatis else 'Manual'} pelanggaran disimpan: {filename}")
    return filename

def hasilkan_frame():
    global total_jumlah_pelanggaran, statistik_saat_ini, riwayat_fps
    
    pelacak = PelacakObjek(max_menghilang=20, max_jarak=80)
    hitung_frame = 0
    waktu_terakhir_simpan_otomatis = 0
    jeda_simpan_otomatis = 5
    waktu_terakhir = time.time()
    
    while True:
        try:
            sukses, frame = inisialisasi_kamera().read()
            if not sukses:
                time.sleep(0.1)
                continue
            
            # Hitung FPS
            waktu_sekarang = time.time()
            fps = 1 / (waktu_sekarang - waktu_terakhir + 0.001)
            riwayat_fps.append(fps)
            rata_fps = sum(riwayat_fps) / len(riwayat_fps)
            waktu_terakhir = waktu_sekarang
            
            hitung_frame += 1
            
            # Skip frame untuk performa
            if hitung_frame % 2 != 0:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                continue
            
            # Deteksi dengan model 2 class
            hasil = model(frame, conf=0.5)
            
            # Kumpulkan deteksi untuk pelacakan
            deteksi = []
            data_pelanggar = []
            
            # Counter untuk statistik
            pakai_helm = 0
            tanpa_helm = 0
            
            if hasil and len(hasil) > 0:
                kotak = hasil[0].boxes
                if kotak is not None:
                    for box in kotak:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0])
                        
                        if conf > 0.5:
                            # Tentukan apakah pakai helm (class 0 = pakai_helm)
                            punya_helm = (cls == 0)
                            
                            # Tambahkan ke deteksi untuk pelacakan
                            deteksi.append(((x1, y1, x2, y2), punya_helm))
                            
                            # Tentukan warna dan label
                            if punya_helm:
                                pakai_helm += 1
                                warna = (0, 255, 0)
                                label = f"PAKAI HELM ✅"
                            else:
                                tanpa_helm += 1
                                warna = (0, 0, 255)
                                label = f"TIDAK PAKAI HELM ❌"
                                data_pelanggar.append((x1, y1, x2, y2))
                            
                            # Gambar bounding box
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), warna, 2)
                            gambar_teks_dengan_latar(frame, label, (int(x1), int(y1)-10), 
                                                     warna_latar=warna, ukuran_font=0.5)
            
            # Perbarui pelacak dengan deteksi baru
            objek_terlacak = pelacak.perbarui(deteksi)
            
            # Hitung jumlah pelanggar UNIK
            pelanggar_unik = pelacak.hitung_jumlah_pelanggar()
            
            # Catat pelanggar BARU (yang belum pernah dihitung)
            pelanggar_baru = pelacak.catat_pelanggar_baru()
            
            # Perbarui total jumlah pelanggaran dengan pelanggar baru
            if pelanggar_baru > 0:
                with kunci_pelanggaran:
                    total_jumlah_pelanggaran += pelanggar_baru
                    statistik_saat_ini['total_pelanggaran'] = total_jumlah_pelanggaran
                    print(f"📊 Pelanggar baru: {pelanggar_baru}, Total: {total_jumlah_pelanggaran}")
            
            # Perbarui statistik
            statistik_saat_ini['tanpa_helm'] = pelanggar_unik
            statistik_saat_ini['pakai_helm'] = pakai_helm
            statistik_saat_ini['waktu'] = datetime.now().strftime("%H:%M:%S")
            statistik_saat_ini['fps'] = int(rata_fps)
            
            # AUTO CAPTURE: Hanya untuk ≥3 pelanggar dalam SATU FRAME
            pelanggar_terlihat_saat_ini = tanpa_helm
            if pelanggar_terlihat_saat_ini >= 3:
                if waktu_sekarang - waktu_terakhir_simpan_otomatis > jeda_simpan_otomatis:
                    simpan_gambar_pelanggaran(frame, data_pelanggar, is_otomatis=True)
                    waktu_terakhir_simpan_otomatis = waktu_sekarang
            
            # Gambar ID pelacakan untuk visualisasi (opsional)
            for id_objek, (titik_tengah, kotak, punya_helm, _) in objek_terlacak.items():
                if not punya_helm:
                    x1, y1, x2, y2 = map(int, kotak)
                    cv2.putText(frame, f"ID:{id_objek}", (x1, y2+15), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            # Tambah informasi ke frame
            overlay = frame.copy()
            cv2.rectangle(overlay, (5, 5), (400, 200), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            y_pos = 30
            cv2.putText(frame, f"PAKAI HELM: {pakai_helm}", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_pos += 25
            cv2.putText(frame, f"TIDAK PAKAI HELM: {tanpa_helm}", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_pos += 25
            cv2.putText(frame, f"Total Pelanggaran: {total_jumlah_pelanggaran}", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_pos += 25
            cv2.putText(frame, f"Pelanggar Unik: {pelanggar_unik}", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_pos += 25
            cv2.putText(frame, f"FPS: {int(rata_fps)}", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Info auto capture
            y_pos += 25
            status_auto = f"AUTO SIAP ({pelanggar_terlihat_saat_ini}/3)" if pelanggar_terlihat_saat_ini >= 3 else f"Perlu {3-pelanggar_terlihat_saat_ini} lagi untuk auto"
            cv2.putText(frame, status_auto, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255) if pelanggar_terlihat_saat_ini >= 3 else (128, 128, 128), 1)
            
            # Timestamp
            cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
                       (frame.shape[1] - 200, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
        except Exception as e:
            print(f"Error dalam hasilkan_frame: {e}")
            continue

# ============== ROUTES FLASK ==============
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(hasilkan_frame(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/statistik')
def ambil_statistik():
    global statistik_saat_ini
    return jsonify({
        'tanpa_helm': statistik_saat_ini.get('tanpa_helm', 0),
        'pakai_helm': statistik_saat_ini.get('pakai_helm', 0),
        'total_pelanggaran': statistik_saat_ini.get('total_pelanggaran', 0),
        'waktu': statistik_saat_ini.get('waktu', ''),
        'fps': statistik_saat_ini.get('fps', 0)
    })

@app.route('/api/pelanggaran')
def ambil_daftar_pelanggaran():
    try:
        gambar = os.listdir(FOLDER_PELANGGARAN)
        gambar = [img for img in gambar if img.endswith(('.jpg', '.jpeg', '.png'))]
        gambar.sort(reverse=True)
        
        daftar_gambar = []
        for img in gambar[:30]:
            path_file = os.path.join(FOLDER_PELANGGARAN, img)
            stat = os.stat(path_file)
            
            bagian = img.replace('.jpg', '').split('_')
            tipe_gambar = "OTOMATIS" if bagian[0] == "otomatis" else "MANUAL"
            
            # Parse timestamp dari filename
            if len(bagian) >= 4 and bagian[1] == "pelanggaran":
                try:
                    tanggal_str = bagian[2]
                    waktu_str = bagian[3]
                    timestamp = f"{tanggal_str[:4]}-{tanggal_str[4:6]}-{tanggal_str[6:8]} {waktu_str[:2]}:{waktu_str[2:4]}:{waktu_str[4:6]}"
                    jumlah_pelanggar = bagian[4].replace('orang', '')
                except:
                    timestamp = datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M:%S")
                    jumlah_pelanggar = "?"
            else:
                timestamp = datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M:%S")
                jumlah_pelanggar = "?"
            
            daftar_gambar.append({
                'nama_file': img,
                'waktu': timestamp,
                'jumlah_pelanggar': jumlah_pelanggar,
                'tipe': tipe_gambar,
                'ukuran': f"{stat.st_size / 1024:.1f} KB"
            })
            
        return jsonify({'gambar': daftar_gambar})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/reset_counter')
def reset_counter():
    global total_jumlah_pelanggaran, statistik_saat_ini
    with kunci_pelanggaran:
        total_jumlah_pelanggaran = 0
        statistik_saat_ini['total_pelanggaran'] = 0
    return jsonify({'sukses': True})

@app.route('/api/ambil_sekarang')
def ambil_sekarang():
    global kamera
    if kamera is not None:
        sukses, frame = kamera.read()
        if sukses:
            # Deteksi dengan model 2 class
            hasil = model(frame, conf=0.5)
            
            data_pelanggar = []
            if hasil and len(hasil) > 0:
                kotak = hasil[0].boxes
                if kotak is not None:
                    for box in kotak:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0])
                        
                        if conf > 0.5 and cls == 1:  # tidak_pakai_helm
                            data_pelanggar.append((x1, y1, x2, y2))
            
            nama_file = simpan_gambar_pelanggaran(frame, data_pelanggar, is_otomatis=False)
            
            if nama_file:
                return jsonify({
                    'sukses': True, 
                    'nama_file': nama_file,
                    'jumlah_pelanggar': len(data_pelanggar)
                })
            else:
                return jsonify({'sukses': False, 'error': 'Gagal menyimpan gambar'})
    
    return jsonify({'sukses': False, 'error': 'Kamera tidak tersedia'})

@app.route('/pelanggaran/<nama_file>')
def ambil_gambar_pelanggaran(nama_file):
    return send_from_directory(FOLDER_PELANGGARAN, nama_file)

if __name__ == '__main__':
    try:
        print("\n" + "="*50)
        print("🚀 MEMULAI SISTEM DETEKSI HELM (2 KELAS)")
        print("="*50)
        print(f"📸 Akses di http://localhost:5000")
        print(f"📷 Pengambilan manual tersedia KAPAN SAJA via tombol")
        print(f"🎯 Pengambilan otomatis saat 3+ pelanggar dalam frame yang sama")
        print(f"🔍 Setiap pelanggar unik dihitung hanya SEKALI")
        print(f"📊 Menggunakan model: 2 kelas (pakai_helm, tidak_pakai_helm)")
        print("="*50 + "\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
    finally:
        if kamera is not None:
            kamera.release()