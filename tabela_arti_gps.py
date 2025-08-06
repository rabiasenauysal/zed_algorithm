#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from sensor_msgs.msg import Image, NavSatFix
from std_msgs.msg import String
from cv_bridge import CvBridge, CvBridgeError
import json
from ultralytics import YOLO
import torch
import time
import math

class TabelaTakipSistemi(Node):
    def __init__(self):
        super().__init__('tabela_takip_sistemi')

        # Tabela mesafelerini saklamak için sözlük
        self.tabela_distances = {}
        
        # CV Bridge
        self.bridge = CvBridge()
        
        # ROS2 parametreleri
        self.declare_parameter('model_path', '/home/rsena/Desktop/ika/script2/tabelasim.pt')
        self.declare_parameter('default_confidence_threshold', 0.5)
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('depth_topic', '/camera/depth/image_raw')
        self.declare_parameter('gps_topic', '/gps/data')
        
        # Parametreleri al
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.default_confidence_threshold = self.get_parameter('default_confidence_threshold').get_parameter_value().double_value
        self.camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value
        self.depth_topic = self.get_parameter('depth_topic').get_parameter_value().string_value
        self.gps_topic = self.get_parameter('gps_topic').get_parameter_value().string_value
        
        # YOLO model yükleme
        try:
            self.model = YOLO(self.model_path)
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.get_logger().info(f'Model yüklendi ({self.device})')
        except Exception as e:
            self.get_logger().error(f'Model yükleme hatası: {e}')
            rclpy.shutdown()
            return
        
        # Tabela sınıfları
        self.tabela_siniflar = {
            'bir': 1, 'iki': 2, 'uc': 3, 'dort': 4, 'bes': 5,
            'alti': 6, 'yedi': 7, 'sekiz': 8, 'dokuz': 9, 'on': 10,
            'onbir': 11, 'oniki': 12
        }
        
        # Sınıf bazlı confidence eşikleri
        self.sinif_confidence_esikleri = {
            'bir': 0.45,
            'iki': 0.60,
            'uc': 0.58,
            'dort': 0.55,
            'bes': 0.62,
            'alti': 0.60,
            'yedi': 0.8,
            'sekiz': 0.55,
            'dokuz': 0.57,
            'on': 0.60,
            'onbir': 0.55,
            'oniki': 0.58,
            'dortBitis': 0.80
        }
        
        # GPS koordinatları - Parkur başlangıç ve bitiş noktaları
        self.parkur_koordinatlari = {
            1: {
                'baslangic': {'lat': -0.000000, 'lon': -0.000025, 'alt': 0.93},
                'bitis': {'lat': -0.000000, 'lon': -0.000052, 'alt': 0.93}
            },
            2: {
                'baslangic': {'lat': 0.000001, 'lon': -0.000066, 'alt': 0.93},
                'bitis': {'lat': -0.000000, 'lon': -0.000091, 'alt': 0.93}
            },
            3: {
                'baslangic': {'lat': 0.000001, 'lon': -0.000096, 'alt': 0.93},
                'bitis': {'lat': 0.000001, 'lon': -0.000191, 'alt': 0.93}
            },
            4: {
                'baslangic': {'lat': 0.000090, 'lon': -0.000208, 'alt': 0.93},
                'bitis': {'lat': 0.000090, 'lon': -0.000068, 'alt': 0.93}
            },
            5: {
                'baslangic': {'lat': 0.000180, 'lon': -0.000004, 'alt': 0.93},
                'bitis': {'lat': 0.000180, 'lon': -0.000073, 'alt': 0.93}
            },
            6: {
                'baslangic': {'lat': 0.000180, 'lon': -0.000086, 'alt': 0.93},
                'bitis': {'lat': 0.000180, 'lon': -0.000166, 'alt': 0.93}
            },
            7: {
                'baslangic': {'lat': 0.000270, 'lon': -0.000205, 'alt': 0.93},
                'bitis': {'lat': 0.000271, 'lon': -0.000159, 'alt': 0.93}
            },
            8: {
                'baslangic': {'lat': 0.000272, 'lon': -0.000130, 'alt': 0.93},
                'bitis': {'lat': 0.000000, 'lon': 0.000000, 'alt': 0.93}  # Bitiş koordinatı eksik, varsayılan
            }
        }
        
        # GPS toleransı (metre cinsinden)
        self.gps_toleransi = 2.0  # 2 metre tolerans
        
        # Sistem durumu
        self.gorulen_tabela = None
        self.onceki_gorulen_tabela = None
        self.mevcut_parkur = 0
        self.tamamlanan_parkur = 0
        self.beklenen_tabela = 1
        
        # Zamanlama
        self.baslangic_zamani = time.time()
        
        # IMU bazlı Parkur 3 kontrolü
        self.parkur3_imu_durumu = "beklemede"
        self.parkur3_imu_kontrol = False
        
        # GPS değişkenleri
        self.mevcut_gps_konum = None
        self.son_gps_zamani = None
        
        # FPS
        self.fps = 0
        self.frame_count = 0
        self.fps_start = time.time()
        
        # İlk başlatma kontrolü
        self.ilk_tespit = True
        
        # Derinlik kamerası için değişkenler
        self.depth_image = None
        self.son_tabela_bbox = None
        self.son_tabela_mesafesi = None
        self.mesafe_esigi = 2.4  # 1.8 metre (genel)
        
        # Tabela 6 için özel mesafe eşiği
        self.tabela6_mesafe_esigi = 1.5 # 1.5 metre
        
        # Canlı mesafe takibi için değişkenler
        self.mevcut_tabela_mesafesi = None
        self.mevcut_tabela_bbox = None
        self.mevcut_tabela_no = None
        
        # GPS + Görüntü kontrol durumu için değişkenler
        self.tabela_kaybolma_zamani = {}  # Her tabela için kaybolma zamanı
        self.gps_kontrolu_beklenen_tabela = None  # GPS kontrolü bekleyen tabela
        
        # ROS subscribers/publishers
        self.image_sub = self.create_subscription(Image, self.camera_topic, self.image_callback, 10)
        self.depth_sub = self.create_subscription(Image, self.depth_topic, self.depth_callback, 10)
        self.gps_sub = self.create_subscription(NavSatFix, self.gps_topic, self.gps_callback, 10)
        self.result_pub = self.create_publisher(String, '/tabela_durumu', 10)
        
        # IMU Parkur 3 subscriber
        self.parkur3_sub = self.create_subscription(String, '/parkur3_durumu', self.parkur3_callback, 10)
        
        # OpenCV penceresi
        cv2.namedWindow('Tabela Tespit', cv2.WINDOW_AUTOSIZE)
        
        # Başlangıç durumu
        self.durum_yazdir("Sistem başlatıldı - İlk tabela bekleniyor", force_print=True)
        
        # Confidence eşiklerini logla
        self.get_logger().info("Sınıf bazlı confidence eşikleri:")
        for sinif, esik in self.sinif_confidence_esikleri.items():
            self.get_logger().info(f"  {sinif}: {esik}")
        
        self.get_logger().info(f"Derinlik kamerası topic: {self.depth_topic}")
        self.get_logger().info(f"GPS topic: {self.gps_topic}")
        self.get_logger().info(f"Genel mesafe eşiği: {self.mesafe_esigi} metre")
        self.get_logger().info(f"Tabela 6 için özel mesafe eşiği: {self.tabela6_mesafe_esigi} metre")
        self.get_logger().info(f"GPS toleransı: {self.gps_toleransi} metre")
        self.get_logger().info("GPS + Görüntü kontrollü parkurlar: 1, 2, 4, 5, 6, 7, 8")
        self.get_logger().info("IMU kontrollü parkur: 3")

    def gps_callback(self, msg):
        """GPS callback fonksiyonu"""
        try:
            self.mevcut_gps_konum = {
                'lat': msg.latitude,
                'lon': msg.longitude,
                'alt': msg.altitude
            }
            self.son_gps_zamani = time.time()
            
            # GPS kontrollü parkur bitiş kontrolü
            self.gps_parkur_bitis_kontrolu()
            
            # GPS kontrollü parkur başlangıç kontrolü
            self.gps_parkur_baslangic_kontrolu()
            
        except Exception as e:
            self.get_logger().error(f'GPS callback hatası: {e}')

    def mesafe_hesapla_gps(self, konum1, konum2):
        """İki GPS koordinatı arasındaki mesafeyi hesaplar (metre cinsinden)"""
        try:
            lat1, lon1 = konum1['lat'], konum1['lon']
            lat2, lon2 = konum2['lat'], konum2['lon']
            
            # Basit düz mesafe hesaplama (küçük mesafeler için yeterli)
            # 1 derece lat/lon yaklaşık 111000 metre
            lat_diff = (lat2 - lat1) * 111000
            lon_diff = (lon2 - lon1) * 111000 * math.cos(math.radians(lat1))
            
            mesafe = math.sqrt(lat_diff**2 + lon_diff**2)
            return mesafe
            
        except Exception as e:
            self.get_logger().error(f'GPS mesafe hesaplama hatası: {e}')
            return None

    def gps_parkur_bitis_kontrolu(self):
        """GPS tabanlı parkur bitiş kontrolü"""
        if self.mevcut_gps_konum is None or self.mevcut_parkur == 0:
            return
        
        # Parkur 3 IMU ile kontrol edilir
        if self.mevcut_parkur == 3:
            return
        
        # Bitiş koordinatı var mı kontrol et
        if self.mevcut_parkur not in self.parkur_koordinatlari:
            return
        
        try:
            hedef_konum = self.parkur_koordinatlari[self.mevcut_parkur]['bitis']
            mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, hedef_konum)
            
            if mesafe is not None and mesafe <= self.gps_toleransi:
                # Parkur bitiş noktasına ulaşıldı
                tamamlanan_parkur = self.mevcut_parkur
                self.parkur_tamamla(tamamlanan_parkur)
                self.durum_yazdir(
                    f"🎯 GPS BİTİŞ: Parkur {tamamlanan_parkur} bitiş noktasına ulaşıldı! "
                    f"(Mesafe: {mesafe:.2f}m ≤ {self.gps_toleransi}m)", 
                    force_print=True
                )
                
                # GPS koordinat bilgisini logla
                self.get_logger().info(
                    f"GPS Parkur {tamamlanan_parkur} tamamlandı - "
                    f"Mevcut: ({self.mevcut_gps_konum['lat']:.6f}, {self.mevcut_gps_konum['lon']:.6f}) "
                    f"Hedef: ({hedef_konum['lat']:.6f}, {hedef_konum['lon']:.6f}) "
                    f"Mesafe: {mesafe:.2f}m"
                )
                
        except Exception as e:
            self.get_logger().error(f'GPS parkur bitiş kontrol hatası: {e}')

    def gps_parkur_baslangic_kontrolu(self):
        """GPS tabanlı parkur başlangıç kontrolü"""
        if self.mevcut_gps_konum is None or self.gps_kontrolu_beklenen_tabela is None:
            return
        
        # Parkur 3 IMU ile kontrol edilir
        if self.gps_kontrolu_beklenen_tabela == 3:
            return
        
        try:
            parkur_no = self.gps_kontrolu_beklenen_tabela
            
            # Başlangıç koordinatı var mı kontrol et
            if parkur_no not in self.parkur_koordinatlari:
                # GPS kontrolü olmayan parkur - direkt parkura gir
                self.parkura_gir(parkur_no)
                self.gps_kontrolu_beklenen_tabela = None
                self.durum_yazdir(f"⚠️  GPS koordinatı yok - Tabela {parkur_no} ile Parkur {parkur_no} başladı", force_print=True)
                return
            
            baslangic_konum = self.parkur_koordinatlari[parkur_no]['baslangic']
            mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, baslangic_konum)
            
            if mesafe is not None and mesafe <= self.gps_toleransi:
                # Parkur başlangıç noktasına ulaşıldı
                self.parkura_gir(parkur_no)
                self.gps_kontrolu_beklenen_tabela = None
                self.durum_yazdir(
                    f"🚀 GPS BAŞLANGIÇ: Tabela {parkur_no} kaybı + GPS başlangıç kontrolü - Parkur {parkur_no} başladı! "
                    f"(Mesafe: {mesafe:.2f}m ≤ {self.gps_toleransi}m)", 
                    force_print=True
                )
                
                # GPS koordinat bilgisini logla
                self.get_logger().info(
                    f"GPS Parkur {parkur_no} başladı - "
                    f"Mevcut: ({self.mevcut_gps_konum['lat']:.6f}, {self.mevcut_gps_konum['lon']:.6f}) "
                    f"Hedef: ({baslangic_konum['lat']:.6f}, {baslangic_konum['lon']:.6f}) "
                    f"Mesafe: {mesafe:.2f}m"
                )
                
        except Exception as e:
            self.get_logger().error(f'GPS parkur başlangıç kontrol hatası: {e}')

    def depth_callback(self, msg):
        """Derinlik kamerası callback fonksiyonu"""
        try:
            # Derinlik görüntüsünü CV2 formatına çevir
            # Gazebo depth kamerası genellikle 32FC1 formatında gelir
            if msg.encoding == "32FC1":
                self.depth_image = self.bridge.imgmsg_to_cv2(msg, "32FC1")
            elif msg.encoding == "16UC1":
                depth_raw = self.bridge.imgmsg_to_cv2(msg, "16UC1")
                # 16-bit depth'i metreye çevir (genellikle mm cinsinden gelir)
                self.depth_image = depth_raw.astype(np.float32) / 1000.0
            else:
                self.get_logger().warn(f"Desteklenmeyen depth encoding: {msg.encoding}")
                
        except CvBridgeError as e:
            self.get_logger().error(f'Depth görüntü dönüşüm hatası: {e}')

    def get_mesafe_esigi(self, tabela_no):
        """Tabela numarasına göre mesafe eşiğini döndür"""
        if tabela_no == 6:
            return self.tabela6_mesafe_esigi
        else:
            return self.mesafe_esigi

    def mesafe_hesapla(self, bbox):
        """Bounding box içindeki mesafeyi hesapla - İyileştirilmiş"""
        if self.depth_image is None:
            return None
        
        try:
            x1, y1, x2, y2 = bbox
            
            # Bbox koordinatlarını görüntü sınırları içinde tut
            height, width = self.depth_image.shape
            x1 = max(0, min(int(x1), width-1))
            x2 = max(0, min(int(x2), width-1))
            y1 = max(0, min(int(y1), height-1))
            y2 = max(0, min(int(y2), height-1))
            
            # Bbox çok küçükse büyüt
            if (x2 - x1) < 5 or (y2 - y1) < 5:
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                x1, x2 = max(0, center_x - 10), min(width-1, center_x + 10)
                y1, y2 = max(0, center_y - 10), min(height-1, center_y + 10)
            
            # Bbox içindeki derinlik verilerini al
            depth_roi = self.depth_image[y1:y2, x1:x2]
            
            # Geçersiz değerleri filtrele
            valid_depths = depth_roi[(depth_roi > 0.1) & 
                                    (depth_roi < 15.0) & 
                                    (np.isfinite(depth_roi))]
            
            if len(valid_depths) > 5:  # En az 5 geçerli pixel
                # Merkezi daha çok ağırlıklandır
                center_region = depth_roi[len(depth_roi)//4:3*len(depth_roi)//4, 
                                        len(depth_roi[0])//4:3*len(depth_roi[0])//4]
                center_valid = center_region[(center_region > 0.1) & 
                                        (center_region < 15.0) & 
                                        (np.isfinite(center_region))]
                
                if len(center_valid) > 2:
                    # Merkez bölge mesafesi
                    mesafe = float(np.median(center_valid))
                else:
                    # Tüm bölge mesafesi
                    mesafe = float(np.median(valid_depths))
                
                return mesafe
            else:
                return None
                
        except Exception as e:
            self.get_logger().error(f'Mesafe hesaplama hatası: {e}')
            return None
    
    def parkur3_callback(self, msg):
        """IMU'dan gelen Parkur 3 durumu"""
        try:
            data = json.loads(msg.data)
            yeni_durum = data.get('durum', 'beklemede')
            
            if yeni_durum != self.parkur3_imu_durumu:
                eski_durum = self.parkur3_imu_durumu
                self.parkur3_imu_durumu = yeni_durum
                
                if yeni_durum == "basladı":
                    self.durum_yazdir("🔄 IMU: Parkur 3 eğimi başladı - İniş/çıkış tespit edildi", force_print=True)
                elif yeni_durum == "bekleniyor" or yeni_durum == "beklemede":
                    self.durum_yazdir("⏳ IMU: Parkur 3 eğimi bekleniyor - Düz zeminde", force_print=True)
                elif yeni_durum == "bitti":
                    self.durum_yazdir("✅ IMU: Parkur 3 eğimi tamamlandı - Düz zemine dönüldü", force_print=True)
                    
                    # Eğer Parkur 3'teyken IMU "bitti" sinyali gelirse parkuru tamamla
                    if self.mevcut_parkur == 3:
                        self.parkur_tamamla(3)
                        self.durum_yazdir("🏁 Parkur 3 IMU sinyali ile tamamlandı", force_print=True)
                            
        except Exception as e:
            self.get_logger().error(f'Parkur 3 callback hatası: {e}')
    
    def get_confidence_threshold(self, class_name):
        """Sınıf adına göre confidence eşiğini döndür"""
        return self.sinif_confidence_esikleri.get(class_name, self.default_confidence_threshold)
    
    def durum_yazdir(self, mesaj="", force_print=False):
        """Sade ve anlaşılır durum yazdırma"""
        gecen_zaman = time.time() - self.baslangic_zamani
        
        # Beklenen tabela belirleme
        beklenen_str = str(self.beklenen_tabela) if self.beklenen_tabela <= 11 else "DortBitis" if self.beklenen_tabela == 99 else str(self.beklenen_tabela)
        
        # Görülen tabela string'i
        gorulen_str = str(self.gorulen_tabela) if self.gorulen_tabela and self.gorulen_tabela <= 11 else "DortBitis" if self.gorulen_tabela == 99 else str(self.gorulen_tabela) if self.gorulen_tabela else "Yok"
        
        # Mesafe bilgisini durum satırına ekle
        mesafe_str = ""
        if self.mevcut_tabela_mesafesi is not None:
            mesafe_float = float(self.mevcut_tabela_mesafesi)
            if self.mevcut_tabela_no == 6:
                mesafe_str = f", Mesafe: {mesafe_float:.2f}m (eşik: {self.tabela6_mesafe_esigi}m)"
            else:
                mesafe_str = f", Mesafe: {mesafe_float:.2f}m"
        
        # GPS bilgisi ekle
        gps_str = ""
        if self.mevcut_gps_konum is not None:
            gps_str = f", GPS: ({self.mevcut_gps_konum['lat']:.6f}, {self.mevcut_gps_konum['lon']:.6f})"
            
            # GPS kontrollü parkurda ise bitiş mesafesini göster
            if self.mevcut_parkur in self.parkur_koordinatlari and self.mevcut_parkur != 3:
                bitis_konum = self.parkur_koordinatlari[self.mevcut_parkur]['bitis']
                gps_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, bitis_konum)
                if gps_mesafe is not None:
                    gps_str += f", Bitiş mesafesi: {gps_mesafe:.2f}m"
        
        # GPS kontrolü bekleyen tabela bilgisi
        gps_bekleyen_str = ""
        if self.gps_kontrolu_beklenen_tabela is not None:
            gps_bekleyen_str = f", GPS Bekleyen: T{self.gps_kontrolu_beklenen_tabela}"
            
            # Başlangıç mesafesi de göster
            if self.mevcut_gps_konum is not None and self.gps_kontrolu_beklenen_tabela in self.parkur_koordinatlari:
                baslangic_konum = self.parkur_koordinatlari[self.gps_kontrolu_beklenen_tabela]['baslangic']
                baslangic_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, baslangic_konum)
                if baslangic_mesafe is not None:
                    gps_bekleyen_str += f" (başlangıç mesafesi: {baslangic_mesafe:.2f}m)"
        
        # Durum satırı
        durum_satiri = (f"Gorulen Tabela: {gorulen_str}{mesafe_str}, "
                    f"Mevcut Parkur: {self.mevcut_parkur if self.mevcut_parkur > 0 else 'Yok'}, "
                    f"Tamamlanan Parkur: {self.tamamlanan_parkur if self.tamamlanan_parkur > 0 else 'Yok'}, "
                    f"Beklenen Tabela: {beklenen_str}{gps_bekleyen_str}{gps_str}")
        
        # Özel durumlar ekleme
        if self.mevcut_parkur == 3:
            durum_satiri += f" [PARKUR 3 - IMU: {self.parkur3_imu_durumu.upper()}]"
        elif self.mevcut_parkur in self.parkur_koordinatlari and self.mevcut_parkur != 3:
            durum_satiri += f" [GPS KONTROLLÜ PARKUR]"
        
        if force_print or mesaj:
            if mesaj:
                print(f"[{gecen_zaman:6.1f}s] {mesaj}")
            print(f"         {durum_satiri}")
        
        # ROS mesajı gönder
        durum = {
            'zaman': round(float(gecen_zaman), 1),
            'mevcut_parkur': int(self.mevcut_parkur),
            'gorulen_tabela': gorulen_str,
            'tamamlanan_parkur': int(self.tamamlanan_parkur),
            'beklenen_tabela': beklenen_str,
            'fps': round(float(self.fps), 1),
            'parkur3_imu_durumu': str(self.parkur3_imu_durumu),
            'mevcut_tabela_mesafesi': round(float(self.mevcut_tabela_mesafesi), 2) if self.mevcut_tabela_mesafesi is not None else None,
            'tabela6_mesafe_esigi': float(self.tabela6_mesafe_esigi),
            'mevcut_gps_konum': self.mevcut_gps_konum,
            'gps_kontrol_aktif': self.mevcut_parkur in self.parkur_koordinatlari and self.mevcut_parkur != 3,
            'gps_kontrolu_beklenen_tabela': self.gps_kontrolu_beklenen_tabela
        }
        
        msg = String()
        msg.data = json.dumps(durum)
        self.result_pub.publish(msg)
    
    def nesne_tespiti(self, image):
        """YOLO ile nesne tespiti - Sınıf bazlı confidence filtreleme"""
        try:
            results = self.model(image, conf=0.1, verbose=False)
            
            tespitler = []
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        class_name = self.model.names[class_id]
                        confidence = float(box.conf[0])
                        bbox = box.xyxy[0].cpu().numpy().astype(int)
                        
                        # Sınıf bazlı confidence kontrolü
                        required_confidence = self.get_confidence_threshold(class_name)
                        
                        if confidence >= required_confidence:
                            tespitler.append({
                                'class': class_name,
                                'confidence': confidence,
                                'bbox': bbox,
                                'required_conf': required_confidence
                            })
            
            return tespitler
            
        except Exception as e:
            self.get_logger().error(f'Tespit hatası: {e}')
            return []
    
    def gecerli_tabela_bul(self, tespitler):
        """Görülen tabelalar arasından geçerli olanı bul"""
        # Görülen tüm tabelaları topla
        gorulen_tabelalar = []
        
        # Normal tabelalar
        for tespit in tespitler:
            if tespit['class'] in self.tabela_siniflar:
                sayi = self.tabela_siniflar[tespit['class']]
                gorulen_tabelalar.append(sayi)
        
        # DörtBitiş özel kontrolü
        dort_bitis_var = any(t['class'] == 'dortBitis' for t in tespitler)
        if dort_bitis_var:
            gorulen_tabelalar.append(99)
        
        if not gorulen_tabelalar:
            return None
        
        # İlk tespit - herhangi bir tabela olabilir
        if self.ilk_tespit:
            normal_tabelalar = [t for t in gorulen_tabelalar if t != 99]
            if normal_tabelalar:
                return min(normal_tabelalar)
            return None
        
        # Öncelik mantığı
        # 1. Öncelik: Eğer mevcut parkur numaralı tabela görülüyorsa (geri çıkma durumu)
        if self.mevcut_parkur > 0 and self.mevcut_parkur in gorulen_tabelalar and self.mevcut_parkur != 99:
            return self.mevcut_parkur
        
        # 2. Öncelik: DörtBitiş kontrolü - Parkur 4'teyken
        if self.mevcut_parkur == 4 and 99 in gorulen_tabelalar:
            return 99
        
        # 3. Öncelik: Beklenen tabela varsa
        if self.beklenen_tabela in gorulen_tabelalar:
            return self.beklenen_tabela
        
        # 4. Öncelik: Beklenen tabeladan sonraki tabelalar
        if self.beklenen_tabela <= 11:
            sonraki_tabelalar = [t for t in gorulen_tabelalar if t > self.beklenen_tabela and t != 99]
            if sonraki_tabelalar:
                return min(sonraki_tabelalar)
        
        # 5. Son çare: En küçük tabela (DörtBitiş hariç)
        normal_tabelalar = [t for t in gorulen_tabelalar if t != 99]
        if normal_tabelalar:
            return min(normal_tabelalar)
        
        # 6. Sadece DörtBitiş varsa ve uygun durumda
        if 99 in gorulen_tabelalar and self.tamamlanan_parkur >= 3:
            return 99
        
        return None
    
    def mevcut_tabela_mesafesi_guncelle(self, tespitler, gecerli_tabela):
        self.mevcut_tabela_mesafesi = None
        self.mevcut_tabela_bbox = None
        self.mevcut_tabela_no = gecerli_tabela
        
        if gecerli_tabela is None:
            return
        
        for tespit in tespitler:
            if ((tespit['class'] in self.tabela_siniflar and 
                 self.tabela_siniflar[tespit['class']] == gecerli_tabela) or
                (tespit['class'] == 'dortBitis' and gecerli_tabela == 99)):
                
                self.mevcut_tabela_bbox = tespit['bbox']
                hesaplanan_mesafe = self.mesafe_hesapla(tespit['bbox'])
                
                if hesaplanan_mesafe is not None:
                    self.mevcut_tabela_mesafesi = hesaplanan_mesafe
                    self.tabela_distances[gecerli_tabela] = hesaplanan_mesafe  # Mesafeyi sözlüğe kaydet
                    if gecerli_tabela == 99:
                        self.get_logger().info(f"DörtBitiş mesafe güncellendi: {hesaplanan_mesafe:.2f}m")
                    elif gecerli_tabela == 6:
                        self.get_logger().info(f"Tabela {gecerli_tabela} mesafe güncellendi: {hesaplanan_mesafe:.2f}m (eşik: {self.tabela6_mesafe_esigi}m)")
                    else:
                        self.get_logger().info(f"Tabela {gecerli_tabela} mesafe güncellendi: {hesaplanan_mesafe:.2f}m")
                else:
                    if gecerli_tabela == 99:
                        self.get_logger().warn(f"DörtBitiş için mesafe hesaplanamadı")
                    else:
                        self.get_logger().warn(f"Tabela {gecerli_tabela} için mesafe hesaplanamadı")
                
                break

    def parkur_tamamla(self, tamamlanan_parkur_no):
        """Parkur tamamlama işlemi"""
        self.tamamlanan_parkur = tamamlanan_parkur_no
        self.mevcut_parkur = 0
        
        # GPS kontrolü bekleyen tabela sıfırla
        self.gps_kontrolu_beklenen_tabela = None
        
        # Özel kontrolleri kapat
        if tamamlanan_parkur_no == 3:
            self.parkur3_imu_kontrol = False
        
        # Beklenen tabelayı güncelle
        if tamamlanan_parkur_no == 3:
            self.beklenen_tabela = 4
        elif tamamlanan_parkur_no == 4:
            self.beklenen_tabela = 5
        elif tamamlanan_parkur_no < 11:
            self.beklenen_tabela = tamamlanan_parkur_no + 1
        else:
            self.beklenen_tabela = 12
    
    def ana_mantik(self, gecerli_tabela):
        """Ana tabela işleme mantığı"""
        self.onceki_gorulen_tabela = self.gorulen_tabela
        self.gorulen_tabela = gecerli_tabela
        
        # İlk tespit durumu
        if self.ilk_tespit and gecerli_tabela is not None:
            self.ilk_tespit = False
            self.beklenen_tabela = gecerli_tabela
            self.durum_yazdir(f"İlk tabela tespit edildi: {gecerli_tabela}", force_print=True)
            return
        
        # Ana mantık: Tabela durumu değişimi kontrolü
        if self.onceki_gorulen_tabela != self.gorulen_tabela:
            
            # DURUM A: Tabela kayboldu
            if self.onceki_gorulen_tabela is not None and self.gorulen_tabela is None:
                kaybedilen_tabela = self.onceki_gorulen_tabela
                self.tabela_kaybedildi(kaybedilen_tabela)
            
            # DURUM B: Tabela tekrar görüldü
            elif self.onceki_gorulen_tabela is None and self.gorulen_tabela is not None:
                yeni_tabela = self.gorulen_tabela
                self.tabela_tekrar_goruldu(yeni_tabela)
            
            # DURUM C: Tabela değişti (bir tabeladan diğerine)
            elif (self.onceki_gorulen_tabela is not None and self.gorulen_tabela is not None and 
                self.onceki_gorulen_tabela != self.gorulen_tabela):
                kaybedilen_tabela = self.onceki_gorulen_tabela
                yeni_tabela = self.gorulen_tabela
                self.tabela_degisti(kaybedilen_tabela, yeni_tabela)

    def tabela_kaybedildi(self, kaybedilen_tabela):
        """Tabela kaybedildi fonksiyonu - GPS + Görüntü kontrollü"""
        son_mesafe = self.tabela_distances.get(kaybedilen_tabela, None)
        
        # DörtBitiş özel kontrolü (sadece görüntü kontrollü kalır)
        if kaybedilen_tabela == 99:
            if self.mevcut_parkur == 4:
                # Mesafe kontrolü yap
                if son_mesafe is not None:
                    kullanilacak_esik = self.get_mesafe_esigi(kaybedilen_tabela)
                    if son_mesafe <= kullanilacak_esik:
                        # Yakın mesafede kaybedildi - parkur tamamlandı
                        self.parkur_tamamla(4)
                        self.durum_yazdir(f"DörtBitiş kaybedildi - Yakın mesafe ({son_mesafe:.2f}m ≤ {kullanilacak_esik}m) - Parkur 4 tamamlandı", force_print=True)
                    else:
                        # Uzak mesafede kaybedildi - geçici kayıp
                        self.durum_yazdir(f"DörtBitiş kaybedildi - Uzak mesafe ({son_mesafe:.2f}m > {kullanilacak_esik}m) - Geçici kayıp varsayılıyor", force_print=True)
                else:
                    # Mesafe bilgisi yok - eski mantık kullan (güvenlik için)
                    self.parkur_tamamla(4)
                    self.durum_yazdir("DörtBitiş kaybedildi - Mesafe bilgisi yok - Eski mantık ile Parkur 4 tamamlandı", force_print=True)
            return
        
        # Parkur 3 özel kontrolü (sadece görüntü kontrollü kalır)
        if kaybedilen_tabela == 3:
            if son_mesafe is not None:
                kullanilacak_esik = self.get_mesafe_esigi(kaybedilen_tabela)
                
                if son_mesafe <= kullanilacak_esik:
                    if kaybedilen_tabela == self.beklenen_tabela:
                        self.parkura_gir(kaybedilen_tabela)
                        self.durum_yazdir(
                            f"Tabela 3 kaybedildi - Yakın mesafe ({son_mesafe:.2f}m ≤ {kullanilacak_esik}m) - Parkur 3 başladı (IMU kontrollü)",
                            force_print=True)
                else:
                    self.durum_yazdir(
                        f"Tabela 3 kaybedildi - Uzak mesafe ({son_mesafe:.2f}m > {kullanilacak_esik}m) - Geçici kayıp varsayılıyor",
                        force_print=True)
            else:
                if kaybedilen_tabela == self.beklenen_tabela:
                    self.parkura_gir(kaybedilen_tabela)
                    self.durum_yazdir(
                        f"Tabela 3 kaybedildi - Mesafe bilgisi yok - Eski mantık ile Parkur 3 başladı (IMU kontrollü)",
                        force_print=True)
            return
        
        # Diğer tüm tabelalar için GPS + Görüntü kontrollü mantık
        if son_mesafe is not None:
            kullanilacak_esik = self.get_mesafe_esigi(kaybedilen_tabela)
            
            if son_mesafe <= kullanilacak_esik:
                if kaybedilen_tabela == self.beklenen_tabela:
                    # Tabela yakın mesafede kaybedildi - GPS kontrolü başlat
                    self.gps_kontrolu_beklenen_tabela = kaybedilen_tabela
                    self.tabela_kaybolma_zamani[kaybedilen_tabela] = time.time()
                    
                    esik_info = f" (özel eşik: {kullanilacak_esik}m)" if kaybedilen_tabela == 6 else ""
                    self.durum_yazdir(
                        f"📸 GÖRÜNTÜ: Tabela {kaybedilen_tabela} kaybedildi - Yakın mesafe ({son_mesafe:.2f}m ≤ {kullanilacak_esik}m{esik_info}) - GPS başlangıç kontrolü başlatıldı",
                        force_print=True)
            else:
                esik_info = f" (özel eşik: {kullanilacak_esik}m)" if kaybedilen_tabela == 6 else ""
                self.durum_yazdir(
                    f"Tabela {kaybedilen_tabela} kaybedildi - Uzak mesafe ({son_mesafe:.2f}m > {kullanilacak_esik}m{esik_info}) - Geçici kayıp varsayılıyor",
                    force_print=True)
        else:
            if kaybedilen_tabela == self.beklenen_tabela:
                # Mesafe bilgisi yok - GPS kontrolü başlat (güvenlik için)
                self.gps_kontrolu_beklenen_tabela = kaybedilen_tabela
                self.tabela_kaybolma_zamani[kaybedilen_tabela] = time.time()
                self.durum_yazdir(
                    f"📸 GÖRÜNTÜ: Tabela {kaybedilen_tabela} kaybedildi - Mesafe bilgisi yok - GPS başlangıç kontrolü başlatıldı",
                    force_print=True)
    
    def tabela_tekrar_goruldu(self, yeni_tabela):
        """Tabela tekrar görüldüğünde çalışan fonksiyon"""
        # GPS kontrolü bekleyen tabela iptal et
        if self.gps_kontrolu_beklenen_tabela == yeni_tabela:
            self.gps_kontrolu_beklenen_tabela = None
            self.durum_yazdir(f"📸 GÖRÜNTÜ: Tabela {yeni_tabela} tekrar görüldü - GPS kontrolü iptal edildi", force_print=True)
        
        # Eğer tekrar görülen tabela şu an içinde olduğumuz parkurun tabelasıysa
        if yeni_tabela == self.mevcut_parkur:
            # Derinlik kontrolü yap
            if self.mevcut_tabela_bbox is not None:
                mesafe = self.mevcut_tabela_mesafesi
                self.son_tabela_mesafesi = mesafe
                
                if mesafe is not None:
                    kullanilacak_esik = self.get_mesafe_esigi(yeni_tabela)
                    
                    if mesafe > kullanilacak_esik:
                        # Uzak mesafe - parkurdan çık
                        self.parkurdan_cik(yeni_tabela)
                        tabela_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                        esik_info = f" (özel eşik: {kullanilacak_esik}m)" if yeni_tabela == 6 else ""
                        self.durum_yazdir(f"Tabela {tabela_str} tekrar görüldü - Uzak mesafe ({mesafe:.2f}m > {kullanilacak_esik}m{esik_info}) - Parkurdan çıkıldı", force_print=True)
                    else:
                        # Yakın mesafe - parkurda kal
                        tabela_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                        esik_info = f" (özel eşik: {kullanilacak_esik}m)" if yeni_tabela == 6 else ""
                        self.durum_yazdir(f"Tabela {tabela_str} tekrar görüldü - Yakın mesafe ({mesafe:.2f}m ≤ {kullanilacak_esik}m{esik_info}) - Parkurda kalınıyor", force_print=True)
                else:
                    # Mesafe hesaplanamadı - eski mantığı kullan
                    self.parkurdan_cik(yeni_tabela)
                    tabela_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                    self.durum_yazdir(f"Tabela {tabela_str} tekrar görüldü - Mesafe hesaplanamadı - Eski mantık ile parkurdan çıkıldı", force_print=True)
            else:
                # Bbox bilgisi yok - eski mantığı kullan
                self.parkurdan_cik(yeni_tabela)
                tabela_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                self.durum_yazdir(f"Tabela {tabela_str} tekrar görüldü - Bbox bilgisi yok - Eski mantık ile parkurdan çıkıldı", force_print=True)
        else:
            # Normal tespit - sadece bilgilendirme
            if yeni_tabela == self.beklenen_tabela:
                tabela_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                # Mesafe bilgisini de ekle
                if self.mevcut_tabela_mesafesi is not None:
                    esik_info = f" (eşik: {self.get_mesafe_esigi(yeni_tabela)}m)" if yeni_tabela == 6 else ""
                    self.durum_yazdir(f"📸 GÖRÜNTÜ: Tabela {tabela_str} görüldü - Mesafe: {self.mevcut_tabela_mesafesi:.2f}m{esik_info}", force_print=True)
                else:
                    self.durum_yazdir(f"📸 GÖRÜNTÜ: Tabela {tabela_str} görüldü", force_print=True)
    
    def tabela_degisti(self, kaybedilen_tabela, yeni_tabela):
        """Tabela değişti fonksiyonu"""
        son_mesafe = self.tabela_distances.get(kaybedilen_tabela, None)
        
        # GPS kontrolü bekleyen tabela iptal et
        if self.gps_kontrolu_beklenen_tabela == kaybedilen_tabela:
            self.gps_kontrolu_beklenen_tabela = None
        
        # Kaybedilen tabelanın uzak mesafede olup olmadığını kontrol et
        if son_mesafe is not None:
            kullanilacak_esik = self.get_mesafe_esigi(kaybedilen_tabela)
            
            if son_mesafe > kullanilacak_esik:
                tabela_str = "DörtBitiş" if kaybedilen_tabela == 99 else str(kaybedilen_tabela)
                yeni_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                esik_info = f" (özel eşik: {kullanilacak_esik}m)" if kaybedilen_tabela == 6 else ""
                self.durum_yazdir(
                    f"Tabela {tabela_str}'den {yeni_str}'e geçiş - Kaybedilen tabelanın uzak mesafesi ({son_mesafe:.2f}m > {kullanilacak_esik}m{esik_info}) - İşlem yapılmıyor",
                    force_print=True)
                return
        
        # DörtBitiş özel kontrolü (sadece görüntü kontrollü)
        if kaybedilen_tabela == 99:
            if self.mevcut_parkur == 4:
                # Mesafe kontrolü yapıldı ve yakın mesafede kaybedildi
                self.parkur_tamamla(4)
                yeni_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                kullanilacak_esik = self.get_mesafe_esigi(kaybedilen_tabela)
                mesafe_str = f" - Kaybedilen tabelanın yakın mesafesi ({son_mesafe:.2f}m ≤ {kullanilacak_esik}m)" if son_mesafe is not None else " - Mesafe bilgisi yok"
                self.durum_yazdir(
                    f"DörtBitiş'ten Tabela {yeni_str}'e geçiş{mesafe_str} - Parkur 4 tamamlandı",
                    force_print=True)
            return
        
        # Parkur 3 özel kontrolü (sadece görüntü kontrollü)
        if kaybedilen_tabela == 3:
            if kaybedilen_tabela == self.beklenen_tabela:
                self.parkura_gir(kaybedilen_tabela)
                yeni_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
                if son_mesafe is not None:
                    kullanilacak_esik = self.get_mesafe_esigi(kaybedilen_tabela)
                    mesafe_str = f" - Kaybedilen tabelanın yakın mesafesi ({son_mesafe:.2f}m ≤ {kullanilacak_esik}m)"
                else:
                    mesafe_str = " - Mesafe bilgisi yok"
                
                self.durum_yazdir(
                    f"Tabela 3'ten {yeni_str}'e geçiş{mesafe_str} - Parkur 3 başladı (IMU kontrollü)",
                    force_print=True)
            return
        
        # Diğer tabelalar için GPS + Görüntü kontrollü mantık
        if kaybedilen_tabela == self.beklenen_tabela:
            # GPS kontrolü başlat
            self.gps_kontrolu_beklenen_tabela = kaybedilen_tabela
            self.tabela_kaybolma_zamani[kaybedilen_tabela] = time.time()
            
            yeni_str = "DörtBitiş" if yeni_tabela == 99 else str(yeni_tabela)
            if son_mesafe is not None:
                kullanilacak_esik = self.get_mesafe_esigi(kaybedilen_tabela)
                esik_info = f" (özel eşik: {kullanilacak_esik}m)" if kaybedilen_tabela == 6 else ""
                mesafe_str = f" - Kaybedilen tabelanın yakın mesafesi ({son_mesafe:.2f}m ≤ {kullanilacak_esik}m{esik_info})"
            else:
                mesafe_str = " - Mesafe bilgisi yok"
            
            self.durum_yazdir(
                f"📸 GÖRÜNTÜ: Tabela {kaybedilen_tabela}'den {yeni_str}'e geçiş{mesafe_str} - GPS başlangıç kontrolü başlatıldı",
                force_print=True)

    def parkura_gir(self, tabela_no):
        """Parkura giriş işlemi"""
        # Eğer başka bir parkurdaysak, önce onu tamamla
        if self.mevcut_parkur > 0 and self.mevcut_parkur != tabela_no:
            self.parkur_tamamla(self.mevcut_parkur)
            self.durum_yazdir(f"Parkur {self.mevcut_parkur} tamamlandı", force_print=True)
        
        # GPS kontrolü bekleyen tabela sıfırla
        self.gps_kontrolu_beklenen_tabela = None
        
        # Yeni parkura gir
        self.mevcut_parkur = tabela_no
        
        # Özel parkur durumları
        if tabela_no == 3:
            self.parkur3_imu_kontrol = True
            self.beklenen_tabela = 4
            self.durum_yazdir(f"🎯 Tabela 3 geçildi - Parkur 3 başladı (IMU kontrolü)", force_print=True)
            self.durum_yazdir(f"⏳ IMU kontrolü aktif - Eğim bekleniyor (mevcut durum: {self.parkur3_imu_durumu})", force_print=True)
        elif tabela_no == 4:
            self.beklenen_tabela = 99
            self.durum_yazdir(f"Tabela 4 geçildi - Parkur 4 başladı (DörtBitiş ile tamamlanacak)", force_print=True)
        elif tabela_no in self.parkur_koordinatlari:
            # GPS kontrollü parkurlar
            self.beklenen_tabela = tabela_no + 1
            koordinatlar = self.parkur_koordinatlari[tabela_no]
            baslangic = koordinatlar['baslangic']
            bitis = koordinatlar['bitis']
            self.durum_yazdir(f"🌐 Tabela {tabela_no} geçildi - Parkur {tabela_no} başladı (GPS kontrolü)", force_print=True)
            self.durum_yazdir(f"📍 Başlangıç GPS onaylandı: ({baslangic['lat']:.6f}, {baslangic['lon']:.6f})", force_print=True)
            self.durum_yazdir(f"🎯 Hedef GPS: ({bitis['lat']:.6f}, {bitis['lon']:.6f}), Tolerans: {self.gps_toleransi}m", force_print=True)
        else:
            # Diğer parkurlar
            self.beklenen_tabela = tabela_no + 1
            self.durum_yazdir(f"Tabela {tabela_no} geçildi - Parkur {tabela_no} başladı", force_print=True)
    
    def parkurdan_cik(self, tabela_no):
        """Parkurdan çıkış işlemi"""
        eski_parkur = self.mevcut_parkur
        self.mevcut_parkur = self.tamamlanan_parkur
        self.beklenen_tabela = tabela_no
        
        # GPS kontrolü bekleyen tabela sıfırla
        self.gps_kontrolu_beklenen_tabela = None
        
        # Özel durum kontrollerini kapat
        if eski_parkur == 3:
            self.parkur3_imu_kontrol = False
        
        tabela_str = "DörtBitiş" if tabela_no == 99 else str(tabela_no)
        self.durum_yazdir(f"Tabela {tabela_str} tekrar görüldü - Parkur {eski_parkur}'ten çıkıldı (geçmemişiz)", force_print=True)
    
    def fps_hesapla(self):
        """FPS hesaplama"""
        self.frame_count += 1
        if time.time() - self.fps_start >= 1.0:
            self.fps = self.frame_count / (time.time() - self.fps_start)
            self.frame_count = 0
            self.fps_start = time.time()
    
    def gorsel_cikti(self, image, tespitler):
        """Görsel çıktı hazırla"""
        display = image.copy()
        
        # Tespitleri çiz
        for tespit in tespitler:
            x1, y1, x2, y2 = tespit['bbox']
            class_name = tespit['class']
            confidence = tespit['confidence']
            required_conf = tespit.get('required_conf', 0.5)
            
            # Mesafe belirleme
            tabela_no = None
            if class_name in self.tabela_siniflar:
                tabela_no = self.tabela_siniflar[class_name]
            elif class_name == 'dortBitis':
                tabela_no = 99
            
            # Mesafe belirleme - tutarlılık için
            if tabela_no == self.gorulen_tabela and self.mevcut_tabela_mesafesi is not None:
                # Geçerli tabela ise, sistem mesafesini kullan
                mesafe = self.mevcut_tabela_mesafesi
            else:
                # Diğer tespitler için anlık hesapla
                mesafe = self.mesafe_hesapla(tespit['bbox'])
            
            # Renk seçimi
            if class_name in self.tabela_siniflar:
                color = (0, 255, 0)  # Yeşil
            elif class_name == 'dortBitis':
                color = (0, 0, 255)  # Kırmızı
            else:
                color = (255, 0, 0)  # Mavi
            
            # Çerçeve ve etiket
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            
            # Mesafe bilgisini etikete ekle
            if mesafe is not None:
                if tabela_no == 6:
                    label = f"{class_name}: {confidence:.2f} (≥{required_conf:.2f}) - {mesafe:.2f}m (eşik: {self.tabela6_mesafe_esigi}m)"
                else:
                    label = f"{class_name}: {confidence:.2f} (≥{required_conf:.2f}) - {mesafe:.2f}m"
            else:
                label = f"{class_name}: {confidence:.2f} (≥{required_conf:.2f}) - No Depth"
            
            cv2.putText(display, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Durum bilgilerini ekle
        beklenen_str = str(self.beklenen_tabela) if self.beklenen_tabela <= 11 else "DortBitis" if self.beklenen_tabela == 99 else str(self.beklenen_tabela)
        gorulen_str = str(self.gorulen_tabela) if self.gorulen_tabela and self.gorulen_tabela <= 11 else "DortBitis" if self.gorulen_tabela == 99 else str(self.gorulen_tabela) if self.gorulen_tabela else "Yok"
        
        # Mesafe gösterimi
        if self.mevcut_tabela_mesafesi is not None:
            if self.mevcut_tabela_no == 6:
                mesafe_str = f"{self.mevcut_tabela_mesafesi:.2f}m (eşik: {self.tabela6_mesafe_esigi}m)"
            else:
                mesafe_str = f"{self.mevcut_tabela_mesafesi:.2f}m"
        else:
            mesafe_str = "N/A"
        
        status_lines = [
            f"Gorulen Tabela: {gorulen_str}",
            f"Tabela Mesafesi: {mesafe_str}",
            f"Mevcut Parkur: {self.mevcut_parkur if self.mevcut_parkur > 0 else 'Yok'}",
            f"Tamamlanan Parkur: {self.tamamlanan_parkur if self.tamamlanan_parkur > 0 else 'Yok'}",
            f"Beklenen Tabela: {beklenen_str}",
            f"FPS: {self.fps:.1f}"
        ]
        
        # GPS kontrolü bekleyen tabela bilgisi
        if self.gps_kontrolu_beklenen_tabela is not None:
            status_lines.append(f"GPS Bekleyen Tabela: {self.gps_kontrolu_beklenen_tabela}")
        
        # GPS bilgisi ekle
        if self.mevcut_gps_konum is not None:
            status_lines.append(f"GPS: ({self.mevcut_gps_konum['lat']:.6f}, {self.mevcut_gps_konum['lon']:.6f})")
            
            # Mevcut parkur için bitiş mesafesi
            if self.mevcut_parkur in self.parkur_koordinatlari and self.mevcut_parkur != 3:
                bitis_konum = self.parkur_koordinatlari[self.mevcut_parkur]['bitis']
                gps_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, bitis_konum)
                if gps_mesafe is not None:
                    status_lines.append(f"GPS Bitis Mesafesi: {gps_mesafe:.2f}m (tolerans: {self.gps_toleransi}m)")
            
            # GPS bekleyen tabela için başlangıç mesafesi
            if self.gps_kontrolu_beklenen_tabela is not None and self.gps_kontrolu_beklenen_tabela in self.parkur_koordinatlari:
                baslangic_konum = self.parkur_koordinatlari[self.gps_kontrolu_beklenen_tabela]['baslangic']
                baslangic_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, baslangic_konum)
                if baslangic_mesafe is not None:
                    status_lines.append(f"GPS Baslangic Mesafesi: {baslangic_mesafe:.2f}m (tolerans: {self.gps_toleransi}m)")
        
        # Özel durum göstergeleri
        if self.mevcut_parkur == 3:
            imu_emojis = {
                "beklemede": "⏳ BEKLENIYOR",
                "bekleniyor": "⏳ BEKLENIYOR", 
                "basladi": "🔄 BASLADI",
                "bitti": "✅ BITTI"
            }
            imu_text = imu_emojis.get(self.parkur3_imu_durumu, f"❓ {self.parkur3_imu_durumu}")
            status_lines.append(f"PARKUR 3 - IMU EGIM DURUMU: {imu_text}")
        elif self.mevcut_parkur in self.parkur_koordinatlari and self.mevcut_parkur != 3:
            status_lines.append(f"PARKUR {self.mevcut_parkur} - GPS KONTROLLU")
        
        # GPS kontrolü bekleniyor göstergesi
        if self.gps_kontrolu_beklenen_tabela is not None:
            status_lines.append(f"GPS BASLANGIC KONTROLU - TABELA {self.gps_kontrolu_beklenen_tabela}")
        
        # Arkaplan
        overlay = display.copy()
        cv2.rectangle(overlay, (10, 10), (700, 280), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
        
        # Yazıları ekle
        for i, line in enumerate(status_lines):
            if "PARKUR" in line and ("IMU" in line or "GPS" in line):
                color = (0, 255, 255)
            elif "GPS BASLANGIC KONTROLU" in line:
                color = (255, 255, 0)  # Sarı
            else:
                color = (255, 255, 255)
            cv2.putText(display, line, (15, 30 + i*18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return display
    
    def image_callback(self, msg):
        """Ana işlem döngüsü"""
        try:
            self.fps_hesapla()
            
            # Görüntü dönüşümü
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # Nesne tespiti
            tespitler = self.nesne_tespiti(cv_image)
            
            # Geçerli tabelayı bul
            gecerli_tabela = self.gecerli_tabela_bul(tespitler)
            
            # Her frame'de mevcut tabela mesafesini güncelle
            self.mevcut_tabela_mesafesi_guncelle(tespitler, gecerli_tabela)
            
            # Son tabela bbox'ını güncelle (eski mantık için)
            if gecerli_tabela is not None:
                # Geçerli tabelanın bbox'ını bul
                for tespit in tespitler:
                    if ((tespit['class'] in self.tabela_siniflar and 
                        self.tabela_siniflar[tespit['class']] == gecerli_tabela) or
                        (tespit['class'] == 'dortBitis' and gecerli_tabela == 99)):
                        self.son_tabela_bbox = tespit['bbox']
                        break
            
            # Ana mantığı çalıştır
            self.ana_mantik(gecerli_tabela)
            
            # Durum güncelle (her frame)
            self.durum_yazdir()
            
            # Görsel çıktı
            display_image = self.gorsel_cikti(cv_image, tespitler)
            cv2.imshow('Tabela Tespit', display_image)
            
            # Klavye kontrolü
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                rclpy.shutdown()
            elif key == ord('v'):  # v - durum yazdır
                self.durum_yazdir("Manuel durum sorgusu", force_print=True)
            elif key == ord('c'):  # C - confidence değerlerini göster
                print("\n=== Sınıf Bazlı Confidence Eşikleri ===")
                for sinif, esik in sorted(self.sinif_confidence_esikleri.items()):
                    print(f"{sinif:12}: {esik:.2f}")
                print("=====================================")
            elif key == ord('r'):  # R - sistemi sıfırla
                self.ilk_tespit = True
                self.gorulen_tabela = None
                self.onceki_gorulen_tabela = None
                self.mevcut_parkur = 0
                self.tamamlanan_parkur = 0
                self.beklenen_tabela = 1
                self.parkur3_imu_kontrol = False
                self.parkur3_imu_durumu = "beklemede"
                self.son_tabela_bbox = None
                self.son_tabela_mesafesi = None
                self.mevcut_tabela_mesafesi = None
                self.mevcut_tabela_bbox = None
                self.mevcut_tabela_no = None
                self.tabela_distances = {}
                self.mevcut_gps_konum = None
                self.gps_kontrolu_beklenen_tabela = None
                self.tabela_kaybolma_zamani = {}
                self.durum_yazdir("Sistem sıfırlandı", force_print=True)
            elif key == ord('m'):  # M - mesafe bilgilerini göster
                print(f"\n=== Mesafe Bilgileri ===")
                if self.mevcut_tabela_mesafesi is not None:
                    print(f"Mevcut tabela mesafesi: {self.mevcut_tabela_mesafesi:.2f}m")
                    print(f"Mevcut tabela no: {self.mevcut_tabela_no}")
                    if self.mevcut_tabela_no == 6:
                        print(f"Tabela 6 özel eşiği: {self.tabela6_mesafe_esigi}m")
                else:
                    print("Şu an görülen tabela yok")
                    
                if self.son_tabela_mesafesi is not None:
                    print(f"Son tabela mesafesi: {self.son_tabela_mesafesi:.2f}m")
                else:
                    print("Son tabela mesafesi bilgisi yok")
                    
                print(f"Genel mesafe eşiği: {self.mesafe_esigi}m")
                print(f"Tabela 6 özel mesafe eşiği: {self.tabela6_mesafe_esigi}m")
                print(f"GPS toleransı: {self.gps_toleransi}m")
                
                # GPS bilgileri
                if self.mevcut_gps_konum is not None:
                    print(f"Mevcut GPS: ({self.mevcut_gps_konum['lat']:.6f}, {self.mevcut_gps_konum['lon']:.6f})")
                    
                    # Mevcut parkur bitiş mesafesi
                    if self.mevcut_parkur in self.parkur_koordinatlari and self.mevcut_parkur != 3:
                        bitis = self.parkur_koordinatlari[self.mevcut_parkur]['bitis']
                        gps_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, bitis)
                        if gps_mesafe is not None:
                            print(f"Parkur {self.mevcut_parkur} bitiş mesafesi: {gps_mesafe:.2f}m")
                    
                    # GPS bekleyen tabela başlangıç mesafesi
                    if self.gps_kontrolu_beklenen_tabela is not None and self.gps_kontrolu_beklenen_tabela in self.parkur_koordinatlari:
                        baslangic = self.parkur_koordinatlari[self.gps_kontrolu_beklenen_tabela]['baslangic']
                        baslangic_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, baslangic)
                        if baslangic_mesafe is not None:
                            print(f"Tabela {self.gps_kontrolu_beklenen_tabela} başlangıç mesafesi: {baslangic_mesafe:.2f}m")
                else:
                    print("GPS verisi yok")
                
                # GPS kontrolü durumu
                if self.gps_kontrolu_beklenen_tabela is not None:
                    print(f"GPS kontrolü bekleyen tabela: {self.gps_kontrolu_beklenen_tabela}")
                else:
                    print("GPS kontrolü bekleyen tabela yok")
                
                # Tüm tabela mesafelerini göster
                if self.tabela_distances:
                    print("\nKaydedilen tabela mesafeleri:")
                    for tabela_no, mesafe in sorted(self.tabela_distances.items()):
                        tabela_str = "DörtBitiş" if tabela_no == 99 else str(tabela_no)
                        esik_info = f" (eşik: {self.tabela6_mesafe_esigi}m)" if tabela_no == 6 else f" (eşik: {self.mesafe_esigi}m)"
                        print(f"  Tabela {tabela_str}: {mesafe:.2f}m{esik_info}")
                else:
                    print("Hiç tabela mesafesi kaydedilmemiş")
                    
                print("========================")
            elif key == ord('g'):  # G - GPS bilgilerini göster
                print(f"\n=== GPS Bilgileri ===")
                if self.mevcut_gps_konum is not None:
                    print(f"Mevcut GPS: ({self.mevcut_gps_konum['lat']:.6f}, {self.mevcut_gps_konum['lon']:.6f}, {self.mevcut_gps_konum['alt']:.2f})")
                    print(f"Son GPS zamanı: {self.son_gps_zamani}")
                    
                    # Tüm parkur koordinatları ve mesafeler
                    print("\nParkur koordinatları ve mesafeler:")
                    for parkur_no, koordinatlar in self.parkur_koordinatlari.items():
                        baslangic = koordinatlar['baslangic']
                        bitis = koordinatlar['bitis']
                        
                        baslangic_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, baslangic)
                        bitis_mesafe = self.mesafe_hesapla_gps(self.mevcut_gps_konum, bitis)
                        
                        aktif = " [AKTİF]" if parkur_no == self.mevcut_parkur else ""
                        gps_bekleyen = " [GPS BEKLEYEN]" if parkur_no == self.gps_kontrolu_beklenen_tabela else ""
                        
                        print(f"  Parkur {parkur_no}:{aktif}{gps_bekleyen}")
                        print(f"    Başlangıç: ({baslangic['lat']:.6f}, {baslangic['lon']:.6f}) - {baslangic_mesafe:.2f}m" if baslangic_mesafe is not None else f"    Başlangıç: ({baslangic['lat']:.6f}, {baslangic['lon']:.6f}) - Mesafe hesaplanamadı")
                        print(f"    Bitiş: ({bitis['lat']:.6f}, {bitis['lon']:.6f}) - {bitis_mesafe:.2f}m" if bitis_mesafe is not None else f"    Bitiş: ({bitis['lat']:.6f}, {bitis['lon']:.6f}) - Mesafe hesaplanamadı")
                else:
                    print("GPS verisi yok")
                    
                print(f"GPS toleransı: {self.gps_toleransi}m")
                print("======================")
            
        except Exception as e:
            self.get_logger().error(f'İşlem hatası: {e}')
    
    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = TabelaTakipSistemi()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()