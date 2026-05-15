import numpy as np
import pandas as pd
import os
from tensorflow import keras
from tensorflow.keras import layers

class SignGenerator:
    def __init__(self, model_path, labels_df):
        self.labels_df = labels_df
        # تنظيف الكلمات لضمان دقة البحث
        self.arabic_word_to_label_id = {str(row['Sign-Arabic']).strip(): i for i, row in labels_df.iterrows()}
        
        print("Loading Generation Model...")
        try:
            # الطريقة الصحيحة: تحميل المودل كاملاً (الهيكل + الأوزان) من الملف مباشرة
            # هذا يضمن تطابق أسماء الطبقات وأحجامها تلقائياً
            self.model = keras.models.load_model(model_path, compile=False)
            print("[SUCCESS] Generation Model loaded successfully (full model)!")
        except Exception as e:
            print(f"[WARNING] load_model failed ({e}), trying manual architecture...")
            # بناء الهيكل بما يطابق المودل المحفوظ بالضبط:
            # Input(100) -> Dense(128, name='dense_6') -> RepeatVector(30) 
            # -> LSTM(256, name='lstm_6') -> LSTM(128, name='lstm_7') 
            # -> TimeDistributed(Dense(1662), name='time_distributed_3')
            self.model = keras.Sequential([
                layers.Input(shape=(100,)),
                layers.Dense(128, activation='relu', name='dense_6'),
                layers.RepeatVector(30),
                layers.LSTM(256, return_sequences=True, name='lstm_6'),
                layers.LSTM(128, return_sequences=True, name='lstm_7'),
                layers.TimeDistributed(layers.Dense(1662), name='time_distributed_3')
            ])
            try:
                self.model.load_weights(model_path, by_name=True, skip_mismatch=True)
                print("[SUCCESS] Generation Model weights loaded (by_name)!")
            except Exception as e2:
                print(f"[FATAL] Could not load model: {e2}")

    def normalize_coordinates(self, value):
        """تحويل القيمة إلى float بدون تقييد حتى لا يتم تدمير محور العمق Z الذي غالبا ما يكون سالبا"""
        return float(value)

    def generate_avatar_animation(self, arabic_word):
        """تولد تسلسل حركة للأفاتار بناءً على الكلمة العربية المدخلة"""
        word = str(arabic_word).strip()
        if word not in self.arabic_word_to_label_id:
            return False, f"الكلمة '{word}' غير موجودة في قاعدة البيانات."
        
        label_id = self.arabic_word_to_label_id[word]
        input_vector = np.zeros((1, 100))
        if label_id < 100:
            input_vector[0, label_id] = 1
            
        # التنبؤ بالحركة
        try:
            generated_sequence = self.model.predict(input_vector, verbose=0)[0]
        except Exception as e:
            return False, f"خطأ أثناء التنبؤ: {str(e)}"
        
        formatted_data = []
        for frame in generated_sequence:
            try:
                # استخراج بيانات Pose (33 نقطة  4 قيم = 132)
                pose_raw = frame[:132]
                pose_points = []
                for i in range(33):
                    idx = i * 4
                    # Mediapipe Output: X (right), Y (up), Z (out)
                    # سنترك التصحيح النهائي لـ Three.js لضمان المطابقة البصرية
                    x = self.normalize_coordinates(pose_raw[idx])
                    y = self.normalize_coordinates(pose_raw[idx + 1])
                    z = self.normalize_coordinates(pose_raw[idx + 2])
                    confidence = self.normalize_coordinates(pose_raw[idx + 3])
                    pose_points.append([x, y, z, confidence])
                
                # استخراج بيانات اليد اليسرى (21 نقطة  3 قيم = 63)
                left_hand_raw = frame[1536:1599] if len(frame) > 1599 else np.zeros(63)
                left_hand_points = []
                for i in range(21):
                    idx = i * 3
                    if idx + 2 < len(left_hand_raw):
                        x = self.normalize_coordinates(left_hand_raw[idx])
                        y = self.normalize_coordinates(left_hand_raw[idx + 1])
                        z = self.normalize_coordinates(left_hand_raw[idx + 2])
                        left_hand_points.append([x, y, z])
                    else:
                        left_hand_points.append([0.5, 0.5, 0.5])
                
                # استخراج بيانات اليد اليمنى (21 نقطة  3 قيم = 63)
                right_hand_raw = frame[1599:1662] if len(frame) > 1662 else np.zeros(63)
                right_hand_points = []
                for i in range(21):
                    idx = i * 3
                    if idx + 2 < len(right_hand_raw):
                        x = self.normalize_coordinates(right_hand_raw[idx])
                        y = self.normalize_coordinates(right_hand_raw[idx + 1])
                        z = self.normalize_coordinates(right_hand_raw[idx + 2])
                        right_hand_points.append([x, y, z])
                    else:
                        right_hand_points.append([0.5, 0.5, 0.5])
                
                formatted_data.append({
                    "pose": pose_points,
                    "left_hand": left_hand_points,
                    "right_hand": right_hand_points
                })
            except Exception as e:
                print(f"[ERROR] Error processing frame: {e}")
                formatted_data.append({
                    "pose": [[0.5, 0.5, 0.0, 1.0] for _ in range(33)],
                    "left_hand": [[0.5, 0.5, 0.0] for _ in range(21)],
                    "right_hand": [[0.5, 0.5, 0.0] for _ in range(21)]
                })
            
        return True, formatted_data

    def generate(self, arabic_word):
        return self.generate_avatar_animation(arabic_word)