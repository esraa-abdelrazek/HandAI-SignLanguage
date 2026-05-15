import cv2
import numpy as np
import mediapipe as mp
from tensorflow import keras
from tensorflow.keras import layers

mp_holistic = mp.solutions.holistic

class SignRecognizer:
    def __init__(self, model_path, labels_df):
        # 1. إعداد البيانات ومطابقة الفهارس بناءً على ملف الإكسل والصورة
        self.labels_df = labels_df
        
        # تحويل المعرفات إلى نصوص وضمان مطابقة الترتيب (الفهرس 19 يطابق المعرف 90)
        self.actions_ids = list(labels_df['SignID'].astype(str).values)
        
        # ربط المعرف بالكلمة العربية (SignID -> Sign-Arabic)
        self.id_to_arabic = {str(row['SignID']): row['Sign-Arabic'] for _, row in labels_df.iterrows()}
        
        print("[SYSTEM] Recognition Engine Ready.")
        print(f"[INFO] Total Classes: {len(self.actions_ids)}")
        if len(self.actions_ids) > 19:
             print(f"[SYNC] Index 19 matches ID: {self.actions_ids[19]} -> Word: {self.id_to_arabic.get(self.actions_ids[19])}")

        # 2. تحميل النموذج
        print("Loading Recognition Model...")
        try:
            # محاولة تحميل المودل كاملاً أولاً
            self.model = keras.models.load_model(model_path, compile=False)
            print("[SUCCESS] Recognition Model loaded successfully (full model)!")
        except Exception as e:
            print(f"[WARNING] load_model failed ({e}), trying manual h5py...")
            # بناء الهيكل وتحميل الأوزان يدوياً
            self.model = keras.Sequential([
                layers.Input(shape=(30, 1662)),
                layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
                layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
                layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
                layers.Dense(64, activation='relu'),
                layers.Dense(32, activation='relu'),
                layers.Dense(len(self.actions_ids), activation='softmax')
            ])
            try:
                self._load_weights_manual(model_path)
                print("[SUCCESS] Recognition Model weights loaded (manual h5)!")
            except Exception as e2:
                print(f"[FATAL] Could not load recognition model: {e2}")

        # متغيرات الحالة والتحكم
        self.sequence = []
        self.sentence = []
        self.predictions_history = []
        self.threshold = 0.35  # خفض العتبة قليلاً لتحسين الاستجابة
        self.movement_threshold = 0.02  # خفض كبير - كان 0.1 وهو عالٍ جداً
        self.recent_movement = False  # تتبع الحركة الأخيرة

    def _load_weights_manual(self, model_path):
        """تحميل الأوزان يدوياً من ملف h5 بواسطة h5py لتجنب مشاكل أسماء الطبقات"""
        import h5py
        
        # ترتيب الطبقات في الملف المحفوظ
        layer_map = [
            ('bidirectional_6', ['forward_lstm_6', 'backward_lstm_6']),
            ('bidirectional_7', ['forward_lstm_7', 'backward_lstm_7']),
            ('bidirectional_8', ['forward_lstm_8', 'backward_lstm_8']),
            ('dense_6', None),
            ('dense_7', None),
            ('dense_8', None),
        ]
        
        with h5py.File(model_path, 'r') as f:
            weights_group = f['model_weights']
            
            # الحصول على اسم النموذج الأصلي (sequential_2 أو غيره)
            first_layer = weights_group['bidirectional_6']
            model_name = list(first_layer.keys())[0]  # e.g., 'sequential_2'
            
            model_layers = [l for l in self.model.layers if l.weights]  # الطبقات التي تحتوي أوزان
            
            for i, (file_layer_name, lstm_names) in enumerate(layer_map):
                if i >= len(model_layers):
                    break
                    
                layer = model_layers[i]
                h5_layer = weights_group[file_layer_name][model_name][file_layer_name]
                
                if lstm_names:
                    # Bidirectional LSTM: forward then backward
                    fw_name, bw_name = lstm_names
                    fw = h5_layer[fw_name]['lstm_cell']
                    bw = h5_layer[bw_name]['lstm_cell']
                    
                    weight_values = [
                        fw['kernel'][:],
                        fw['recurrent_kernel'][:],
                        fw['bias'][:],
                        bw['kernel'][:],
                        bw['recurrent_kernel'][:],
                        bw['bias'][:],
                    ]
                else:
                    # Dense layer
                    weight_values = [
                        h5_layer['kernel'][:],
                        h5_layer['bias'][:],
                    ]
                
                layer.set_weights(weight_values)
                print(f"   Loaded weights for {file_layer_name} -> {layer.name}")

    def extract_landmarks(self, results):
        """استخراج النقاط الـ 1662 كما تم استخدامها في التدريب"""
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
        return np.concatenate([pose, face, lh, rh])

    def predict(self, frame, holistic_model):
        """التنبؤ الذكي مع فلتر الاستقرار"""
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic_model.process(image)
        image.flags.writeable = True
        
        keypoints = self.extract_landmarks(results)
        self.sequence.append(keypoints)
        self.sequence = self.sequence[-30:] # نأخذ آخر 30 إطار
        
        # شرط وجود يدين لبدء التنبؤ
        has_hands = results.left_hand_landmarks or results.right_hand_landmarks
        
        if len(self.sequence) == 30 and has_hands:
            # حساب الحركة - نفحص آخر 5 إطارات بدلاً من إطار واحد
            # هذا يسمح بالتعرف حتى عند ثبات اليد في نهاية الإشارة
            recent_movements = []
            for j in range(max(0, len(self.sequence)-5), len(self.sequence)-1):
                mv = np.linalg.norm(self.sequence[j+1] - self.sequence[j])
                recent_movements.append(mv)
            
            max_recent_movement = max(recent_movements) if recent_movements else 0
            avg_recent_movement = np.mean(recent_movements) if recent_movements else 0
            
            # السماح بالتنبؤ إذا كانت هناك حركة حديثة (ليس فقط في الإطار الحالي)
            has_recent_movement = max_recent_movement > self.movement_threshold or avg_recent_movement > self.movement_threshold * 0.5
            
            if has_recent_movement:
                res = self.model.predict(np.expand_dims(self.sequence, axis=0), verbose=0)[0]
                action_idx = np.argmax(res)
                confidence = res[action_idx]
                
                if action_idx < len(self.actions_ids):
                    predicted_id = self.actions_ids[action_idx]
                    label = self.id_to_arabic.get(predicted_id, "Unknown")
                    
                    # طباعة التشخيص لكل تنبؤ ذي ثقة معقولة
                    if confidence > 0.3:
                        print(f" [PRED] Index: {action_idx} | ID: {predicted_id} | Word: {label} | Conf: {confidence:.2f} | Move: {max_recent_movement:.3f}")

                    if confidence > self.threshold:
                        self.predictions_history.append(label)
                        self.predictions_history = self.predictions_history[-5:]
                        
                        # فلتر الاستقرار المحسّن:
                        # - ثقة عالية (>0.7): قبول فوري
                        # - ثقة متوسطة: يتطلب تكرار مرتين
                        min_count = 1 if confidence > 0.70 else 2
                        
                        if self.predictions_history.count(label) >= min_count:
                            if len(self.sentence) == 0 or label != self.sentence[-1]:
                                self.sentence.append(label)
                                print(f" [ACCEPTED] Word: {label} | Conf: {confidence:.2f}")
                                self.sequence = [] # تصفير بعد التعرف
                                self.predictions_history = []
                            return label, confidence, " ".join(self.sentence)
        
        return "", 0.0, " ".join(self.sentence)

    def process_video_file(self, video_path, holistic_model):
        """معالجة ملف فيديو - نهج متعدد المراحل لدقة أعلى"""
        cap = cv2.VideoCapture(video_path)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f" [VIDEO INFO] FPS: {fps:.1f} | Total Frames: {total_frames}")
        
        # ============ المرحلة 1: استخراج جميع النقاط ============
        all_keypoints = []
        hand_detected = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            frame_count += 1
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic_model.process(image)
            image.flags.writeable = True
            
            keypoints = self.extract_landmarks(results)
            all_keypoints.append(keypoints)
            has_hands = bool(results.left_hand_landmarks or results.right_hand_landmarks)
            hand_detected.append(has_hands)
        
        cap.release()
        print(f" [PHASE 1] Extracted {len(all_keypoints)} frames, hands detected in {sum(hand_detected)}")
        
        if len(all_keypoints) < 10:
            print(" [ERROR] Video too short")
            return ""
        
        # ============ المرحلة 2: إيجاد الجزء النشط من الإشارة ============
        # حساب الحركة لكل إطار
        movements = [0.0]
        for i in range(1, len(all_keypoints)):
            mv = np.linalg.norm(all_keypoints[i] - all_keypoints[i-1])
            movements.append(mv)
        
        # إيجاد المنطقة ذات أعلى حركة (نافذة 30 إطار)
        window_size = 30
        if len(all_keypoints) <= window_size:
            # الفيديو قصير - استخدم كل الإطارات
            best_start = 0
            best_end = len(all_keypoints)
        else:
            # حساب مجموع الحركة لكل نافذة
            best_score = -1
            best_start = 0
            for start in range(len(all_keypoints) - window_size + 1):
                end = start + window_size
                window_movement = sum(movements[start:end])
                window_hands = sum(hand_detected[start:end])
                # النتيجة = حركة  عدد الإطارات التي بها يدين
                score = window_movement * (window_hands + 1)
                if score > best_score:
                    best_score = score
                    best_start = start
            best_end = best_start + window_size
        
        print(f" [PHASE 2] Best active window: frames {best_start}-{best_end}")
        
        # ============ المرحلة 3: تنبؤات متعددة ============
        all_predictions = []
        
        # الطريقة 1: أفضل نافذة 30 إطار (المنطقة الأكثر حركة)
        if len(all_keypoints) >= window_size:
            seq = all_keypoints[best_start:best_end]
            if len(seq) == window_size:
                res = self.model.predict(np.expand_dims(seq, axis=0), verbose=0)[0]
                idx = np.argmax(res)
                conf = res[idx]
                word = self.id_to_arabic.get(self.actions_ids[idx], "?")
                print(f" [BEST WINDOW] {word} | Conf: {conf:.3f}")
                all_predictions.append({'word': word, 'conf': conf, 'method': 'best_window'})
                
                # أعلى 3 توقعات من هذه النافذة
                top3 = np.argsort(res)[-3:][::-1]
                for t in top3:
                    w = self.id_to_arabic.get(self.actions_ids[t], "?")
                    print(f"   Top: {w} ({res[t]:.3f})")
        
        # الطريقة 2: عينة منتظمة من كامل الفيديو (30 إطار)
        if len(all_keypoints) > window_size:
            indices = np.linspace(0, len(all_keypoints)-1, window_size, dtype=int)
            seq_uniform = [all_keypoints[i] for i in indices]
            res2 = self.model.predict(np.expand_dims(seq_uniform, axis=0), verbose=0)[0]
            idx2 = np.argmax(res2)
            conf2 = res2[idx2]
            word2 = self.id_to_arabic.get(self.actions_ids[idx2], "?")
            print(f" [UNIFORM SAMPLE] {word2} | Conf: {conf2:.3f}")
            all_predictions.append({'word': word2, 'conf': conf2, 'method': 'uniform'})
        
        # الطريقة 3: نوافذ متحركة (كل 5 إطارات)
        if len(all_keypoints) >= window_size:
            step = max(3, window_size // 6)
            for start in range(0, len(all_keypoints) - window_size + 1, step):
                seq_slide = all_keypoints[start:start + window_size]
                res3 = self.model.predict(np.expand_dims(seq_slide, axis=0), verbose=0)[0]
                idx3 = np.argmax(res3)
                conf3 = res3[idx3]
                word3 = self.id_to_arabic.get(self.actions_ids[idx3], "?")
                if conf3 > 0.20:
                    all_predictions.append({'word': word3, 'conf': conf3, 'method': 'slide'})
        
        if not all_predictions:
            print(" [ERROR] No predictions generated")
            return ""
        
        # ============ المرحلة 4: تجميع النتائج ============
        word_scores = {}
        for p in all_predictions:
            word = p['word']
            conf = p['conf']
            method = p['method']
            
            # وزن إضافي لطريقة أفضل نافذة
            weight = 2.0 if method == 'best_window' else 1.0
            weighted_conf = (conf ** 2) * weight
            
            if word not in word_scores:
                word_scores[word] = {'count': 0, 'max_conf': 0.0, 'total_score': 0.0}
            
            word_scores[word]['count'] += 1
            word_scores[word]['max_conf'] = max(word_scores[word]['max_conf'], conf)
            word_scores[word]['total_score'] += weighted_conf
        
        print(" [VOTE SUMMARY]:")
        sorted_scores = sorted(word_scores.items(), key=lambda x: (x[1]['max_conf'], x[1]['total_score']), reverse=True)
        for word, score in sorted_scores[:5]:
            print(f"   -> {word} | Count: {score['count']} | MaxConf: {score['max_conf']:.3f} | Score: {score['total_score']:.3f}")
        
        best_word = sorted_scores[0][0]
        best_info = sorted_scores[0][1]
        print(f" [WINNER]: {best_word} (MaxConf: {best_info['max_conf']:.3f})")
        
        self.sentence = [best_word]
        return best_word
