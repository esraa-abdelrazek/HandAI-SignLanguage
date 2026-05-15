import os
import re
import random
import sys
import base64
import cv2
import numpy as np
import pandas as pd
import json
import openai
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# إعدادات البيئة
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PYTHONIOENCODING'] = 'utf-8'

app = Flask(__name__)
CORS(app)

# --- إعدادات قاعدة البيانات والمصادقة ---
app.config['SECRET_KEY'] = 'sign-language-secret-key-123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    reviews = db.relationship('Review', backref='user', lazy=True)

class Review(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    text = db.Column(db.Text, nullable=False)
    rating = db.Column(db.Integer, default=5)
    created_at = db.Column(db.DateTime, default=db.func.now())

with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- إعداد مجلدات الرفع وتحميل البيانات ---
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/animations', exist_ok=True)

LABELS_PATH = 'models/KARSL-100_Labels.xlsx'
labels_df = pd.read_excel(LABELS_PATH) if os.path.exists(LABELS_PATH) else pd.DataFrame()

recognizer = None
generator = None
holistic_instance = None

def get_recognizer():
    global recognizer
    if recognizer is None:
        from core.recognition import SignRecognizer
        recognizer = SignRecognizer('models/best_model.h5', labels_df)
    return recognizer

def get_generator():
    global generator
    if generator is None:
        from core.generation import SignGenerator
        generator = SignGenerator('models/word_to_sign_model.h5', labels_df)
    return generator

def get_holistic():
    global holistic_instance
    if holistic_instance is None:
        from core.recognition import mp_holistic
        holistic_instance = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    return holistic_instance

# --- المسارات (Routes) ---

@app.route('/')
def index():
    reviews = Review.query.order_by(Review.rating.desc(), Review.created_at.desc()).limit(6).all()
    return render_template('index.html', reviews=reviews)

@app.route('/about')
def about_page():
    return render_template('about.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated: return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        # التحقق من أن اسم المستخدم غير مستخدم
        if not username or len(username) < 3:
            flash('اسم المستخدم يجب أن يكون 3 أحرف على الأقل!', 'error')
            return redirect(url_for('signup'))
        if User.query.filter_by(username=username).first():
            flash('اسم المستخدم موجود بالفعل! اختر اسماً آخر.', 'error')
            return redirect(url_for('signup'))
        # التحقق من قوة كلمة المرور
        if len(password) < 8:
            flash('كلمة المرور يجب أن تكون 8 أحرف على الأقل!', 'error')
            return redirect(url_for('signup'))
        if not re.search(r'[a-zA-Z]', password):
            flash('كلمة المرور يجب أن تحتوي على حروف إنجليزية!', 'error')
            return redirect(url_for('signup'))
        if not re.search(r'[0-9]', password):
            flash('كلمة المرور يجب أن تحتوي على أرقام!', 'error')
            return redirect(url_for('signup'))
        if not re.search(r'[!@#$%^&*()_+\-=\[\]{};:"\\|,.<>\/?~`]', password):
            flash('كلمة المرور يجب أن تحتوي على علامات خاصة مثل !@#$%^&*', 'error')
            return redirect(url_for('signup'))
        new_user = User(username=username, password=generate_password_hash(password, method='pbkdf2:sha256'))
        db.session.add(new_user); db.session.commit()
        flash('تم إنشاء الحساب بنجاح!', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated: return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username'); password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if not user or not check_password_hash(user.password, password):
            flash('خطأ في البيانات!', 'error'); return redirect(url_for('login'))
        login_user(user); return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user(); return redirect(url_for('index'))

@app.route('/recognition')
@login_required
def recognition_page(): return render_template('recognition.html')

@app.route('/generation')
@login_required
def generation_page(): return render_template('generation.html')

@app.route('/reviews')
@login_required
def reviews_page():
    reviews = Review.query.order_by(Review.rating.desc(), Review.created_at.desc()).all()
    return render_template('reviews.html', reviews=reviews)

# --- صفحة الكويز (Quiz) ---

@app.route('/quiz')
@login_required
def quiz_page():
    return render_template('quiz.html')

# --- صفحة ترجمة النصوص (Batch) ---

@app.route('/batch')
@login_required
def batch_page():
    return render_template('batch.html')

@app.route('/api/quiz/question', methods=['GET'])
@login_required
def api_quiz_question():
    """توليد سؤال كويز عشوائي مع 4 خيارات"""
    try:
        # جمع كل الكلمات المتاحة
        all_words = [str(row['Sign-Arabic']).strip() for _, row in labels_df.iterrows()]
        all_words = [w for w in all_words if w and w != 'nan']

        if len(all_words) < 4:
            return jsonify({'error': 'لا توجد كلمات كافية في قاعدة البيانات'}), 400

        # اختيار كلمة عشوائية كإجابة صحيحة
        correct_word = random.choice(all_words)

        # توليد حركة الأفاتار
        success, result = get_generator().generate_avatar_animation(correct_word)
        if not success:
            return jsonify({'error': result}), 400

        # اختيار 3 خيارات خاطئة عشوائية
        wrong_words = [w for w in all_words if w != correct_word]
        wrong_choices = random.sample(wrong_words, min(3, len(wrong_words)))

        # تجميع الخيارات وخلطها
        choices = wrong_choices + [correct_word]
        random.shuffle(choices)
        correct_index = choices.index(correct_word)

        return jsonify({
            'sequence': result,
            'choices': choices,
            'correct_index': correct_index
        })
    except Exception as e:
        print(f'Quiz Error: {e}')
        return jsonify({'error': str(e)}), 500

@app.route('/api/reviews', methods=['POST'])
@login_required
def api_add_review():
    try:
        data = request.json
        text = data.get('text', '').strip()
        rating = int(data.get('rating', 5))
        if not text or len(text) < 3:
            return jsonify({'error': 'الرجاء كتابة رأي بطول 3 أحرف على الأقل'}), 400
        if rating < 1 or rating > 5:
            rating = 5
        review = Review(user_id=current_user.id, text=text, rating=rating)
        db.session.add(review)
        db.session.commit()
        return jsonify({'success': True, 'review': {
            'id': review.id, 'text': review.text, 'rating': review.rating,
            'username': current_user.username,
            'created_at': review.created_at.strftime('%Y-%m-%d') if review.created_at else ''
        }})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/reviews', methods=['GET'])
def api_get_reviews():
    reviews = Review.query.order_by(Review.rating.desc(), Review.created_at.desc()).limit(6).all()
    return jsonify([{
        'id': r.id, 'text': r.text, 'rating': r.rating,
        'username': r.user.username,
        'created_at': r.created_at.strftime('%Y-%m-%d') if r.created_at else ''
    } for r in reviews])

# --- APIs ---

# --- ChatBot API (ChatGPT) ---
CHAT_SYSTEM_PROMPT = """أنت المساعد الذكي لمنصة HandAI Pro، وهي أول منصة ذكاء اصطناعي متكاملة لترجمة لغة الإشارة العربية.
مهمتك هي مساعدة المستخدمين في:
- شرح كيفية عمل المنصة (التعرف على الإشارات بالكاميرا، توليد الإشارات بالأفاتار ثلاثي الأبعاد)
- الإجابة عن أسئلة حول لغة الإشارة العربية
- مساعدة المستخدمين في استخدام أدوات المنصة (التعرف، التوليد، الكويز، ترجمة النصوص)
- تقديم معلومات عامة عن الصم وضعاف السمع
أجب دائماً باللغة العربية بأسلوب ودود ومختصر. لا تتجاوز 3 جمل في الرد الواحد إلا إذا طُلب منك التفصيل."""

chat_sessions = {}

@app.route('/api/chat', methods=['POST'])
def api_chat():
    try:
        data = request.json
        user_msg = data.get('message', '').strip()
        session_id = data.get('session_id', 'default')
        
        if not user_msg:
            return jsonify({'error': 'الرجاء إدخال رسالة'}), 400
        
        # إدارة سجل المحادثة لكل جلسة
        if session_id not in chat_sessions:
            chat_sessions[session_id] = []
        
        chat_sessions[session_id].append({"role": "user", "content": user_msg})
        
        # الاحتفاظ بآخر 20 رسالة فقط لتوفير التكلفة
        if len(chat_sessions[session_id]) > 20:
            chat_sessions[session_id] = chat_sessions[session_id][-20:]
        
        messages = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}] + chat_sessions[session_id]
        
        client = openai.OpenAI(api_key=os.environ.get('OPENAI_API_KEY', ''))
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=300,
            temperature=0.7
        )
        
        bot_reply = response.choices[0].message.content.strip()
        chat_sessions[session_id].append({"role": "assistant", "content": bot_reply})
        
        return jsonify({'reply': bot_reply})
    except openai.AuthenticationError as e:
        print(f'Chat Auth Error: {e}')
        return jsonify({'reply': 'خطأ في مفتاح API. الرجاء التأكد من إعداد OPENAI_API_KEY بشكل صحيح.'}), 200
    except Exception as e:
        print(f'Chat Error: {e}')
        return jsonify({'reply': f'عذراً، حدث خطأ: {str(e)[:100]}'}), 200

@app.route('/api/check_username', methods=['POST'])
def api_check_username():
    """Check if a username is already taken"""
    data = request.json
    username = data.get('username', '').strip()
    if not username or len(username) < 3:
        return jsonify({'available': False, 'message': 'اسم المستخدم قصير جداً'})
    exists = User.query.filter_by(username=username).first()
    if exists:
        return jsonify({'available': False, 'message': 'هذا الاسم مستخدم بالفعل'})
    return jsonify({'available': True, 'message': 'اسم المستخدم متاح ✅'})

@app.route('/api/recognize', methods=['POST'])
@login_required
def api_recognize():
    try:
        data = request.json
        image_data = base64.b64decode(data['image'].split(',')[1])
        nparr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        label, conf, sentence = get_recognizer().predict(frame, get_holistic())
        return jsonify({'label': label, 'confidence': float(conf), 'sentence': sentence})
    except Exception as e: return jsonify({'error': str(e)}), 500

# توليد حركة الأفاتار — يدعم كلمة واحدة أو جملة كاملة
@app.route('/api/generate', methods=['POST'])
@login_required
def api_generate():
    try:
        data = request.json
        text = data.get('word', '').strip()
        if not text:
            return jsonify({'error': 'الرجاء إدخال كلمة أو جملة'}), 400

        words = text.split()
        gen = get_generator()

        # إطارات وضعية الراحة (وقفة بين الكلمات)
        idle_frame = {
            "pose": [[0.5, 0.5, 0.0, 1.0]] * 33,
            "left_hand": [[0.5, 0.5, 0.0]] * 21,
            "right_hand": [[0.5, 0.5, 0.0]] * 21
        }
        PAUSE_FRAMES = 10  # عدد إطارات الوقفة بين الكلمات

        full_sequence = []
        translated = []
        skipped = []

        for i, word in enumerate(words):
            success, result = gen.generate_avatar_animation(word)
            if success:
                full_sequence.extend(result)
                translated.append(word)
                # إضافة وقفة بين الكلمات (ما عدا الأخيرة)
                if i < len(words) - 1:
                    full_sequence.extend([idle_frame] * PAUSE_FRAMES)
            else:
                skipped.append(word)

        if not full_sequence:
            skip_text = '، '.join(skipped) if skipped else text
            return jsonify({'error': f'الكلمات غير موجودة في القاموس: {skip_text}'}), 400

        return jsonify({
            'sequence': full_sequence,
            'avatar_model': '/static/avatar/avatar.glb',
            'translated': translated,
            'skipped': skipped
        })
    except Exception as e:
        print(f"Error in api_generate: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recognize_video', methods=['POST'])
@login_required
def api_recognize_video():
    filepath = None
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'لم يتم إرسال ملف فيديو'}), 400
        
        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'error': 'لم يتم اختيار ملف'}), 400
        
        import time
        filename = secure_filename(video_file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        video_file.save(filepath)
        
        sentence = get_recognizer().process_video_file(filepath, get_holistic())
        
        import gc
        gc.collect()
        time.sleep(0.5)
        try:
            if filepath and os.path.exists(filepath):
                os.remove(filepath)
        except:
            pass
        
        if sentence:
            words = sentence.split()
            last_word = words[-1] if words else ""
            return jsonify({
                'sentence': sentence,
                'label': last_word,
                'confidence': 1.0
            })
        else:
            return jsonify({
                'sentence': 'لم يتم التعرف على إشارات في الفيديو',
                'label': 'لم يتم التعرف',
                'confidence': 0.0
            })
                
    except Exception as e:
        print(f"❌ Error in api_recognize_video: {str(e)}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=False, port=5000, host='0.0.0.0', threaded=False)