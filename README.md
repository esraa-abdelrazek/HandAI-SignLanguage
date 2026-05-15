# 🤟 HandAI Pro — Arabic Sign Language AI Platform

<div align="center">

**أول منصة ذكاء اصطناعي متكاملة لترجمة لغة الإشارة العربية**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)

</div>

---

## 📖 About

HandAI Pro is an AI-powered web platform that bridges the communication gap between the deaf community and the hearing world. Using state-of-the-art deep learning models and computer vision, the platform provides real-time Arabic Sign Language (ArSL) translation in both directions.

> **نحن نمنح الإشارة صوتاً، ونمنح الكلمات حياة.**

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 📷 **Real-time Recognition** | Recognize Arabic sign language gestures via webcam using Bi-LSTM + MediaPipe |
| 🤖 **3D Avatar Generation** | Convert Arabic text to sign language animations with a 3D avatar (Three.js) |
| 🧩 **Interactive Quiz** | Test your sign language knowledge with an engaging quiz system |
| 📝 **Batch Text Translation** | Translate full sentences into sequential sign language animations |
| 🎤 **Arabic Voice Control** | Navigate the entire platform using Arabic voice commands |
| 💬 **AI Chatbot** | ChatGPT-powered assistant for user support |
| 🔐 **User Authentication** | Secure signup/login system with Flask-Login |
| ⭐ **Reviews System** | Users can rate and review the platform |

---

## 🛠️ Tech Stack

**Backend:**
- Python 3.9+ / Flask
- TensorFlow / Keras (Bi-LSTM model)
- MediaPipe (Hand & Pose tracking)
- OpenCV (Video processing)
- SQLAlchemy + SQLite (Database)
- OpenAI API (Chatbot)

**Frontend:**
- HTML5 / CSS3 / JavaScript
- Three.js (3D Avatar rendering)
- Web Speech API (Voice control)
- Font Awesome (Icons)

---

## 📂 Project Structure

```
SignLanguageWebApp/
├── app.py                    # Main Flask application
├── static/
│   ├── css/                  # Stylesheets
│   ├── js/                   # JavaScript files
│   ├── models/               # 3D avatar models (GLB)
│   └── images/               # Images & team photos
├── templates/                # HTML templates
│   ├── index.html            # Landing page
│   ├── login.html            # Login page
│   ├── signup.html           # Signup page
│   ├── recognition.html      # Sign recognition tool
│   ├── generation.html       # Sign generation tool
│   ├── quiz.html             # Quiz page
│   ├── batch.html            # Batch translation
│   ├── about.html            # About us page
│   └── reviews.html          # Reviews page
├── models/                   # Trained AI models
├── data/                     # Dataset files
└── requirements.txt          # Python dependencies
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)
- Webcam (for sign recognition)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/esraa-abdelrazek/HandAI-SignLanguage.git
   cd HandAI-SignLanguage
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate    # Linux/Mac
   venv\Scripts\activate       # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set environment variables** (optional, for chatbot)
   ```bash
   export OPENAI_API_KEY=your_api_key_here    # Linux/Mac
   set OPENAI_API_KEY=your_api_key_here       # Windows
   ```

5. **Run the application**
   ```bash
   cd SignLanguageWebApp
   python app.py
   ```

6. **Open in browser**
   ```
   http://localhost:5000
   ```

---

## 🎯 Model Performance

| Metric | Value |
|--------|-------|
| Supported Signs | 100 |
| Recognition Accuracy | 97% |
| Model Architecture | Bi-LSTM |
| Input Features | MediaPipe Landmarks (Hand + Pose) |

---

## 🎤 Voice Commands

The platform supports full Arabic voice control:

| Command | Action |
|---------|--------|
| "افتح التعرف" | Open recognition page |
| "افتح التوليد" | Open generation page |
| "الكويز" | Open quiz |
| "من نحن" | Open about page |
| "انزل / اطلع" | Scroll down / up |
| "مساعدة" | Show all commands |

---

## 👥 Team

| Name | Role |
|------|------|
| **Esraa Abdelrazek** | Project Lead & Data/Models Engineer |
| **Maryem Rabie** | AI Developer & Visual Analysis |
| **Ahmed Mahmoud** | Backend Developer |
| **Sama Ismail** | 3D Avatar Developer |
| **Radwa Yasser** | Frontend & UX Developer |

---

## 📄 Copyright & License

**All Rights Reserved © 2026 HandAI Team**

This project is a private graduation project. The source code is provided here for portfolio and academic review purposes only. It is strictly prohibited to copy, distribute, modify, or use any part of this code for commercial or academic projects without explicit permission from the authors.

---

<div align="center">

**Made with ❤️ by the HandAI Team**

🤟 *Breaking the silence barrier with AI*

</div>
