# 🤟 HandAI Pro — Arabic Sign Language AI Platform

<div align="center">

**The Ultimate AI Platform for Arabic Sign Language Translation & Education**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)

</div>

---

## 📖 About The Project

HandAI Pro is a comprehensive, AI-powered web platform designed to bridge the communication gap between the deaf community and the hearing world. Using state-of-the-art deep learning architectures and real-time computer vision, the platform provides seamless two-way translation for Arabic Sign Language (ArSL) alongside an interactive educational environment.

> **Giving signs a voice, and bringing words to life.**

---

## ✨ Core AI Models & Features

### 📷 1. Sign Language Recognition (Sign-to-Text/Voice)
This feature translates real-time physical sign language into Arabic text and spoken voice using the webcam.
- **Deep Learning Architecture:** Utilizes a custom-trained **Bi-LSTM** (Bidirectional Long Short-Term Memory) neural network.
- **Computer Vision:** Employs **MediaPipe** Holistic to extract complex skeletal landmarks (Hands, Face, and Pose) from each video frame.
- **Performance:** Capable of predicting 100 distinct Arabic signs continuously with an accuracy of **97%**.
- **Real-time Processing:** Frames are collected in sequence and fed into the Bi-LSTM model to understand temporal dependencies and motion dynamics, resulting in instant text generation and Text-to-Speech (TTS) output.

### 🤖 2. Sign Language Generation (Text/Voice-to-Sign)
This feature converts spoken Arabic or written text into lifelike 3D sign language animations.
- **Natural Language Processing:** Processes Arabic text, handles tokenization, and maps words to their corresponding sign language representations.
- **3D Avatar Rendering:** Utilizes **Three.js** and WebGL to render a custom rigged avatar directly in the browser. 
- **Animation Pipeline:** The NLP output triggers specific skeletal animations (`.json` motion sequences) which the 3D avatar performs smoothly, offering a natural and human-like sign language display.

### 🧩 3. Interactive Quiz System
An engaging educational module designed to teach and test the user's knowledge of Arabic Sign Language.
- Displays animated signs or images and prompts the user to select the correct Arabic meaning.
- Features dynamic scoring, immediate feedback, and progressive difficulty to enhance the learning curve.

### 📝 4. Batch Text Translation
A robust translation tool capable of taking entire Arabic paragraphs, analyzing the sentence structure, and translating them into a sequential series of sign language animations, ensuring full context is maintained.

### 🎤 5. Arabic Voice Control Navigation
The entire platform is built with accessibility in mind, featuring continuous Arabic voice recognition via the Web Speech API. Users can navigate between pages, trigger tools, and command the interface entirely hands-free (e.g., saying "افتح التعرف" automatically redirects to the recognition module).

### 💬 6. ChatGPT-Powered Assistant
A floating, context-aware AI chatbot integrated via the OpenAI API (GPT-4o-mini). It acts as a specialized assistant for the HandAI platform, helping users understand how to use the tools, explaining sign language concepts, and providing instant accessibility support.

---

## 🛠️ Tech Stack

**Backend & AI:**
- Python 3.9 / Flask
- TensorFlow / Keras (Bi-LSTM Model)
- MediaPipe (Hand & Pose Tracking)
- OpenCV (Computer Vision)
- SQLite & SQLAlchemy (Database)
- OpenAI API (Intelligent Chatbot)

**Frontend & 3D:**
- HTML5 / Vanilla CSS / JavaScript
- Three.js (3D WebGL Avatar Rendering)
- Web Speech API (Voice Control & TTS)

---

## 📂 Project Structure

```text
HandAI-SignLanguage/
├── SignLanguageWebApp/
│   ├── app.py                    # Main Flask application & routing
│   ├── Voice_Commands.md         # Voice control documentation
│   ├── core/
│   │   ├── recognition.py        # MediaPipe & Bi-LSTM inference logic
│   │   └── generation.py         # NLP & Avatar animation mapping logic
│   ├── models/
│   │   ├── best_model.h5         # Trained Bi-LSTM recognition model
│   │   ├── word_to_sign_model.h5 # Generation mapping model
│   │   └── KARSL-100_Labels.xlsx # Dataset labels
│   ├── static/
│   │   ├── animations/           # .json animation files for Three.js
│   │   ├── avatar/               # Avatar models (See download link below)
│   │   ├── css/                  # Application stylesheets
│   │   ├── images/team/          # Team member photos
│   │   └── videos/               # GIF fallbacks for generation
│   └── templates/                # Jinja2 HTML Templates
│       ├── index.html            # Landing page & Chatbot UI
│       ├── recognition.html      # Real-time webcam recognition UI
│       ├── generation.html       # 3D Avatar generation UI
│       ├── quiz.html             # Interactive educational quiz UI
│       ├── batch.html            # Paragraph translation UI
│       └── ... (login, signup, about, reviews)
├── requirements.txt              # Python dependencies
└── .gitignore                    # Git ignore configurations
```

---

## 🚀 Getting Started

### ⚠️ Important: Download the 3D Avatar
Because the 3D Avatar file (`avatar.glb`) is very large (195 MB), it is not hosted on GitHub to respect file size limits. Before running the generation page, you must download it:
1. **[Click here to download avatar.glb from Google Drive](https://drive.google.com/file/d/1gi-GRqp6BmSmZWiVgX49ROWy7V_hGgoG/view?usp=sharing)**
2. Place the downloaded file exactly in this directory:
   `SignLanguageWebApp/static/avatar/avatar.glb`

### Installation Guide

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

4. **Set environment variables (For Chatbot)**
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
   Visit `http://localhost:5000`

---

## 👥 The HandAI Team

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
