## Face Mask Detection 🧠😷

A **real-time face mask detection web app** built with Python using deep learning and computer vision. It identifies whether a person in an image/video is wearing a mask or not — useful for safety and monitoring systems.

---

## 📌 Table of Contents

- 🧩 About  
- 🚀 Features  
- 🛠️ Tech Stack  
- 🧪 Demo  
- 📦 Project Structure  
- 📥 Installation  
- ▶️ Usage  
- 📈 How It Works  
- 💡 Model Info  
- 🛠️ Fixing/Training Model  
- 🤝 Contributing  
- 📜 License

---

## 🧩 About

This project uses a trained neural network to detect if a person is wearing a mask. It can work in **real-time** using live webcam video or with **static images**. The app uses a web interface (Flask) so you can upload images and receive predictions instantly. :contentReference[oaicite:1]{index=1}

---

## 🚀 Features

✔ Real-time mask detection using webcam  
✔ Detects multiple faces in a frame  
✔ Web UI for image upload & prediction  
✔ Lightweight and simple to run locally

---

## 🛠️ Tech Stack

- **Python**  
- **Flask** (web app)  
- **TensorFlow / Keras**  
- **OpenCV** (for face detection)  
- **HTML/CSS** (frontend)  
- Deep learning model for mask/no-mask classification

---

## 📦 Project Structure

Face-Mask-Detection/
├── static/
│ └── uploads/ # uploaded image storage
├── templates/
│ └── *.html # frontend pages
├── app.py # Flask app
├── fix_model.py # script to prepare/fix model (if needed)
├── face_mask.h5 # pre-trained mask detection model
├── README.md # Project documentation
├── requirements.txt # Python dependencies

---

## 📥 Installation

1. **Clone the repository**
   git clone https://github.com/Prabhatrai7/Face-Mask-Detection.git
   cd Face-Mask-Detection
   
3. **Create a virtual environment**
   python3 -m venv venv
   source venv/bin/activate
   venv\Scripts\activate

3. **Install dependencies**
   pip install -r requirements.txt

---

📈 How It Works

Face Detection
The system first detects faces in an image or video frame (e.g., using OpenCV DNN or Haar cascades).

Mask Classification
The detected face regions are passed through a trained model (face_mask.h5) that classifies each face as:

🟢 With Mask

🔴 Without Mask

Display Results
Bounding boxes and labels are drawn on the image or live stream.

---

💡 Model Info

The included model (face_mask.h5) is a pre-trained convolutional neural network trained on a dataset of masked and unmasked faces. You can replace it with your own improved model for higher accuracy.
