# Emotion_Detector
🎭 Emotion Detection AI

Real-time Facial Emotion Analysis using FER + Streamlit + OpenCV

A modern, interactive Emotion Detection Dashboard built with Streamlit that detects facial emotions from camera captures, provides live analytics, emotion trends, alerts, and snapshot saving.

🚀 Features

📷 Real-time face capture via camera

🧠 Emotion detection using FER (Facial Emotion Recognition)

🎯 Dominant emotion & confidence scoring

🚨 Custom emotion alerts with threshold control

📊 Advanced dashboard with:

Bar Chart (Average Emotion Levels)

Radar Chart

Emotion Trends per Face

Emotion Distribution Pie Chart

Capture Logs Table

🖼️ Automatic face snapshot saving

⚙️ Configurable settings (MTCNN, sensitivity, alerts)

🎨 Modern UI with custom CSS styling

🛠️ Tech Stack

Python 3.8+

Streamlit

FER (Facial Emotion Recognition)

OpenCV

NumPy

Pandas

Plotly

📦 Installation Guide (Step-by-Step)
1️⃣ Clone the Repository
git clone https://github.com/your-username/emotion-detection-ai.git
cd emotion-detection-ai

Or download the ZIP and extract it.

2️⃣ Create Virtual Environment (Recommended)
🔹 Windows
python -m venv venv
venv\Scripts\activate
🔹 Mac / Linux
python3 -m venv venv
source venv/bin/activate

You should now see (venv) in your terminal.

3️⃣ Install Required Dependencies
pip install --upgrade pip
pip install streamlit fer opencv-python numpy pandas plotly

If you face TensorFlow issues, install:

pip install tensorflow
4️⃣ Verify Installation

Run:

python -c "from fer import FER; print('FER installed successfully')"

If no errors appear, you're good to go ✅

▶️ How to Run the Application

From the project directory (where your script file is located):

streamlit run emotion_app.py

Replace emotion_app.py with your actual filename if different.

🌐 After Running

A browser tab will open automatically

If not, open this manually:

http://localhost:8501
🎮 How to Use

Click the Camera button

Capture an image

The system will:

Detect faces

Analyze emotions

Display dominant emotion

Update dashboard analytics

View:

Live stats

Emotion trends

Distribution charts

Saved snapshots

⚙️ Configuration Options (Sidebar)
Feature	Description
Save Snapshots	Stores cropped face images
Annotate Frame	Draws bounding boxes + labels
Emotion Alerts	Triggers alert if emotion crosses threshold
Use MTCNN	More accurate but stricter face detection
Sensitivity	Lower = more detections (may include noise)
📁 Project Structure
emotion-detection-ai/
│
├── emotion_app.py
├── snapshots/
├── README.md
└── venv/ (optional)

Snapshots are saved automatically inside the snapshots folder.

🧠 How Emotion Detection Works

FER model detects face regions

Emotion probabilities are calculated

Softmax boosting improves subtle expression visibility

Dominant emotion is selected

Data is logged into session state

Analytics dashboard updates dynamically

❗ Common Errors & Fixes
🔹 ModuleNotFoundError: No module named 'fer'

Solution:

pip install fer

Make sure virtual environment is activated.

🔹 Camera Not Opening

Close other apps using camera

Allow browser camera permissions

Try a different browser (Chrome recommended)

🔹 TensorFlow Warnings

These are normal and safe to ignore.

💡 Future Improvements

Real-time video streaming

Emotion-based music recommender

Mood history export (CSV)

Face recognition integration

AI chatbot response based on emotion

📜 License

This project is for educational and research purposes.

👨‍💻 Author

Kumar Punit
AI , ML & Full Stack Enthusiast
