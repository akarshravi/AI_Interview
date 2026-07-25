import sys
import cv2
import threading
import numpy as np
import speech_recognition as sr
import google.generativeai as genai
from deepface import DeepFace
from PyQt5.QtWidgets import  QScrollArea,QApplication, QWidget, QVBoxLayout, QLabel, QTextBrowser, QPushButton, QHBoxLayout
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtCore import Qt, QMetaObject, Q_ARG
from PyQt5.QtGui import QTextCursor  
from gtts import gTTS
import os
import pygame
import time


import matplotlib.pyplot as plt
from collections import deque

# Configure Google Generative AI (Replace 'YOUR_API_KEY' with your actual key)
genai.configure(api_key="AIzaSyAqogEyMCExffBBKTzbglxVTB8jhMOdJDc")
model = genai.GenerativeModel("gemini-1.5-flash")  # Change model if needed
chat_session = model.start_chat(
    history=[
        {
            "role": "user",
            "parts": [
                "You are a Mock Interviewer. Ask the candidate questions and reply accordingly based on his/her career choice. Begin with asking him/her the Career option.ask short questions.ask one at a time.",
            ],
        },
    ]
)
class MockInterviewApp(QWidget):
    def __init__(self):
        super().__init__()
        self.running=True
        self.setWindowTitle("AI Mock Interview")
        self.setGeometry(100, 100, 900, 500)
           
        # Layout
        self.layout = QHBoxLayout(self)

        # Left Column: Camera Feed & Emotion Display
        self.left_layout = QVBoxLayout()
        self.camera_label = QLabel(self)
        self.camera_label.setFixedSize(400, 400)
        self.camera_label.setStyleSheet("border: 2px solid black;")
        self.emotion_label = QLabel("Emotion: Analyzing...")
        self.emotion_label.setFont(QFont("Arial", 12, QFont.Bold))

        self.confidence_label = QLabel("Confidence: Analyzing...")
        self.confidence_label.setFont(QFont("Arial", 12, QFont.Bold))


        self.feedback_label = QLabel("FeedBack: Analyzing...")
        self.feedback_label.setFont(QFont("Arial", 12, QFont.Bold))

        
        self.left_layout.addWidget(self.camera_label)
        self.left_layout.addWidget(self.emotion_label)
        self.left_layout.addWidget(self.confidence_label)
        self.left_layout.addWidget(self.feedback_label)
        self.layout.addLayout(self.left_layout)    





        # Make Right Layout Scrollable
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)

        # Container for Right Layout
        self.scroll_widget = QWidget()
        self.right_layout = QVBoxLayout(self.scroll_widget)

        self.chat_display = QTextBrowser()
        self.chat_display.setFont(QFont("Arial", 11))
        self.start_button = QPushButton("Start Interview")
        self.stop_button = QPushButton("Stop Interview")

        self.graph_label = QLabel(self)
        self.graph_label.setFixedSize(1450, 320)  # Make the graph area larger
        self.graph_label.setStyleSheet("border: 2px solid black;")


        self.right_layout.addWidget(self.chat_display)
        self.right_layout.addWidget(self.graph_label)
        self.right_layout.addWidget(self.start_button)
        #self.right_layout.addWidget(self.stop_button)

        self.scroll_widget.setLayout(self.right_layout)
        self.scroll_area.setWidget(self.scroll_widget)

        self.layout.addWidget(self.scroll_area)

        

        # Timer for camera updates & emotion detection
        self.timer = QTimer(self)

        # Button Connections
        self.start_button.clicked.connect(self.start_interview)

        # Speech Recognizer
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
            



        self.emotion_history = {emotion: deque(maxlen=10) for emotion in ['happy', 'sad', 'angry', 'surprise', 'neutral']}
        self.time_intervals = deque(maxlen=10)
        self.confidence_history=deque(maxlen=10)
        self.last_update = time.time()
        self.last_feedback = time.time()

    def analyze_emotion(self):
        """Detects the candidate's emotion from the video frame"""
        while(self.running):
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width, channel = frame.shape
                bytes_per_line = 3 * width
                q_img = QImage(frame_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
                self.camera_label.setPixmap(QPixmap.fromImage(q_img))

                try:       
                    analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                    dominant_emotion = analysis[0]['dominant_emotion']
                    emotions=analysis[0]['emotion']
                    confidence =round((100-emotions['fear'])*(emotions['happy']+emotions['neutral'])/100)
                    
                
                
                
                    # Store emotions every 3 seconds
                    if time.time() - self.last_update >= 3:
                        self.last_update = time.time()
                        self.time_intervals.append(time.strftime('%S'))
                        for emotion in self.emotion_history:
                            self.emotion_history[emotion].append(emotions.get(emotion, 0))
                        self.confidence_history.append(confidence)
                        self.confidence_label.setText(f"Confidence: {confidence }% ")
                        self.emotion_label.setText(f"Emotion: {dominant_emotion.capitalize()}")
                        self.update_graph()    
                    if time.time() - self.last_feedback >=10:
                        self.last_feedback = time.time()
                        avg_confidence=sum(self.confidence_history)/len(self.confidence_history)
                        
                        feedback='Analyzing'
                        if (avg_confidence>50):
                            feedback='Great work!\nKeep it up'
                        elif (avg_confidence<10):
                            feedback='Work on your posture\nMake your appeal more professional'
                        else:
                            feedback='Good work!\nYou can do better'
                        self.feedback_label.setText(f"FeedBack: {feedback} ")                                                             

                
                
                except Exception as e:
                    self.emotion_label.setText("Emotion: Not detected")
                    self.confidence_label.setText("Confidence: Not detected")

    def update_graph(self):
            """Updates the emotion graph every 3 seconds."""
            plt.figure(figsize=(16, 3))
            colors = {'happy': 'g', 'sad': 'b', 'angry': 'r', 'surprise': 'y', 'neutral': 'c'}
            for emotion, values in self.emotion_history.items():
                plt.plot(self.time_intervals, values, marker='o', linestyle='-', color=colors[emotion], label=emotion.capitalize())

            plt.plot(self.time_intervals, self.confidence_history, marker='o', linestyle='-', color='k', label='Confidence')

            plt.xlabel("Time (seconds)")
            plt.ylabel("Emotion Level")
            plt.title("Emotions Over Time")
            plt.xticks(rotation=45)
            plt.legend()
            plt.grid()
            
            plt.savefig("emotion_graph.png", bbox_inches="tight")
            plt.close()
            
            self.graph_label.setPixmap(QPixmap("emotion_graph.png"))




    def start_interview(self):
        self.cap = cv2.VideoCapture(0)
        self.running=True
        self.timer.start(30)  # Start camera feed
        self.add_message("Interviewer", "Welcome to the mock interview! Please introduce yourself.")

        # Start speech recognition in a separate thread
        threading.Thread(target=self.speech_recognition, daemon=True).start()

        threading.Thread(target=self.analyze_emotion, daemon=True).start()



    def speech_recognition(self):
        global text,ai_response
        while(self.running):
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source)
                self.add_message("Interviewer", "Listening...")
                audio = self.recognizer.listen(source)

                try:
                    text = self.recognizer.recognize_google(audio)
                    self.add_message("You", text)
                except sr.UnknownValueError:
                    self.add_message("Interviewer", "Sorry, I couldn't understand.")
                    continue
                except sr.RequestError:
                    self.add_message("Interviewer", "Network error. Please check your connection.")
                    continue



                # Get AI response
                ai_response = self.get_ai_response(text)
                self.add_message("Interviewer", ai_response)

                myobj = gTTS(text=ai_response, lang='en', slow=False)
        
                # Check if file is in use before saving
                file_path = "welcome.mp3"
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except PermissionError:
                        print(f"PermissionError: Unable to delete {file_path}, file is in use.")
                        continue

                myobj.save(file_path)

                # Play the audio file
                self.play_audio(file_path)
                # Set timers to reset input_text and response_text after a delay   

                input_text_timer = threading.Timer(3, self.reset_text)
                input_text_timer.start()
                response_text_timer = threading.Timer(3, self.reset_ai_response)
                response_text_timer.start()
    def reset_text(self):
        global text
        text = ""

    def reset_ai_response(self):
        global ai_response
        ai_response = ""

    def play_audio(self,file_path):
        pygame.mixer.init()
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()
        
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        
        pygame.mixer.music.unload()
        pygame.mixer.quit()

    def get_ai_response(self, text):
        """Sends user input to Google Generative AI and gets a response"""
        try:
            response = chat_session.send_message(text)
            return response.text
        except Exception as e:
            return f"AI Error: {str(e)}"

    from PyQt5.QtCore import QMetaObject, Qt, Q_ARG

    def add_message(self, sender, message):
        if sender == "You":
            self.chat_display.append(f'<p style="color: blue; text-align: right;"><b>{sender}:</b> {message}</p>')
        else:
            self.chat_display.append(f'<p style="color: green; text-align: left;"><b>{sender}:</b> {message}</p>')


   

    def closeEvent(self, event):
        self.cap.release()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MockInterviewApp()
    window.show()
    app.running=False
    sys.exit(app.exec_())
