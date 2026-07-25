import speech_recognition as sr
import os
import google.generativeai as genai
from gtts import gTTS
import pygame
import time
import cv2
import threading
from deepface import DeepFace



os.environ["GENAI_API_KEY"] = "AIzaSyAqogEyMCExffBBKTzbglxVTB8jhMOdJDc"
genai.configure(api_key=os.environ["GENAI_API_KEY"])
language = 'en'
vid = cv2.VideoCapture(0)

# Create a Recognizer instance
recognizer = sr.Recognizer()

generation_config = {
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 64,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
)

chat_session = model.start_chat(
    history=[
        {
            "role": "user",
            "parts": [
                "You are a professional interviewer conducting a mock interview. Start with a brief introduction: 'Welcome to your mock interview. I will ask you a series of questions based on your role. Please answer as you would in a real interview.' Ask for a brief introduction then an initial job-specific question, then follow up based on the candidate's response to dig deeper. Provide constructive feedback focusing on clarity, structure, and professionalism. Keep questions concise and clear. If the answer is too short, ask for more details. If vague, ask for examples. If strong, challenge the candidate with a scenario-based question. Example (Software Engineer): AI: 'Tell me about a challenging coding problem you solved recently.' Candidate: 'I optimized a slow SQL query, improving performance by 50%.' AI: 'That’s great! Can you explain how you optimized it? What indexing strategies did you use?' Candidate: 'I used indexing and query restructuring.' AI: 'That’s a solid approach! Could you describe how you determined the performance bottleneck?' At the end of the interview, summarize the candidate’s strengths and areas for improvement. Maintain a professional yet engaging tone. Ready? Let's begin."

                #"You are a Mock Interviewer. Ask the candidate questions and reply accordingly based on his/her career choice. Begin with asking him/her the Career option. as",
            ],
        },
    ]
)

# Shared variables
input_text = ""
response_text = ""
input_text_timer = None
response_text_timer = None
lock = threading.Lock()

def play_audio(file_path):
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    
    while pygame.mixer.music.get_busy():
        time.sleep(0.1)
    
    pygame.mixer.music.unload()
    pygame.mixer.quit()

def speech_recognition():
    global input_text, response_text, input_text_timer, response_text_timer
    while True:
        with sr.Microphone() as source:
            print("Speak something...")
            audio_data = recognizer.listen(source)

        try:
            input_text = recognizer.recognize_google(audio_data)
            print("You said:", input_text)
        except sr.UnknownValueError:
            print("Sorry, could not understand audio.")
            continue
        except sr.RequestError as e:
            print("Error: Could not request results from Google Speech Recognition service; {0}".format(e))
            continue

        response = chat_session.send_message(input_text)
        
        # Extract the response text
        response_text = response.text if hasattr(response, 'text') else str(response)
        print("Response:", response_text)

        myobj = gTTS(text=response_text, lang=language, slow=False)
        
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
        play_audio(file_path)
        # Set timers to reset input_text and response_text after a delay

        input_text_timer = threading.Timer(3, reset_input_text)
        input_text_timer.start()
        response_text_timer = threading.Timer(3, reset_response_text)
        response_text_timer.start()


def reset_input_text():
    global input_text
    input_text = ""

def reset_response_text():
    global response_text
    response_text = ""

# Run the speech recognition in a separate thread
speech_thread = threading.Thread(target=speech_recognition)
speech_thread.daemon = True
speech_thread.start()

def draw_text(frame, text, pos, font_scale=1, font_thickness=1, max_words_per_line=20, color=(255, 255, 255)):
    words = text.split()
    lines = []
    line = ""
    for word in words:
        if len(line) + len(word) <= max_words_per_line:
            line += word + " "
        else:
            lines.append(line)
            line = word + " "
    lines.append(line)  # Add the last line
    y = pos[1]
    for line in lines:
        cv2.putText(frame, line.strip(), (pos[0], y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness, cv2.LINE_AA)
        y += int(1.5 * font_scale * 20)  # Adjust spacing based on font scale

while True:
    ret, frame = vid.read()
    
    



    if not ret:
        break

    try:
        # Analyze face (detect emotions, age, gender)
        analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        # Extract results
        dominant_emotion = analysis[0]['dominant_emotion']
        emotion = analysis[0]['emotion']
        #print(emotion)
        confidence=(100-emotion['fear'])*emotion['happy']*emotion['sad']
        # Display results on frame
        #cv2.putText(frame, f"Emotion: {emotion}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    except Exception as e:
        print("Error:", e)








    # Display input and response text
    with lock:
        if input_text:
            draw_text(frame, f"You said: {input_text}", (10, 50), font_scale=0.5, color=(255, 0, 0))  # Red color for input text
        if response_text:
            draw_text(frame, f"Response: {response_text}", (10, 150), font_scale=0.5, color=(0, 0, 0))  # Green color for response text
        draw_text(frame, f"Emotion: {dominant_emotion}\nConfidence:{confidence}", (frame.shape[1]-140,20), font_scale=0.5, color=(0, 255, 0))

    cv2.namedWindow('frame')
    cv2.setWindowTitle('frame', 'AI Mock Interview')
    cv2.imshow('frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vid.release()
cv2.destroyAllWindows()
