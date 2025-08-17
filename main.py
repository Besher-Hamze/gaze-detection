import cv2
import mediapipe as mp
import pyautogui
import websocket
import threading
import os
import vosk
import sounddevice as sd
import queue
import json

cam = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
screen_w, screen_h = pyautogui.size()

ws = websocket.WebSocket()

model_path = "vosk-model-small-en-us-0.15"
if not os.path.exists(model_path):
    print("Please download the model from https://alphacephei.com/vosk/models and unpack as 'model' in the current folder.")
    exit(1)

model = vosk.Model(model_path)
q = queue.Queue()
categories = ["business", "entertainment", "general", "health", "science", "sports", "technology"]

word_to_number_map = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9
}

def callback(indata, frames, time, status):
    if status:
        print(status)
    q.put(bytes(indata))

recognizer = vosk.KaldiRecognizer(model, 16000)

def recognize_speech():
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=callback):
        print("Listening for commands...")
        ws.send_binary("change_category:sports")
        while True:
            data = q.get()
            if recognizer.AcceptWaveform(data):
                result = recognizer.Result()
                command = json.loads(result)["text"]
                if command:
                    print(f"Command received: {command}")
                    if 'down' in command:
                        print("Smooth scrolling down...")
                        pyautogui.scroll(-500)
                    elif 'up' in command:
                        print("Smooth scrolling up...")
                        pyautogui.scroll(500)
                    
                    elif 'back' in command:
                        print("Back command received, going back in Chrome...")
                        pyautogui.hotkey('alt', 'left')

                    elif 'next' in command:
                        print("Forward command received, going forward in Chrome...")
                        pyautogui.hotkey('alt', 'right')
                    
                    elif 'search for' in command:
                        search_query = command.replace("search for", "").strip()
                        if search_query:
                            print(f"Searching for: {search_query}")
                            pyautogui.hotkey('ctrl', 'l')  
                            pyautogui.typewrite(f"https://www.google.com/search?q={search_query}")
                            pyautogui.press('enter')
                    
                    elif 'page' in command:
                        tab_word = command.split()[-1]
                        if tab_word in word_to_number_map:
                            tab_number = word_to_number_map[tab_word]
                            print(f"Switching to tab {tab_number}")
                            pyautogui.hotkey('ctrl', str(tab_number))
                        else:
                            print("Invalid tab command")
                    
                    elif any(category in command for category in categories):
                        for category in categories:
                            if category in command:
                                ws.send(f"change_category:{category}")
                                break

def connect_websocket():
    ws.connect("ws://localhost:8000")

# Start the speech recognition in a separate thread
threading.Thread(target=recognize_speech, daemon=True).start()

connect_websocket()

while True:
    _, frame = cam.read()
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_frame)
    landmark_points = output.multi_face_landmarks
    frame_h, frame_w, _ = frame.shape
    if landmark_points:
        landmarks = landmark_points[0].landmark
        for id, landmark in enumerate(landmarks[474:478]):
            x = int(landmark.x * frame_w)
            y = int(landmark.y * frame_h)
            cv2.circle(frame, (x, y), 3, (0, 255, 0))
            if id == 1:
                screen_x = screen_w * landmark.x
                screen_y = screen_h * landmark.y
                pyautogui.moveTo(screen_x, screen_y)
        left = [landmarks[145], landmarks[159]]
        for landmark in left:
            x = int(landmark.x * frame_w)
            y = int(landmark.y * frame_h)
            cv2.circle(frame, (x, y), 3, (0, 255, 255))
        if (left[0].y - left[1].y) < 0.01:
            pyautogui.click()

            pyautogui.sleep(1)
    cv2.imshow('Eye Controlled Mouse', frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
