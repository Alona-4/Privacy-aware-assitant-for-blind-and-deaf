import speech_recognition as sr
import pyttsx3

engine = pyttsx3.init()

def speak(text):
    print("🔊 Speaking...")
    engine.say(text)
    engine.runAndWait()

def listen():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Listening...")
        audio = r.listen(source, timeout=5, phrase_time_limit=10)

    try:
        text = r.recognize_google(audio).lower()
        print("🎧 Heard:", text)
        return text
    except Exception as e:
        print("❌ Voice error:", e)
        return ""
