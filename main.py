import threading
import sys
import time
import pyaudio
import numpy as np
import wave
import matplotlib.pyplot as plt
import speech_recognition as sr
from speech_recognition import AudioData
from huggingface_hub import InferenceClient
from PIL import Image
from config import HF_API_KEY
from datetime import datetime

stop_event=threading.Event()
MODELS=[
"stabilityai/stable-diffusion-xl-base-1.0",
"stabilityai/sdxl-turbo",
"runwayml/stable-diffusion-v1-5", # Fallback 2
]

def spinner(stop_event):
    chars = '|/-\\'
    i = 0
    while not stop_event.is_set():
        sys.stdout.write(f'\r# Recording...{chars[i%4]}')
        sys.stdout.flush()
        i += 1
        time.sleep(0.1)
    print('\n# Recording complete!')


def capture_audio(stop_event, frames, rate_width):
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=1024)
    rate_width[:] = (16000, p.get_sample_size(pyaudio.paInt16))
    while not stop_event.is_set():
        frames.append(stream.read(1024))
    stream.stop_stream()
    stream.close()
    p.terminate()


def record():
    stop_event = threading.Event()
    frames = []
    rate_width = [0, 0]
    threading.Thread(target=capture_audio, args=(stop_event, frames, rate_width), daemon=True).start()
    threading.Thread(target=spinner, args=(stop_event,), daemon=True).start()
    input("Press ENTER to stop recording!")
    stop_event.set()
    audio_data = b"".join(frames)
    rate, width = rate_width
    return audio_data, rate, width



def save(data,rate,width,filename='recording.wav'):
    with wave.open(filename,'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(data)
    print(f'Saved as :{filename}')
def transcribe(data, rate, width):
    recognizer = sr.Recognizer()
    audio = AudioData(data, rate, width)
    try:
        text = recognizer.recognize_google(audio)
        print(f"📝 Transcription: {text}")
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand audio")
    except sr.RequestError as e:
        print(f"❌ API Error: {e}")
    return ""


def plot_waveform(data, rate):
    samples = np.frombuffer(data, dtype=np.int16)
    time_axis = np.linspace(0, len(samples) / rate, len(samples))
    plt.figure(figsize=(10, 4))
    plt.plot(time_axis, samples, color='blue')
    plt.title("Your Voice Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main():
    client=InferenceClient(api_key=HF_API_KEY)
    while True:
        stop_event = threading.Event()
        print("=" * 40)
        print("IMAGE GENERATOR")
        print("=" * 40)
        print("\nDescribe an image. Speak into your microphone. (Say quit, exit, bye to quit program)...")
        audio_data, rate, width = record()
        save(audio_data, rate, width)
        prompt = transcribe(audio_data, rate, width)
        plot_waveform(audio_data, rate)

        print(f'Primary model : {MODELS[0]}')

        if prompt.lower() in ['quit','exit','q','bye', 'bye bye']:
            break
        elif not prompt:
            continue
        print('Generating prompt...')
        image=None
        for model in MODELS:
            try:
                #VIDEO
                image=client.text_to_image(prompt,model=model)
                break
            except Exception:
                print('EXECUTING NEXT!')
                continue
        if image:
            timestamp=datetime.now().strftime('%Y%m%d_%H%M%S')
            filename=f'generated_{timestamp}.png'
            image.show()
            user1=input('\nDo you want to save image? (y for yes and n for no)\n')
            if user1.lower()=='y':
                user=input(f'Current file name is {filename}. Want to change? (Y for yes and N for no):\n')
                if user.lower()=='y':
                    name1=input('What would you like to name it as? (DO NOT ADD .png AT THE END)\n')
                    filename=f'{name1}.png'
                    print(f'Saved as {filename}')
                else:
                    image.save(filename)
                    print(f'Saved as {filename}')
            else:
                print('IMAGE NOT SAVED!')
            print()
        else:
            print('ERROR! ALL MODELS HAVE FAILED!')
    print('GOOD BYE!')
    

if __name__ == "__main__":
    main()