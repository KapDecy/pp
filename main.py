import cv2
import face_recognition_models
import face_recognition
import os
import requests
import time
import numpy as np

from dotenv import dotenv_values

config = dotenv_values(".env")

# --- НАСТРОЙКИ ---
TELEGRAM_TOKEN = config["TELEGA_TOKEN"]
CHAT_ID = config["CHAT_ID"]
COOLDOWN_SECONDS = 30  # (сек)
KNOWN_FACES_DIR = "faces"

# Глобальные переменные
known_face_encodings = []
known_face_names = []
last_alert_time = 0

# --- ФУНКЦИИ ---

def send_telegram_alert(frame, name="Неизвестный"):
    """Отправляет фото нарушителя в Telegram"""
    print(f"ОБНАРУЖЕН ЧУЖАК: {name}! Отправка фото...")
    
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    ret, buffer = cv2.imencode('.jpg', frame)
    if not ret: return
    
    files = {'photo': buffer.tobytes()}
    data = {'chat_id': CHAT_ID, 'caption': f"⚠️ Внимание! Обнаружен: {name}"}
    
    try:
        requests.post(url, files=files, data=data)
    except Exception as e:
        print(f"Ошибка отправки: {e}")

def load_known_faces():
    """Загружает и кодирует лица из папки faces"""
    print("⏳ Загрузка базы лиц...")
    if not os.path.exists(KNOWN_FACES_DIR):
        os.makedirs(KNOWN_FACES_DIR)
        print(f"Создана папка {KNOWN_FACES_DIR}. Положите туда фото!")
        return

    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(KNOWN_FACES_DIR, filename)
            image = face_recognition.load_image_file(path)
            encodings = face_recognition.face_encodings(image)
            
            if encodings:
                known_face_encodings.append(encodings[0])
                name = os.path.splitext(filename)[0]
                known_face_names.append(name)
                print(f"Загружен профиль: {name}")
            else:
                print(f"Не удалось найти лицо на фото: {filename}")

def main():
    global last_alert_time
    
    # 1. Загружаем базу
    load_known_faces()
    
    # 2. Запускаем камеру
    cap = cv2.VideoCapture(0)
    
    print("Система охраны с распознаванием лиц запущена.")
    # print("Нажмите 'q' для выхода.")
    
    scaling = 2

    while True:
        ret, frame = cap.read()
        if not ret: break

        small_frame = cv2.resize(frame, (0, 0), fx=(1/scaling), fy=(1/scaling))
        # Конвертируем BGR (OpenCV) в RGB (face_recognition)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        alert_triggered = False

        for face_encoding in face_encodings:
            # Сравниваем найденное лицо со списком известных
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
            name = "Unknown"

            # Если нашли совпадение, берем имя первого совпавшего
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            face_names.append(name)

            # Логика тревоги: Если имя "Unknown"
            if name == "Unknown":
                alert_triggered = True

        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= scaling
            right *= scaling
            bottom *= scaling
            left *= scaling

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

        # Отправка уведомления
        current_time = time.time()
        if alert_triggered and (current_time - last_alert_time > COOLDOWN_SECONDS):
            send_telegram_alert(frame, name="Чужак")
            last_alert_time = current_time

        # cv2.imshow('Face Security', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()