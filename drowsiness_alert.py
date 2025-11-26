import cv2 
import mediapipe as mp 
import numpy as np 
import time 
from playsound import playsound 
from threading import Thread 
from twilio.rest import Client 
 
# Twilio setup - replace with your credentials 
TWILIO_ACCOUNT_SID = 'YOUR_SID' 
TWILIO_AUTH_TOKEN = 'YOUR_AUTH_TOKEN' 
TWILIO_PHONE_NUMBER = '+14067294081'  # Twilio phone number 
TARGET_PHONE_NUMBER = 'YOUR_MOBILE_NUMBER'  # Your verified number (must be verified 
if using trial account) 
 
# Initialize Twilio client 
twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN) 
 
# Mediapipe face mesh initialization 
mp_face_mesh = mp.solutions.face_mesh 
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, 
                                  max_num_faces=1, 
                                  min_detection_confidence=0.5, 
                                  min_tracking_confidence=0.5) 
 
# Eye and face landmarks 
LEFT_EYE = [33, 160, 158, 133, 153, 144] 
RIGHT_EYE = [362, 385, 387, 263, 373, 380] 
FACIAL_LANDMARKS_FOR_HEAD_POSE = [1, 152, 33, 263, 61, 291] 
FACE_3D_MODEL_POINTS = np.array([ 
    [0.0, 0.0, 0.0], 
    [0.0, -63.6, -12.5], 
    [-43.3, 32.7, -26.0], 
    [43.3, 32.7, -26.0], 
    [-28.9, -28.9, -24.1], 
    [28.9, -28.9, -24.1] 
], dtype=np.float64) 
 
# Play alarm sound in background 
def play_alarm_sound(): 
    def play(): 
        try: 
            playsound("alarm.mp3") 
        except Exception as e: 
            print(f"[ERROR] Could not play sound: {e}") 
    Thread(target=play, daemon=True).start() 
 
# Send SMS using Twilio 
last_sms_time = 0 
sms_cooldown_seconds = 60 
 
def send_sms_alert(message): 
    global last_sms_time 
    now = time.time() 
    if now - last_sms_time < sms_cooldown_seconds: 
        return 
    try: 
        twilio_client.messages.create( 
            body=message, 
            from_=TWILIO_PHONE_NUMBER, 
            to=TARGET_PHONE_NUMBER 
        ) 
        print(f"[INFO] SMS sent: {message}") 
        last_sms_time = now 
    except Exception as e: 
        print(f"[ERROR] Failed to send SMS:\n{e}\n\nCheck that the number is verified if using 
a trial account.") 
 
# Calculate Eye Aspect Ratio 
def eye_aspect_ratio(landmarks, eye_indices): 
    p1 = np.array(landmarks[eye_indices[1]]) 
    p2 = np.array(landmarks[eye_indices[5]]) 
    p3 = np.array(landmarks[eye_indices[2]]) 
    p4 = np.array(landmarks[eye_indices[4]]) 
    p0 = np.array(landmarks[eye_indices[0]]) 
    p5 = np.array(landmarks[eye_indices[3]]) 
 
    vertical1 = np.linalg.norm(p2 - p4) 
    vertical2 = np.linalg.norm(p1 - p5) 
    horizontal = np.linalg.norm(p0 - p3) 
 
    return (vertical1 + vertical2) / (2.0 * horizontal) 
 
# Estimate head pose 
def estimate_head_pose(image_points, size): 
    focal_length = size[1] 
    center = (size[1] / 2, size[0] / 2) 
    camera_matrix = np.array( 
        [[focal_length, 0, center[0]], 
         [0, focal_length, center[1]], 
         [0, 0, 1]], dtype="double" 
    ) 
    dist_coeffs = np.zeros((4, 1)) 
    success, rotation_vector, translation_vector = cv2.solvePnP( 
        FACE_3D_MODEL_POINTS, 
        image_points, 
        camera_matrix, 
        dist_coeffs, 
        flags=cv2.SOLVEPNP_ITERATIVE 
    ) 
    if not success: 
        return None 
 
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector) 
    proj_matrix = np.hstack((rotation_matrix, translation_vector)) 
    _, _, _, _, _, _, eulerAngles = cv2.decomposeProjectionMatrix(proj_matrix) 
    pitch, yaw, roll = [float(angle) for angle in eulerAngles] 
    return yaw, pitch, roll 
 
def main(): 
    cap = cv2.VideoCapture(0) 
    if not cap.isOpened(): 
        print("[ERROR] Could not open webcam.") 
        return 
 
    EAR_THRESHOLD = 0.23 
    HEAD_YAW_THRESHOLD = 15.0 
 
    while True: 
        ret, frame = cap.read() 
        if not ret: 
            break 
 
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
        results = face_mesh.process(frame_rgb) 
 
        if results.multi_face_landmarks: 
            face_landmarks = results.multi_face_landmarks[0] 
            height, width, _ = frame.shape 
            landmarks = [(int(lm.x * width), int(lm.y * height)) for lm in face_landmarks.landmark] 
 
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE) 
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE) 
            avg_ear = (left_ear + right_ear) / 2.0 
 
            image_points = np.array([landmarks[i] for i in 
FACIAL_LANDMARKS_FOR_HEAD_POSE], dtype=np.float64) 
            pose = estimate_head_pose(image_points, frame.shape) 
 
            abnormal_type = None 
            if pose: 
                yaw, pitch, roll = pose 
                if avg_ear < EAR_THRESHOLD: 
                    abnormal_type = "Eyes Closed" 
                elif yaw > HEAD_YAW_THRESHOLD: 
                    abnormal_type = "Looking Left" 
                elif yaw < -HEAD_YAW_THRESHOLD: 
                    abnormal_type = "Looking Right" 
 
            if abnormal_type: 
                cv2.putText(frame, f"Abnormal: {abnormal_type}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2) 
                play_alarm_sound() 
                send_sms_alert(f"Alert: {abnormal_type} detected!") 
            else: 
                cv2.putText(frame, "Normal", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2) 
 
        else: 
            cv2.putText(frame, "No face detected", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2) 
 
        cv2.imshow("Monitor", frame) 
        if cv2.waitKey(1) & 0xFF == 27: 
            break 
 
    cap.release() 
    cv2.destroyAllWindows() 
 
if __name__ == '__main__': 
    main() 
 
 