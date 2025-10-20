# dataset_collection.py
import cv2
import mediapipe as mp
import csv

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# Output CSV file
csv_file = "landmarks.csv"

cap = cv2.VideoCapture(0)
label = input("Enter gesture label (e.g. hello, stop, yes): ")

with open(csv_file, "a", newline="") as f:
    writer = csv.writer(f)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                # Extract landmarks
                landmarks = []
                for lm in handLms.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):  # Press 's' to save a sample
                    writer.writerow([label] + landmarks)
                    print("✅ Saved sample for", label)

        cv2.putText(frame, "Press 's' to save, 'q' to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Dataset Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to quit
            break

cap.release()
cv2.destroyAllWindows()
