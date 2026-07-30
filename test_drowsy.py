import cv2
import pygame
import os
import time

# =========================================================
# 1. INITIALIZE ALARM
# =========================================================

pygame.mixer.init()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALARM_PATH = os.path.join(BASE_DIR, "alarm.wav")

if not os.path.exists(ALARM_PATH):
    print("ERROR: alarm.wav not found!")
    print("Put alarm.wav inside:")
    print(BASE_DIR)
    exit()

try:
    pygame.mixer.music.load(ALARM_PATH)
    print("Alarm loaded successfully!")
except pygame.error as e:
    print("ERROR loading alarm:", e)
    exit()

# =========================================================
# 2. LOAD OPENCV FACE AND EYE DETECTORS
# =========================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

if face_cascade.empty():
    print("ERROR: Face detector could not be loaded.")
    exit()

if eye_cascade.empty():
    print("ERROR: Eye detector could not be loaded.")
    exit()

print("Face and eye detectors loaded!")


# =========================================================
# 3. OPEN WEBCAM
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam could not be opened.")
    print("Try changing VideoCapture(0) to VideoCapture(1)")
    exit()

print("Webcam started!")
print("Look at the camera.")
print("Close your eyes to test the alarm.")
print("Press Q to quit.")


# =========================================================
# 4. SETTINGS
# =========================================================

# Eyes must remain undetected for this many seconds
# before the alarm starts.
CLOSED_TIME_REQUIRED = 1.0

eyes_closed_start = None
alarm_on = False


# =========================================================
# 5. MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read webcam frame.")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # -----------------------------------------------------
    # Detect face
    # -----------------------------------------------------

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(100, 100)
    )

    eyes_detected = False

    # -----------------------------------------------------
    # Process each detected face
    # -----------------------------------------------------

    for (x, y, w, h) in faces:

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 255, 0),
            2
        )

        # IMPORTANT:
        # Only examine the upper half of the face.
        # This helps prevent the eye detector from
        # detecting the nose/mouth as an "eye".

        eye_region_gray = gray[
            y:y + int(h * 0.60),
            x:x + w
        ]

        eye_region_color = frame[
            y:y + int(h * 0.60),
            x:x + w
        ]

        # -------------------------------------------------
        # Detect eyes
        # -------------------------------------------------
        eyes = eye_cascade.detectMultiScale(
            eye_region_gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(20, 20)
        )
        # Keep only reasonable eye detections
        valid_eyes = []
        for (ex, ey, ew, eh) in eyes:

            # Ignore extremely large detections
            if ew < w * 0.40 and eh < h * 0.30:

                valid_eyes.append(
                    (ex, ey, ew, eh)
                )

                cv2.rectangle(
                    eye_region_color,
                    (ex, ey),
                    (ex + ew, ey + eh),
                    (0, 255, 0),
                    2
                )

        # If at least one eye is detected,
        # consider eyes OPEN.
        if len(valid_eyes) >= 1:
            eyes_detected = True

        break


    # =====================================================
    # 6. EYE STATE
    # =====================================================

    if len(faces) == 0:

        # No face found
        cv2.putText(
            frame,
            "NO FACE",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 255, 255),
            3
        )

        # Reset timer
        eyes_closed_start = None

        if alarm_on:
            pygame.mixer.music.stop()
            alarm_on = False

    elif eyes_detected:

        # -------------------------------------------------
        # EYES OPEN
        # -------------------------------------------------

        eyes_closed_start = None

        cv2.putText(
            frame,
            "AWAKE - EYES OPEN",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            3
        )

        # Stop alarm
        if alarm_on:

            pygame.mixer.music.stop()
            alarm_on = False

            print("ALARM OFF - EYES OPEN")


    else:

        # -------------------------------------------------
        # EYES NOT DETECTED
        # -------------------------------------------------

        if eyes_closed_start is None:
            eyes_closed_start = time.time()

        closed_time = time.time() - eyes_closed_start

        cv2.putText(
            frame,
            "EYES CLOSED",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 165, 255),
            3
        )

        cv2.putText(
            frame,
            f"Closed: {closed_time:.1f}s",
            (40, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 165, 255),
            2
        )

        # -------------------------------------------------
        # DROWSINESS / ALARM
        # -------------------------------------------------

        if closed_time >= CLOSED_TIME_REQUIRED:

            cv2.putText(
                frame,
                "DROWSY!",
                (40, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 255),
                3
            )

            cv2.putText(
                frame,
                "WAKE UP!",
                (40, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3
            )

            if not alarm_on:

                pygame.mixer.music.play(-1)

                alarm_on = True

                print("ALARM ON - EYES CLOSED")

    # =====================================================
    # 7. DISPLAY
    # =====================================================
    cv2.imshow(
        "Drowsy Driver Alert System",
        frame
    )
    # =====================================================
    # 8. QUIT WITH Q
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =========================================================
# 9. CLEANUP
# =========================================================
cap.release()
pygame.mixer.music.stop()
pygame.quit()
cv2.destroyAllWindows()
print("Program stopped.")




