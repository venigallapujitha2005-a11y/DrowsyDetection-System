import pygame
import time
import os

# Get the folder where alarm_test.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Location of alarm.wav
alarm_path = os.path.join(BASE_DIR, "alarm.wav")

print("Starting alarm test...")
print("Alarm file:", alarm_path)

# Check whether alarm.wav exists
if not os.path.exists(alarm_path):
    print("ERROR: alarm.wav was not found!")
    input("Press Enter to close...")
    exit()

print("Alarm file found!")

# Start pygame audio
pygame.mixer.init()

try:
    # Load alarm
    pygame.mixer.music.load(alarm_path)

    print("Alarm loaded successfully!")
    print("Playing alarm for 10 seconds...")

    # Play alarm continuously
    pygame.mixer.music.play(-1)

    # Keep playing for 10 seconds
    time.sleep(10)

    # Stop alarm
    pygame.mixer.music.stop()

    print("Alarm test finished.")

except pygame.error as e:
    print("Pygame audio error:", e)

input("Press Enter to close...")