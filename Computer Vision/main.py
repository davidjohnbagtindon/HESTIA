
import cv2
from hand_detection import HandDetector

# Initialize webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot access webcam.")

# Initialize HESTIA hand detector
detector = HandDetector(
    model_path="models/hand_landmarker.task"
)

print("HESTIA Hand Detection Started!")
print("Press Q to exit.")

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Failed to capture video.")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        # Detect hands
        results = detector.detect(frame)

        # Draw hand landmarks
        frame = detector.draw_landmarks(
            frame, results
        )

        # Count detected hands
        hand_count = len(results.hand_landmarks)

        # Display system name
        cv2.putText(
            frame,
            "HESTIA - Computer Vision",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Display hand count
        cv2.putText(
            frame,
            f"Hands Detected: {hand_count}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Display webcam
        cv2.imshow(
            "HESTIA Hand Detection",
            frame
        )

        # Exit using Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()

print("HESTIA Hand Detection Stopped.")