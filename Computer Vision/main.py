import cv2

# Initialize webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("HESTIA Camera System Started!")
print("Press Q to exit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Failed to capture video.")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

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

    # Display webcam feed
    cv2.imshow("HESTIA Camera System", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()