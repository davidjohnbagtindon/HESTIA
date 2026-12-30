
import cv2
import mediapipe as mp
import time


class HandDetector:

    def __init__(self, model_path="models/hand_landmarker.task"):

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = HandLandmarker.create_from_options(options)

        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def detect(self, frame):

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = time.monotonic_ns() // 1_000_000

        results = self.detector.detect_for_video(
            mp_image, timestamp
        )

        return results

    def draw_landmarks(self, frame, results):

        height, width, _ = frame.shape

        for hand in results.hand_landmarks:

            for start, end in self.connections:

                x1 = int(hand[start].x * width)
                y1 = int(hand[start].y * height)
                x2 = int(hand[end].x * width)
                y2 = int(hand[end].y * height)

                cv2.line(
                    frame, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame, (x, y), 5,
                    (0, 0, 255), -1
                )

        return frame

    def close(self):
        self.detector.close()
