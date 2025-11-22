"""
Eye Blink Detection Example using MediaPipe
- Face Mesh의 눈 랜드마크를 사용한 눈 깜빡임 감지
- EAR (Eye Aspect Ratio) 알고리즘 사용
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time


class BlinkDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Eye landmark indices (6 points per eye for EAR calculation)
        # Left eye
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        # Right eye
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]

        # Blink detection parameters
        self.EAR_THRESHOLD = 0.21  # Eye aspect ratio threshold for blink
        self.CONSEC_FRAMES = 1  # Consecutive frames for blink confirmation

        # State tracking
        self.blink_counter = 0
        self.frame_counter = 0
        self.ear_history = deque(maxlen=30)  # For visualization
        self.last_blink_time = time.time()
        self.blinks_per_minute = 0
        self.blink_times = deque(maxlen=60)  # Store last 60 blink timestamps

    def calculate_ear(self, landmarks, eye_indices):
        """Calculate Eye Aspect Ratio (EAR)"""
        # Get the 6 eye landmarks
        p1 = np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y])
        p2 = np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y])
        p3 = np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y])
        p4 = np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y])
        p5 = np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y])
        p6 = np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y])

        # Compute vertical distances
        vertical_1 = np.linalg.norm(p2 - p6)
        vertical_2 = np.linalg.norm(p3 - p5)

        # Compute horizontal distance
        horizontal = np.linalg.norm(p1 - p4)

        # Calculate EAR
        if horizontal == 0:
            return 0
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear

    def detect_blink(self, landmarks):
        """Detect blink from landmarks"""
        # Calculate EAR for both eyes
        left_ear = self.calculate_ear(landmarks, self.LEFT_EYE)
        right_ear = self.calculate_ear(landmarks, self.RIGHT_EYE)
        avg_ear = (left_ear + right_ear) / 2

        self.ear_history.append(avg_ear)

        # Check if eyes are closed
        is_blinking = False
        if avg_ear < self.EAR_THRESHOLD:
            self.frame_counter += 1
        else:
            if self.frame_counter >= self.CONSEC_FRAMES:
                self.blink_counter += 1
                is_blinking = True
                current_time = time.time()
                self.blink_times.append(current_time)
                self.last_blink_time = current_time
            self.frame_counter = 0

        # Calculate blinks per minute
        current_time = time.time()
        recent_blinks = [t for t in self.blink_times if current_time - t <= 60]
        self.blinks_per_minute = len(recent_blinks)

        return avg_ear, is_blinking

    def draw_ear_graph(self, frame, x, y, width, height):
        """Draw EAR history graph"""
        if len(self.ear_history) < 2:
            return frame

        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + height), (50, 50, 50), -1)
        cv2.rectangle(frame, (x, y), (x + width, y + height), (100, 100, 100), 1)

        # Threshold line
        threshold_y = int(y + height - (self.EAR_THRESHOLD / 0.4) * height)
        cv2.line(frame, (x, threshold_y), (x + width, threshold_y), (0, 0, 255), 1)

        # EAR graph
        points = []
        for i, ear in enumerate(self.ear_history):
            px = int(x + (i / len(self.ear_history)) * width)
            py = int(y + height - (ear / 0.4) * height)
            py = max(y, min(y + height, py))
            points.append((px, py))

        for i in range(1, len(points)):
            cv2.line(frame, points[i-1], points[i], (0, 255, 0), 2)

        # Label
        cv2.putText(frame, "EAR", (x + 5, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        return frame


def main():
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    mp_face_mesh = mp.solutions.face_mesh

    detector = BlinkDetector()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    with detector.face_mesh:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            # Flip for selfie view
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Process
            frame.flags.writeable = False
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.face_mesh.process(rgb_frame)

            frame.flags.writeable = True

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                landmarks = face_landmarks.landmark

                # Draw eye contours
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_LEFT_EYE,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)
                )
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_RIGHT_EYE,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)
                )

                # Detect blink
                ear, is_blinking = detector.detect_blink(landmarks)

                # Display info
                info_y = 30
                cv2.putText(frame, f"EAR: {ear:.3f}", (10, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                info_y += 35
                cv2.putText(frame, f"Blinks: {detector.blink_counter}", (10, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                info_y += 35
                cv2.putText(frame, f"Blinks/min: {detector.blinks_per_minute}", (10, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # Blink indicator
                if is_blinking or detector.frame_counter > 0:
                    cv2.putText(frame, "BLINK!", (w // 2 - 50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                # Draw EAR graph
                frame = detector.draw_ear_graph(frame, w - 220, 10, 200, 80)

            cv2.putText(frame, "Press ESC to exit", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Blink Detection', frame)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
