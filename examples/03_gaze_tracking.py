"""
Gaze Tracking Example using MediaPipe
- Face Mesh의 홍채(iris) 랜드마크를 사용한 시선 추적
- 시선 방향 추정 (center, left, right, up, down)
"""

import cv2
import mediapipe as mp
import numpy as np


class GazeTracker:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,  # Required for iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Landmark indices
        self.LEFT_IRIS_CENTER = 473
        self.RIGHT_IRIS_CENTER = 468
        self.LEFT_EYE_INNER = 362
        self.LEFT_EYE_OUTER = 263
        self.RIGHT_EYE_INNER = 133
        self.RIGHT_EYE_OUTER = 33
        self.LEFT_EYE_TOP = 386
        self.LEFT_EYE_BOTTOM = 374
        self.RIGHT_EYE_TOP = 159
        self.RIGHT_EYE_BOTTOM = 145

    def get_gaze_direction(self, landmarks):
        """Calculate gaze direction from iris position"""
        # Get eye corners
        left_inner = landmarks[self.LEFT_EYE_INNER]
        left_outer = landmarks[self.LEFT_EYE_OUTER]
        right_inner = landmarks[self.RIGHT_EYE_INNER]
        right_outer = landmarks[self.RIGHT_EYE_OUTER]

        # Get iris centers
        left_iris = landmarks[self.LEFT_IRIS_CENTER]
        right_iris = landmarks[self.RIGHT_IRIS_CENTER]

        # Calculate horizontal ratio
        left_eye_width = abs(left_outer.x - left_inner.x)
        right_eye_width = abs(right_outer.x - right_inner.x)

        left_h_ratio = (left_iris.x - left_inner.x) / left_eye_width if left_eye_width > 0 else 0.5
        right_h_ratio = (right_iris.x - right_inner.x) / right_eye_width if right_eye_width > 0 else 0.5
        h_ratio = (left_h_ratio + right_h_ratio) / 2

        # Calculate vertical ratio
        left_top = landmarks[self.LEFT_EYE_TOP]
        left_bottom = landmarks[self.LEFT_EYE_BOTTOM]
        right_top = landmarks[self.RIGHT_EYE_TOP]
        right_bottom = landmarks[self.RIGHT_EYE_BOTTOM]

        left_eye_height = abs(left_bottom.y - left_top.y)
        right_eye_height = abs(right_bottom.y - right_top.y)

        left_v_ratio = (left_iris.y - left_top.y) / left_eye_height if left_eye_height > 0 else 0.5
        right_v_ratio = (right_iris.y - right_top.y) / right_eye_height if right_eye_height > 0 else 0.5
        v_ratio = (left_v_ratio + right_v_ratio) / 2

        # Determine direction
        if h_ratio < 0.35:
            h_dir = "LEFT"
        elif h_ratio > 0.65:
            h_dir = "RIGHT"
        else:
            h_dir = "CENTER"

        if v_ratio < 0.35:
            v_dir = "UP"
        elif v_ratio > 0.65:
            v_dir = "DOWN"
        else:
            v_dir = "CENTER"

        if h_dir == "CENTER" and v_dir == "CENTER":
            direction = "CENTER"
        elif v_dir != "CENTER":
            direction = v_dir
        else:
            direction = h_dir

        is_looking_at_screen = 0.3 <= h_ratio <= 0.7 and 0.3 <= v_ratio <= 0.7

        return direction, h_ratio, v_ratio, is_looking_at_screen

    def draw_gaze_indicator(self, frame, h_ratio, v_ratio):
        """Draw gaze indicator on frame"""
        h, w = frame.shape[:2]

        # Draw indicator box
        box_size = 150
        box_x = w - box_size - 20
        box_y = 20

        cv2.rectangle(frame, (box_x, box_y), (box_x + box_size, box_y + box_size), (100, 100, 100), -1)
        cv2.rectangle(frame, (box_x, box_y), (box_x + box_size, box_y + box_size), (255, 255, 255), 2)

        # Draw gaze point
        gaze_x = int(box_x + h_ratio * box_size)
        gaze_y = int(box_y + v_ratio * box_size)
        cv2.circle(frame, (gaze_x, gaze_y), 8, (0, 255, 0), -1)
        cv2.circle(frame, (gaze_x, gaze_y), 8, (255, 255, 255), 2)

        # Draw center marker
        center_x = box_x + box_size // 2
        center_y = box_y + box_size // 2
        cv2.line(frame, (center_x - 10, center_y), (center_x + 10, center_y), (200, 200, 200), 1)
        cv2.line(frame, (center_x, center_y - 10), (center_x, center_y + 10), (200, 200, 200), 1)

        return frame


def main():
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    mp_face_mesh = mp.solutions.face_mesh

    tracker = GazeTracker()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    with tracker.face_mesh:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            # Flip for selfie view
            frame = cv2.flip(frame, 1)

            # Process
            frame.flags.writeable = False
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = tracker.face_mesh.process(rgb_frame)

            frame.flags.writeable = True

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                # Draw iris landmarks
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=results.multi_face_landmarks[0],
                    connections=mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                )

                # Get gaze direction
                direction, h_ratio, v_ratio, is_looking = tracker.get_gaze_direction(landmarks)

                # Draw gaze indicator
                frame = tracker.draw_gaze_indicator(frame, h_ratio, v_ratio)

                # Display info
                color = (0, 255, 0) if is_looking else (0, 0, 255)
                cv2.putText(frame, f"Gaze: {direction}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"H: {h_ratio:.2f} V: {v_ratio:.2f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                status = "Looking at Screen" if is_looking else "Not Looking"
                cv2.putText(frame, status, (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.putText(frame, "Press ESC to exit", (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Gaze Tracking', frame)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
