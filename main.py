"""
Attention Tracking System using MediaPipe
- Pose estimation
- Hand tracking
- Gaze tracking (via iris landmarks)
- Face detection
- Expression analysis (via face mesh landmarks)
"""

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List


@dataclass
class GazeInfo:
    """Gaze direction information"""
    direction: str  # "center", "left", "right", "up", "down"
    horizontal_ratio: float
    vertical_ratio: float
    is_looking_at_screen: bool


@dataclass
class ExpressionInfo:
    """Facial expression information"""
    expression: str  # "neutral", "happy", "surprised", "focused"
    mouth_open_ratio: float
    eye_open_ratio: float
    eyebrow_raise_ratio: float


class AttentionTracker:
    """Unified attention tracking using MediaPipe"""

    def __init__(self):
        # MediaPipe solutions
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Face Mesh (includes iris for gaze tracking)
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,  # Enable iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            model_complexity=0,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Landmark indices for analysis
        # Left eye landmarks
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.LEFT_IRIS = [474, 475, 476, 477]
        # Right eye landmarks
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_IRIS = [469, 470, 471, 472]
        # Mouth landmarks
        self.UPPER_LIP = 13
        self.LOWER_LIP = 14
        # Eyebrow landmarks
        self.LEFT_EYEBROW = [276, 283, 282, 295, 285]
        self.RIGHT_EYEBROW = [46, 53, 52, 65, 55]

    def process_frame(self, frame: np.ndarray) -> dict:
        """Process a single frame and return all tracking results"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        results = {
            'face_mesh': None,
            'hands': None,
            'pose': None,
            'gaze': None,
            'expression': None,
            'attention_score': 0.0
        }

        # Process face mesh (includes face detection and iris)
        results['face_mesh'] = self.face_mesh.process(rgb_frame)

        # Process hands
        results['hands'] = self.hands.process(rgb_frame)

        # Process pose
        results['pose'] = self.pose.process(rgb_frame)

        # Analyze gaze and expression from face mesh
        if results['face_mesh'].multi_face_landmarks:
            landmarks = results['face_mesh'].multi_face_landmarks[0]
            results['gaze'] = self._analyze_gaze(landmarks, frame.shape)
            results['expression'] = self._analyze_expression(landmarks, frame.shape)

            # Calculate attention score
            results['attention_score'] = self._calculate_attention_score(
                results['gaze'],
                results['expression'],
                results['pose']
            )

        return results

    def _analyze_gaze(self, landmarks, frame_shape: Tuple[int, int, int]) -> GazeInfo:
        """Analyze gaze direction using iris landmarks"""
        h, w = frame_shape[:2]

        # Get eye corner positions
        left_eye_inner = landmarks.landmark[362]
        left_eye_outer = landmarks.landmark[263]
        right_eye_inner = landmarks.landmark[133]
        right_eye_outer = landmarks.landmark[33]

        # Get iris center positions
        left_iris_center = landmarks.landmark[473]  # Left iris center
        right_iris_center = landmarks.landmark[468]  # Right iris center

        # Calculate horizontal position ratio (0 = left, 0.5 = center, 1 = right)
        left_eye_width = abs(left_eye_outer.x - left_eye_inner.x)
        right_eye_width = abs(right_eye_outer.x - right_eye_inner.x)

        # Left eye iris position
        left_iris_pos = (left_iris_center.x - left_eye_inner.x) / left_eye_width if left_eye_width > 0 else 0.5
        # Right eye iris position
        right_iris_pos = (right_iris_center.x - right_eye_inner.x) / right_eye_width if right_eye_width > 0 else 0.5

        horizontal_ratio = (left_iris_pos + right_iris_pos) / 2

        # Calculate vertical position ratio
        left_eye_top = landmarks.landmark[386]
        left_eye_bottom = landmarks.landmark[374]
        right_eye_top = landmarks.landmark[159]
        right_eye_bottom = landmarks.landmark[145]

        left_eye_height = abs(left_eye_bottom.y - left_eye_top.y)
        right_eye_height = abs(right_eye_bottom.y - right_eye_top.y)

        left_vertical = (left_iris_center.y - left_eye_top.y) / left_eye_height if left_eye_height > 0 else 0.5
        right_vertical = (right_iris_center.y - right_eye_top.y) / right_eye_height if right_eye_height > 0 else 0.5

        vertical_ratio = (left_vertical + right_vertical) / 2

        # Determine gaze direction
        if horizontal_ratio < 0.35:
            h_direction = "left"
        elif horizontal_ratio > 0.65:
            h_direction = "right"
        else:
            h_direction = "center"

        if vertical_ratio < 0.35:
            v_direction = "up"
        elif vertical_ratio > 0.65:
            v_direction = "down"
        else:
            v_direction = "center"

        if h_direction == "center" and v_direction == "center":
            direction = "center"
        elif v_direction != "center":
            direction = v_direction
        else:
            direction = h_direction

        # Determine if looking at screen (center region)
        is_looking = 0.3 <= horizontal_ratio <= 0.7 and 0.3 <= vertical_ratio <= 0.7

        return GazeInfo(
            direction=direction,
            horizontal_ratio=horizontal_ratio,
            vertical_ratio=vertical_ratio,
            is_looking_at_screen=is_looking
        )

    def _analyze_expression(self, landmarks, frame_shape: Tuple[int, int, int]) -> ExpressionInfo:
        """Analyze facial expression using face mesh landmarks"""
        h, w = frame_shape[:2]

        # Mouth open ratio
        upper_lip = landmarks.landmark[self.UPPER_LIP]
        lower_lip = landmarks.landmark[self.LOWER_LIP]
        mouth_open = abs(lower_lip.y - upper_lip.y)

        # Normalize by face height
        nose_tip = landmarks.landmark[4]
        chin = landmarks.landmark[152]
        face_height = abs(chin.y - nose_tip.y)
        mouth_open_ratio = mouth_open / face_height if face_height > 0 else 0

        # Eye open ratio (average of both eyes)
        left_eye_top = landmarks.landmark[386]
        left_eye_bottom = landmarks.landmark[374]
        right_eye_top = landmarks.landmark[159]
        right_eye_bottom = landmarks.landmark[145]

        left_eye_open = abs(left_eye_bottom.y - left_eye_top.y)
        right_eye_open = abs(right_eye_bottom.y - right_eye_top.y)
        eye_open_ratio = ((left_eye_open + right_eye_open) / 2) / face_height if face_height > 0 else 0

        # Eyebrow raise ratio
        left_brow = landmarks.landmark[self.LEFT_EYEBROW[2]]
        right_brow = landmarks.landmark[self.RIGHT_EYEBROW[2]]
        forehead = landmarks.landmark[10]

        brow_height = ((left_brow.y + right_brow.y) / 2 - forehead.y)
        eyebrow_raise_ratio = brow_height / face_height if face_height > 0 else 0

        # Determine expression
        if mouth_open_ratio > 0.15:
            if eye_open_ratio > 0.035:
                expression = "surprised"
            else:
                expression = "happy"
        elif eye_open_ratio < 0.02:
            expression = "focused"
        else:
            expression = "neutral"

        return ExpressionInfo(
            expression=expression,
            mouth_open_ratio=mouth_open_ratio,
            eye_open_ratio=eye_open_ratio,
            eyebrow_raise_ratio=eyebrow_raise_ratio
        )

    def _calculate_attention_score(
        self,
        gaze: Optional[GazeInfo],
        expression: Optional[ExpressionInfo],
        pose_results
    ) -> float:
        """Calculate overall attention score (0-100)"""
        score = 0.0

        # Gaze contribution (40%)
        if gaze:
            if gaze.is_looking_at_screen:
                score += 40
            else:
                # Partial score based on how far from center
                h_dist = abs(gaze.horizontal_ratio - 0.5)
                v_dist = abs(gaze.vertical_ratio - 0.5)
                gaze_score = max(0, 40 - (h_dist + v_dist) * 80)
                score += gaze_score

        # Expression contribution (30%)
        if expression:
            if expression.expression in ["focused", "neutral"]:
                score += 30
            elif expression.expression == "surprised":
                score += 20
            else:
                score += 15

        # Pose contribution (30%)
        if pose_results and pose_results.pose_landmarks:
            landmarks = pose_results.pose_landmarks.landmark

            # Check if shoulders are roughly level (good posture)
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]

            shoulder_diff = abs(left_shoulder.y - right_shoulder.y)
            if shoulder_diff < 0.05:
                score += 30
            elif shoulder_diff < 0.1:
                score += 20
            else:
                score += 10

        return min(100, score)

    def draw_results(self, frame: np.ndarray, results: dict) -> np.ndarray:
        """Draw all tracking results on the frame"""
        annotated = frame.copy()
        annotated.flags.writeable = True

        # Draw face mesh with iris
        if results['face_mesh'] and results['face_mesh'].multi_face_landmarks:
            for face_landmarks in results['face_mesh'].multi_face_landmarks:
                # Draw face mesh tessellation
                self.mp_drawing.draw_landmarks(
                    image=annotated,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                # Draw face contours
                self.mp_drawing.draw_landmarks(
                    image=annotated,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
                )
                # Draw iris
                self.mp_drawing.draw_landmarks(
                    image=annotated,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                )

        # Draw hands
        if results['hands'] and results['hands'].multi_hand_landmarks:
            for hand_landmarks in results['hands'].multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )

        # Draw pose
        if results['pose'] and results['pose'].pose_landmarks:
            self.mp_drawing.draw_landmarks(
                annotated,
                results['pose'].pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )

        # Draw info panel
        annotated = self._draw_info_panel(annotated, results)

        return annotated

    def _draw_info_panel(self, frame: np.ndarray, results: dict) -> np.ndarray:
        """Draw information panel with tracking results"""
        h, w = frame.shape[:2]

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 200), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        y_offset = 35
        line_height = 25

        # Title
        cv2.putText(frame, "Attention Tracking", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_offset += line_height + 5

        # Attention Score
        score = results.get('attention_score', 0)
        score_color = (0, 255, 0) if score >= 70 else (0, 255, 255) if score >= 40 else (0, 0, 255)
        cv2.putText(frame, f"Attention Score: {score:.1f}%", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, score_color, 2)
        y_offset += line_height

        # Gaze info
        gaze = results.get('gaze')
        if gaze:
            gaze_color = (0, 255, 0) if gaze.is_looking_at_screen else (0, 0, 255)
            cv2.putText(frame, f"Gaze: {gaze.direction}", (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, gaze_color, 1)
            y_offset += line_height

            looking_text = "Looking at screen" if gaze.is_looking_at_screen else "Not looking"
            cv2.putText(frame, looking_text, (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, gaze_color, 1)
            y_offset += line_height

        # Expression info
        expression = results.get('expression')
        if expression:
            cv2.putText(frame, f"Expression: {expression.expression}", (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += line_height

        # Hands detected
        hands_detected = 0
        if results['hands'] and results['hands'].multi_hand_landmarks:
            hands_detected = len(results['hands'].multi_hand_landmarks)
        cv2.putText(frame, f"Hands: {hands_detected}", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Instructions
        cv2.putText(frame, "Press ESC to exit", (w - 150, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return frame

    def release(self):
        """Release all MediaPipe resources"""
        self.face_mesh.close()
        self.hands.close()
        self.pose.close()


def main():
    """Main function to run attention tracking"""
    print("Starting Attention Tracking System...")
    print("Press ESC to exit")

    # Initialize tracker
    tracker = AttentionTracker()

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame")
                continue

            # Flip for selfie view first, then process
            frame = cv2.flip(frame, 1)

            # Process frame
            results = tracker.process_frame(frame)

            # Draw results
            annotated_frame = tracker.draw_results(frame, results)

            # Display
            cv2.imshow('Attention Tracking', annotated_frame)

            # Exit on ESC
            if cv2.waitKey(5) & 0xFF == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.release()
        print("Attention Tracking System stopped")


if __name__ == "__main__":
    main()
