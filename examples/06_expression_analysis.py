"""
Expression Analysis Example using MediaPipe
- Face Mesh 랜드마크를 활용한 표정 분석
- 입, 눈, 눈썹 위치로 기본 감정 추정

Note: MediaPipe는 감정 인식을 직접 지원하지 않습니다.
이 예제는 얼굴 랜드마크 비율을 사용한 휴리스틱 기반 추정입니다.
정확한 감정 인식이 필요하면 FER (Facial Expression Recognition) 라이브러리나
DeepFace 등의 전용 모델을 사용하세요.
"""

import cv2
import mediapipe as mp
import numpy as np


class ExpressionAnalyzer:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Key landmark indices
        self.UPPER_LIP = 13
        self.LOWER_LIP = 14
        self.LEFT_LIP_CORNER = 61
        self.RIGHT_LIP_CORNER = 291

        self.LEFT_EYE_TOP = 386
        self.LEFT_EYE_BOTTOM = 374
        self.RIGHT_EYE_TOP = 159
        self.RIGHT_EYE_BOTTOM = 145

        self.LEFT_EYEBROW_INNER = 276
        self.LEFT_EYEBROW_OUTER = 285
        self.RIGHT_EYEBROW_INNER = 46
        self.RIGHT_EYEBROW_OUTER = 55

        self.NOSE_TIP = 4
        self.CHIN = 152
        self.FOREHEAD = 10

    def analyze(self, landmarks):
        """Analyze facial expression from landmarks"""
        # Get reference measurements
        nose = landmarks[self.NOSE_TIP]
        chin = landmarks[self.CHIN]
        face_height = abs(chin.y - nose.y)

        if face_height == 0:
            return None

        # Mouth analysis
        upper_lip = landmarks[self.UPPER_LIP]
        lower_lip = landmarks[self.LOWER_LIP]
        left_corner = landmarks[self.LEFT_LIP_CORNER]
        right_corner = landmarks[self.RIGHT_LIP_CORNER]

        mouth_open = abs(lower_lip.y - upper_lip.y) / face_height
        mouth_width = abs(right_corner.x - left_corner.x)

        # Lip corners relative to center (for smile detection)
        mouth_center_y = (upper_lip.y + lower_lip.y) / 2
        left_corner_rise = mouth_center_y - left_corner.y
        right_corner_rise = mouth_center_y - right_corner.y
        smile_ratio = (left_corner_rise + right_corner_rise) / (2 * face_height)

        # Eye analysis
        left_eye_open = abs(landmarks[self.LEFT_EYE_BOTTOM].y - landmarks[self.LEFT_EYE_TOP].y) / face_height
        right_eye_open = abs(landmarks[self.RIGHT_EYE_BOTTOM].y - landmarks[self.RIGHT_EYE_TOP].y) / face_height
        eye_open_avg = (left_eye_open + right_eye_open) / 2

        # Eyebrow analysis
        forehead = landmarks[self.FOREHEAD]
        left_brow_inner = landmarks[self.LEFT_EYEBROW_INNER]
        right_brow_inner = landmarks[self.RIGHT_EYEBROW_INNER]

        brow_raise = ((forehead.y - left_brow_inner.y) + (forehead.y - right_brow_inner.y)) / (2 * face_height)

        # Brow furrow (inner eyebrows close together)
        brow_distance = abs(left_brow_inner.x - right_brow_inner.x)

        # Determine expression
        expression, confidence = self._classify_expression(
            mouth_open, smile_ratio, eye_open_avg, brow_raise, brow_distance
        )

        return {
            'expression': expression,
            'confidence': confidence,
            'mouth_open': mouth_open,
            'smile_ratio': smile_ratio,
            'eye_open': eye_open_avg,
            'brow_raise': brow_raise
        }

    def _classify_expression(self, mouth_open, smile_ratio, eye_open, brow_raise, brow_distance):
        """Classify expression based on facial metrics"""
        scores = {
            'Neutral': 0.5,
            'Happy': 0.0,
            'Surprised': 0.0,
            'Focused': 0.0,
            'Sleepy': 0.0
        }

        # Happy: mouth corners up, eyes slightly closed
        if smile_ratio > 0.01:
            scores['Happy'] = min(1.0, smile_ratio * 30 + 0.3)

        # Surprised: wide eyes, open mouth, raised eyebrows
        if eye_open > 0.035 and mouth_open > 0.1:
            scores['Surprised'] = min(1.0, (eye_open - 0.03) * 20 + mouth_open * 3)

        # Focused: slightly narrowed eyes, neutral mouth
        if eye_open < 0.025 and mouth_open < 0.05:
            scores['Focused'] = min(1.0, 0.7 - eye_open * 15)

        # Sleepy: very closed eyes
        if eye_open < 0.02:
            scores['Sleepy'] = min(1.0, 0.8 - eye_open * 30)

        # Neutral adjustment
        if mouth_open < 0.05 and 0.025 <= eye_open <= 0.035:
            scores['Neutral'] = 0.6

        # Get best match
        expression = max(scores, key=scores.get)
        confidence = scores[expression]

        return expression, confidence


def main():
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    mp_face_mesh = mp.solutions.face_mesh

    analyzer = ExpressionAnalyzer()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    # Colors for different expressions
    expression_colors = {
        'Neutral': (200, 200, 200),
        'Happy': (0, 255, 255),
        'Surprised': (0, 165, 255),
        'Focused': (0, 255, 0),
        'Sleepy': (255, 100, 100)
    }

    with analyzer.face_mesh:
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
            results = analyzer.face_mesh.process(rgb_frame)

            frame.flags.writeable = True

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                landmarks = face_landmarks.landmark

                # Draw face contours
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
                )

                # Analyze expression
                result = analyzer.analyze(landmarks)

                if result:
                    expression = result['expression']
                    confidence = result['confidence']
                    color = expression_colors.get(expression, (255, 255, 255))

                    # Draw expression label with background
                    label = f"{expression} ({confidence:.0%})"
                    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
                    cv2.rectangle(frame, (10, 10), (20 + text_w, 50), (0, 0, 0), -1)
                    cv2.putText(frame, label, (15, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

                    # Draw metrics
                    metrics_y = 80
                    cv2.putText(frame, f"Mouth Open: {result['mouth_open']:.3f}", (10, metrics_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    metrics_y += 25
                    cv2.putText(frame, f"Smile Ratio: {result['smile_ratio']:.3f}", (10, metrics_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    metrics_y += 25
                    cv2.putText(frame, f"Eye Open: {result['eye_open']:.3f}", (10, metrics_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    metrics_y += 25
                    cv2.putText(frame, f"Brow Raise: {result['brow_raise']:.3f}", (10, metrics_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Note about limitations
            cv2.putText(frame, "Note: Heuristic-based (not ML emotion recognition)", (10, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            cv2.putText(frame, "Press ESC to exit", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Expression Analysis', frame)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
