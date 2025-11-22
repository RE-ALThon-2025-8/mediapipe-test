"""
Object Detection Example using MediaPipe
- Objectron: 3D 객체 감지 (신발, 의자, 컵, 카메라만 지원)
- 제한된 객체 클래스만 지원됨

Note: MediaPipe Objectron은 특정 객체만 지원합니다:
- Shoe (신발)
- Chair (의자)
- Cup (컵)
- Camera (카메라)

범용 Object Detection은 지원하지 않습니다.
범용 객체 감지가 필요하면 YOLO, TensorFlow Object Detection API 등을 사용하세요.
"""

import cv2
import mediapipe as mp


def main():
    mp_drawing = mp.solutions.drawing_utils
    mp_objectron = mp.solutions.objectron

    # Available models: 'Shoe', 'Chair', 'Cup', 'Camera'
    MODEL_NAME = 'Cup'

    print(f"Object Detection for: {MODEL_NAME}")
    print("Available models: Shoe, Chair, Cup, Camera")
    print("MediaPipe Objectron only supports these 4 object types.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    with mp_objectron.Objectron(
        static_image_mode=False,
        max_num_objects=5,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.8,
        model_name=MODEL_NAME
    ) as objectron:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            # Flip for selfie view
            frame = cv2.flip(frame, 1)

            # Process
            frame.flags.writeable = False
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = objectron.process(rgb_frame)

            frame.flags.writeable = True

            # Draw detected objects
            if results.detected_objects:
                for detected_object in results.detected_objects:
                    # Draw 3D bounding box
                    mp_drawing.draw_landmarks(
                        frame,
                        detected_object.landmarks_2d,
                        mp_objectron.BOX_CONNECTIONS
                    )
                    # Draw axis
                    mp_drawing.draw_axis(
                        frame,
                        detected_object.rotation,
                        detected_object.translation
                    )

                num_objects = len(results.detected_objects)
                cv2.putText(frame, f"Detected {MODEL_NAME}s: {num_objects}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, f"No {MODEL_NAME} detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(frame, f"Model: {MODEL_NAME}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "Press ESC to exit", (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Object Detection (Objectron)', frame)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
