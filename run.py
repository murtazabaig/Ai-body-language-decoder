
import pickle
from collections import deque
import numpy as np
import pandas as pd

import mediapipe as mp # Import mediapipe
import cv2 # Import opencv


mp_drawing = mp.solutions.drawing_utils  # Drawing utilities
mp_holistic = mp.solutions.holistic  # Holistic model
mp_drawing_styles = mp.solutions.drawing_styles  # Drawing styles



with open('body_language.pkl', 'rb') as f:
    model = pickle.load(f)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # 0 for webcam
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

def _direction_changes(values, min_delta=0.01):
    diffs = []
    for i in range(1, len(values)):
        delta = values[i] - values[i - 1]
        if abs(delta) >= min_delta:
            diffs.append(delta)
    changes = 0
    for i in range(1, len(diffs)):
        if diffs[i] * diffs[i - 1] < 0:
            changes += 1
    return changes

left_wrist_xs = deque(maxlen=8)
right_wrist_xs = deque(maxlen=8)
nose_xs = deque(maxlen=10)
nose_ys = deque(maxlen=10)

# Initiate holistic model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)  # mirror for a more natural webcam view
        h, w = frame.shape[:2]

        # Recolor feed
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False # To improve performance by making image writeable to false as we are not going to edit the image 

        # Make detections
        results = holistic.process(image)

        # Recolor image back to BGR for rendering
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        

        # Drawing face landmarks on the screen
        if results.face_landmarks:
            mp_drawing.draw_landmarks(
                image, results.face_landmarks, 
                mp_holistic.FACEMESH_TESSELATION,
                landmark_drawing_spec=None, 
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

        # Left Hand
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, results.left_hand_landmarks, 
                mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style())
            
#         used this line of code to change the colour of connections in the right hand
#         mp_drawing.DrawingSpec(colour=(0,0,255),thickness=2,circle_radius=2)

        # Right Hand
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, results.right_hand_landmarks, 
                mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2))

        # Pose Detection
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, 
                mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
            
        # Export coordinates
        try:

            #extracting pose landmarks
            pose = results.pose_landmarks.landmark
            pose_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in pose]).flatten())

            #extracting face landmarks
            face = results.face_landmarks.landmark
            face_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in face]).flatten())

            #concatenating both face and pose landmarks
            row = pose_row+face_row

            # #adding class name to the row
            # row.insert(0, class_name)

            # with open('coords.csv', mode='a', newline='') as f:
            #     csv_writer = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
            #     csv_writer.writerow(row)

            #make predictions
            X = pd.DataFrame([row])
            body_language_class = model.predict(X)[0]
            body_language_prob = model.predict_proba(X)[0]
            # print(body_language_class, body_language_prob)

            #grab ear coords
            coords = tuple(np.multiply(
                            np.array(
                                (results.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_EAR].x, 
                                results.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_EAR].y))
                        , [w, h]).astype(int))
            
            label_size = cv2.getTextSize(body_language_class, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            label_x = max(0, min(coords[0], w - label_size[0] - 10))
            label_y = max(30, min(coords[1], h - 10))
            cv2.rectangle(image, (label_x, label_y + 10), (label_x + label_size[0] + 10, label_y - 30), (245, 117, 16), -1)

            cv2.putText(image, body_language_class, (label_x, label_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            

            #get status box
            cv2.rectangle(image, (0,0), (350, 120), (245, 117, 16), -1) #top corner, bottom corner, colour, thickness

            #display class
            cv2.putText(image, 'CLASS'
                        , (95,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(image, body_language_class.split(' ')[0]
                        , (90,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            
            #display probability
            cv2.putText(image, 'PROB'
                        , (15,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(image, str(round(body_language_prob[np.argmax(body_language_prob)],2))
                        , (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            # Simple posture + gesture tracking (rule-based, no extra model)
            posture = "unknown"
            gestures = []
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                left_wrist = lm[mp_holistic.PoseLandmark.LEFT_WRIST]
                right_wrist = lm[mp_holistic.PoseLandmark.RIGHT_WRIST]
                left_shoulder = lm[mp_holistic.PoseLandmark.LEFT_SHOULDER]
                right_shoulder = lm[mp_holistic.PoseLandmark.RIGHT_SHOULDER]
                left_hip = lm[mp_holistic.PoseLandmark.LEFT_HIP]
                right_hip = lm[mp_holistic.PoseLandmark.RIGHT_HIP]
                left_elbow = lm[mp_holistic.PoseLandmark.LEFT_ELBOW]
                right_elbow = lm[mp_holistic.PoseLandmark.RIGHT_ELBOW]
                left_knee = lm[mp_holistic.PoseLandmark.LEFT_KNEE]
                right_knee = lm[mp_holistic.PoseLandmark.RIGHT_KNEE]
                nose = lm[mp_holistic.PoseLandmark.NOSE]

                left_hand_up = left_wrist.y < left_shoulder.y
                right_hand_up = right_wrist.y < right_shoulder.y
                if left_hand_up and right_hand_up:
                    gestures.append("hands up")
                elif left_hand_up:
                    gestures.append("left hand up")
                elif right_hand_up:
                    gestures.append("right hand up")

                shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2
                hip_mid_x = (left_hip.x + right_hip.x) / 2
                lean_offset = shoulder_mid_x - hip_mid_x
                if abs(lean_offset) > 0.08:
                    posture = "lean right" if lean_offset > 0 else "lean left"
                else:
                    posture = "upright"

                # Arms crossed (wrists across torso)
                if left_wrist.x > right_shoulder.x and right_wrist.x < left_shoulder.x:
                    if left_wrist.y > left_shoulder.y and left_wrist.y < left_hip.y:
                        if right_wrist.y > right_shoulder.y and right_wrist.y < right_hip.y:
                            gestures.append("arms crossed")

                # Hands on hips (wrists near hips)
                left_on_hip = abs(left_wrist.x - left_hip.x) < 0.08 and abs(left_wrist.y - left_hip.y) < 0.08
                right_on_hip = abs(right_wrist.x - right_hip.x) < 0.08 and abs(right_wrist.y - right_hip.y) < 0.08
                if left_on_hip and right_on_hip:
                    gestures.append("hands on hips")

                # Clapping (wrists close together)
                wrist_dx = abs(left_wrist.x - right_wrist.x)
                wrist_dy = abs(left_wrist.y - right_wrist.y)
                if wrist_dx < 0.07 and wrist_dy < 0.07 and left_hand_up and right_hand_up:
                    gestures.append("clapping")

                # Waving (side-to-side wrist motion)
                left_wrist_xs.append(left_wrist.x)
                right_wrist_xs.append(right_wrist.x)
                if left_hand_up and len(left_wrist_xs) >= 6:
                    if _direction_changes(list(left_wrist_xs)) >= 2:
                        gestures.append("wave left")
                if right_hand_up and len(right_wrist_xs) >= 6:
                    if _direction_changes(list(right_wrist_xs)) >= 2:
                        gestures.append("wave right")

                # Sitting vs standing (hip-knee vertical gap)
                hip_y = (left_hip.y + right_hip.y) / 2
                knee_y = (left_knee.y + right_knee.y) / 2
                if abs(hip_y - knee_y) < 0.10:
                    gestures.append("sitting")
                else:
                    gestures.append("standing")

                # Head nod / shake (nose motion)
                nose_xs.append(nose.x)
                nose_ys.append(nose.y)
                if len(nose_xs) >= 8:
                    x_range = max(nose_xs) - min(nose_xs)
                    y_range = max(nose_ys) - min(nose_ys)
                    if y_range > 0.04 and x_range < 0.03:
                        gestures.append("head nod")
                    elif x_range > 0.04 and y_range < 0.03:
                        gestures.append("head shake")

                # Pointing (index extended, others curled) via pose wrists + hand landmarks
                def _hand_pointing(hand_lms):
                    if not hand_lms:
                        return None
                    h = hand_lms.landmark
                    index_up = h[8].y < h[6].y
                    middle_down = h[12].y > h[10].y
                    ring_down = h[16].y > h[14].y
                    pinky_down = h[20].y > h[18].y
                    if index_up and middle_down and ring_down and pinky_down:
                        return "right" if h[8].x > h[0].x else "left"
                    return None

                left_point = _hand_pointing(results.left_hand_landmarks)
                right_point = _hand_pointing(results.right_hand_landmarks)
                if left_point:
                    gestures.append(f"pointing {left_point}")
                if right_point:
                    gestures.append(f"pointing {right_point}")

            # Thumbs up / down (hand landmarks)
            def _thumbs_up_down(hand_lms):
                if not hand_lms:
                    return None
                h = hand_lms.landmark
                if h[4].y < h[3].y < h[2].y:
                    return "thumbs up"
                if h[4].y > h[3].y > h[2].y:
                    return "thumbs down"
                return None

            thumbs_left = _thumbs_up_down(results.left_hand_landmarks)
            thumbs_right = _thumbs_up_down(results.right_hand_landmarks)
            if thumbs_left:
                gestures.append(thumbs_left)
            if thumbs_right and thumbs_right not in gestures:
                gestures.append(thumbs_right)

            display_gesture = "none" if not gestures else ", ".join(gestures[:2])

            cv2.putText(image, 'POSTURE'
                        , (220,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(image, posture
                        , (210,40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, 'GESTURE'
                        , (15,70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(image, display_gesture
                        , (10,100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            

        except:
            pass

        cv2.imshow('Raw webcam feed', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
