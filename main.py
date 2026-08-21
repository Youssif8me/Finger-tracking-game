import cv2 as cv
import mediapipe as mp
import random
import time

start_time = time.time()

video = cv.VideoCapture(0)

hands = mp.solutions.hands.Hands(max_num_hands=1)
draw = mp.solutions.drawing_utils

score = 0
size = 130
box_x = random.randint(0, 560)
box_y = random.randint(0, 400)
hit = False
text = "GAME OVER"
font = cv.FONT_HERSHEY_SIMPLEX
scale = 2
thickness = 5

while True:
    ret, frame = video.read()
    frame = cv.flip(frame, 1)
    result = hands.process(
        cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    )
    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        finger = hand.landmark[8]
        x = int(finger.x * frame.shape[1])
        y = int(finger.y * frame.shape[0])
        draw.draw_landmarks(
            frame,
            hand,
            mp.solutions.hands.HAND_CONNECTIONS
        )
        cv.circle(frame, (x, y), 10, (0, 0, 255), -1)
        if box_x < x < box_x + size and box_y < y < box_y + size:
            if not hit:
                score += 1
                box_x = random.randint(0, frame.shape[1] - size)
                box_y = random.randint(0, frame.shape[0] - size)
                hit = False
                size = max(30,size - 10)
    elapsed = time.time() - start_time
    remaining = 15 - int(elapsed)
    if remaining<=0:
        hit = True
        remaining = 0
        (text_w, text_h), _ = cv.getTextSize(text, font, scale, thickness)

        x = (frame.shape[1] - text_w) // 2
        y = (frame.shape[0] + text_h) // 2

        cv.putText(
            frame,
            text,
            (x, y),
            font,
            scale,
            (0, 0, 255),
            thickness
        )
    cv.rectangle(
        frame,
        (box_x, box_y),
        (box_x + size, box_y + size),
        (0,0,0),
        -1
    )
    cv.putText(
        frame,
        f"Score: {score}",
        (20, 50),
        cv.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2
    )
    cv.putText(
        frame,
        f"Time: {remaining}",
        (20, 100),
        cv.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        4
    )

    cv.imshow("Finger Game", frame)
    if cv.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv.destroyAllWindows()
