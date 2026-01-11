from itertools import count
import numpy as np
import cv2
import time

cap = cv2.VideoCapture(0)

time.sleep(3)
count = 0
background = 0

for i in range(60):
    ret, background = cap.read()

background = np.flip(background, axis=1)

while(cap.isOpened()):
    ret, img = cap.read()
    if not ret:
        break
    count += 1
    img = np.flip(img, axis=1)

    # Convert the image from BGR to HSV color space
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Define the range for detecting red color in HSV
    lower_red = np.array([0, 125, 50])
    upper_red = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv_img, lower_red, upper_red)

    lower_red = np.array([170, 120, 70])
    upper_red = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv_img, lower_red, upper_red)

    red_mask = cv2.bitwise_or(mask1, mask2)

    # Refining the mask by removing noise
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red_mask = cv2.dilate(red_mask, np.ones((3, 3), np.uint8), iterations=1)

    inverse_mask = cv2.bitwise_not(red_mask)

    # Segmenting the red color part and the rest of the image
    res1 = cv2.bitwise_and(background, background, mask=red_mask)
    res2 = cv2.bitwise_and(img, img, mask=inverse_mask)

    final_output = cv2.addWeighted(res1, 1, res2, 1, 0)


    cv2.imshow("Invisibility Cloak", final_output)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


