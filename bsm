import cv2
import numpy as np
from ultralytics import YOLO
import serial
import time

arduino = serial.Serial('COM7', 9600)
#camurl = 'http://192.0.0.4:8080/video'
camurl='http://192.168.43.11:8080/video'
cap = cv2.VideoCapture(camurl)

roi = (700,200,600,750)  
model = YOLO('yolov8n.pt')

# Get the dimensions of the frame for window resizing
ret, frame = cap.read()
height, width = frame.shape[:2]

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.rectangle(frame, (roi[0], roi[1]), (roi[0] + roi[2], roi[1] + roi[3]), (0, 255, 0), 2)
    results = model(frame)
    object_in_roi = False
    
    for result in results[0].boxes:
        x1, y1, x2, y2 = result.xyxy[0].cpu().numpy()
        label = model.names[int(result.cls[0].cpu().numpy())]
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
        cv2.putText(frame, str(label), (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        
        if roi[0] < x1 < roi[0] + roi[2] and roi[1] < y1 < roi[1] + roi[3]:
            # Change the color of the rectangle to red if object is within ROI
            cv2.rectangle(frame, (roi[0], roi[1]), (roi[0] + roi[2], roi[1] + roi[3]), (0, 0, 255), 2)
            object_in_roi = True
            break

    if object_in_roi:
        # Send a signal to the Arduino to activate the buzzer
        arduino.write(b'1')  # Sending '1' to Arduino to turn on the buzzer
    else:
        # Send a signal to the Arduino to deactivate the buzzer
        arduino.write(b'0')  # Sending '0' to Arduino to turn off the buzzer

    # Create a named window with the dimensions of the frame
    cv2.namedWindow('Frame', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Frame', width, height)
    
    # Display the frame
    cv2.imshow('Frame', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture and close windows
cap.release()
cv2.destroyAllWindows()
arduino.close()
