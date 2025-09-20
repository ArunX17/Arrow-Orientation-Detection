import cv2 as cv
import numpy as np
import math

def calculate_angle(p1, p2, p3):
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2)

    if mag1 == 0 or mag2 == 0:
        return 0  

    cos_theta = dot / (mag1 * mag2)
    cos_theta = max(-1, min(1, cos_theta))
    angle = math.degrees(math.acos(cos_theta))
    return angle


img = cv.imread('arrow.jpg')
cv.imshow('Original_img',img)

blank = np.zeros((img.shape[0],img.shape[1],3),dtype='uint8')

gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
cv.imshow('Gray',gray)

canny_edge = cv.Canny(gray,125,175)
cv.imshow('Edge',canny_edge)

contours, hierarchies = cv.findContours(canny_edge,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
contour_drwan=cv.drawContours(blank,contours,-1,(0,0,255),1)
cv.imshow('contours drwan',contour_drwan)
cnt = contours[0]  
peri = cv.arcLength(cnt, True)
approx = cv.approxPolyDP(cnt, 0.04 * peri, True)
# print(approx)

M=cv.moments(cnt)
if M['m00'] != 0:
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
else:
    cx, cy = 0, 0 

centroid = (cx,cy)
# print(centroid)
cv.circle(img, (cx, cy), 5, (255, 0, 0), -1)
cv.imshow("Centroid", img)

points = [pt[0] for pt in approx]  
angles =[]
n = len(points)
img_labelled = img.copy()


for i in range(n):
    pt1 = points[i-1]         
    pt2 = points[i]           
    pt3 = points[(i+1) % n]   
    ang = calculate_angle(pt1, pt2, pt3)
    angles.append(ang)
    cv.circle(img_labelled, tuple(pt2), 5, (0, 255, 0), -1)
    cv.putText(img_labelled, f"P{i}", (pt2[0]+5, pt2[1]-5), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    # print(f"Angle at P{i}: {ang:.2f}°")

min_angle = min(angles)
min_index = angles.index(min_angle)
tip_point = points[min_index]
cv.imshow('Tip and Centroid',img_labelled)
# print(tip_point)

x = tip_point[0] - centroid[0]
y = tip_point[1] - centroid[1]

if abs(x) > abs(y):
    if x > 0:
        print("Arrow is facing towards Right")
    else:
        print("Arrow is facing towards Left")
else:
    if y > 0:
        print("Arrow is facing towards Down")
    else:
        print("Arrow is facing towards Up")

cv.waitKey(0)