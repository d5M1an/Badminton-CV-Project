import cv2 
import numpy as np

image = cv2.imread('badminton.webp')

# 1) convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

#2) apply Gaussian Blur
# the (5, 5) is the kernel size (must be odd numbers)
blur = cv2.GaussianBlur(gray, (3, 3), 0)

# 3) detect edges using Canny
# pixels below 50 are rejected, above 150 are kept as strong edges
edges = cv2.Canny(blur, 50, 150)

# 4) create a Region of Interest
height, width = edges.shape

# define a triangle/polygon covering the bottom part of the screen
deformed = width // 2
polygons = np.array([
    [(50, height-40), (180, 220), (width-180,220), (width-50, height-40)]
])

# create a black mask and fill the polygon area with white (255)
mask = np.zeros_like(edges)
cv2.fillPoly(mask, polygons, 255)

# apply the mask to our edge image
masked_edges = cv2.bitwise_and(edges, mask)
# show shape for reference
#cv2.imshow("The ROI Mask (Cookie Cutter)", mask)

# 5) detect lines using HoughLinesP (Probabilistic Hough Transform)
lines = cv2.HoughLinesP(
    masked_edges, 
    rho=1,              # Distance resolution in pixels
    theta=np.pi/180,    # Angle resolution in radians (1 degree)
    threshold=100,      # Minimum number of intersections to detect a line
    minLineLength=20,   # Minimum length of a line in pixels
    maxLineGap=10        # Max gap between pixels to still connect them
)

# 6) draw lines on a blank image
line_image = np.zeros_like(image)

if lines is not None:
    for line in lines:
        print(line)
        x1, y1, x2, y2 = line
        # Draw a green line (0, 255, 0) with a thickness of 5
        cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

# 7) combine the line image with the original image
# 0.8 is the original image weight, 1 is the line image weight
combo_image = cv2.addWeighted(image, 0.8, line_image, 1, 1)
cv2.imwrite("finalrender.jpg", combo_image)
cv2.imshow("Final Lane Detection", combo_image)


cv2.imshow("ROIsult", mask)
cv2.imshow("Result", line_image)
cv2.waitKey(0)
cv2.destroyAllWindows()