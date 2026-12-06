import cv2
GRAY_BALL = False
ball_image = cv2.imread("images/ball.jpg")
# imread reads the image from the specified file path and stores it in the variable ball_image.

# shape returns the dimensions of the image as a tuple (height, width, channels). The height and width are in pixels, and channels represent the number of color channels (3 for RGB images).
if ball_image is None:
    print("Image could not be loaded.")
    
else:
    print(type(ball_image))
    print(ball_image.shape)
    print("Image loaded successfully.")
    cv2.imshow("Ball Image", ball_image)
    # imshow displays the image in a window with the title "Ball Image". The window will remain open until a key is pressed.
    cv2.waitKey(0)
    #.waitKey(0) waits for a key press before continuing. 0 means it will wait indefinitely.
    cv2.destroyAllWindows()
    # destroyAllWindows() closes all the windows that were opened by imshow.

ball_image_2 = cv2.imread("images/ball.jpg", 0)
cv2.imshow("Ball Image Grayscale", ball_image_2)
cv2.waitKey(0)
cv2.destroyAllWindows()
print(ball_image_2.shape)

ball_image_3 = cv2.imread("images/ball.jpg", -1)
cv2.imshow("Ball Image Unchanged", ball_image_3)
cv2.waitKey(0)
cv2.destroyAllWindows()

if GRAY_BALL:
    ball_image_2 = cv2.imwrite("images/ball_gray.jpg", ball_image_2)



MODE = {"color": cv2.IMREAD_COLOR,
         "gray": cv2.IMREAD_GRAYSCALE,
         "unchanged": cv2.IMREAD_UNCHANGED}

which_color = input("Enter the color mode (color, gray, unchanged): ")

def color_mode_image(which_color):
    if which_color in MODE:
        image = cv2.imread("images/ball.jpg", MODE[which_color])
        cv2.imshow(f"Ball Image {which_color.capitalize()}", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Invalid color mode. Please choose from 'color', 'gray', or 'unchanged'.")

color_mode_image(which_color)

print(ball_image.size)