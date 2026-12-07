import cv2
import numpy as np
SAVE = False
SAVE_WITH_IMWRITE = False
SHOW_ME = False
CAR_1 = False
CAR_2 = False
CAR_3 = False
CAR_4 = False
CAR_AND_BALL = False
CAR_5 = False
image = cv2.imread("images/ball.jpg")
if SHOW_ME:
    cv2.imshow("Topun resmi", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if SAVE:
    cv2.imwrite("images/ball_copy.jpg", image)

if SAVE_WITH_IMWRITE:
    cv2.imwrite("images/ball_red.jpg", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    image2 = cv2.imread("images/ball_red.jpg")
    cv2.imshow("Topun resmi", image2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


car = cv2.imread("images/araba.jpg")
if CAR_1:
    print(f"Car shape: {car.shape}")
    print("\n")
    my_list = np.array([])
    my_list = np.append(my_list, car.shape)
    print(my_list)
    print("\n")
    print(type(car.shape))
    car_shape= car.shape
    print(car_shape[1])
    print("\n")
    x, y, z = car.shape

down_width = 7000
down_height = 400

down_tuple = (down_width, down_height)
resized_car = cv2.resize(car, down_tuple)
print(resized_car.shape)

if CAR_2:
    resized_car = cv2.imread("images/araba_kucuk.jpg")
    cv2.imshow("Kucuk Araba", resized_car)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if CAR_3:
    resized_up = cv2.resize(
    car,
    (down_width * 2, down_height * 2),
    interpolation=cv2.INTER_LANCZOS4
)
    cv2.imshow("Buyuk Araba", resized_up)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if CAR_4:
    car2 = cv2.imread("images/araba_kucuk.jpg")
    scale_up = 2.0
    resized = cv2.resize(
        car2,
        None,
        fx = scale_up,
        fy = scale_up,
        interpolation=cv2.INTER_LINEAR

    )
    cv2.imshow("Buyuk Araba", resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if CAR_AND_BALL:
    x = 650
    y = 600
    image = cv2.resize(image, (x, y))
    car = cv2.resize(car, (x, y))
    result = np.concatenate((image, car), axis=1)
    cv2.imshow("Top ve Araba", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
if CAR_5:
    
    image = cv2.imread("images/araba.jpg")

    height, width = image.shape[:2]

    max_width = 300
    max_height = 300

    scale = min(max_width / width, max_height / height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
    car,
    (new_width, new_height)
)
    cv2.imshow("Resized Car", resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if car is None:
    raise ValueError("Image could not be loaded")

h, w = car.shape[:2]

target_width = 640
target_height = 640

scale = min(target_width / w, target_height / h)
new_width = int(w * scale)
new_height = int(h * scale)

resized_car = cv2.resize(car, (new_width, new_height))

output = np.full((640, 640, 3), (220,0,0), dtype=np.uint8)

offset_x = (target_width - new_width) // 2
offset_y = (target_height - new_height) // 2

output[offset_y:offset_y + new_height, offset_x:offset_x + new_width] = resized_car

cv2.imshow("Output", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
    