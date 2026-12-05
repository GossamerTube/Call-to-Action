from src.ball import Ball

def handle_balls():
    for ball in perceived_balls:
        print(ball.color, ball.radius, ball.mass, ball.x, ball.y)


Radius_list = [10, 20, 30]
Mass_list = [1, 2, 3]
Coordinate_list = [(0, 0), (1, 1), (2, 2)]
Color_list = ["red","green","blue"]

my_ball_red = Ball(Color_list[0], Radius_list[0], Mass_list[0], Coordinate_list[0][0], Coordinate_list[0][1])
my_ball_green = Ball(Color_list[1], Radius_list[1], Mass_list[1], Coordinate_list[1][0], Coordinate_list[1][1])
my_ball_blue  = Ball(Color_list[2], Radius_list[2], Mass_list[2], Coordinate_list[2][0], Coordinate_list[2][1])

perceived_balls = []

perceived_balls.append(my_ball_red)
perceived_balls.append(my_ball_green)
perceived_balls.append(my_ball_blue)


camera_balls = int(input("Enter the number of balls in the camera: "))

for i in range(1, camera_balls + 1):
    color = input(f"Enter the color of ball {i}: ")
    radius = int(input(f"Enter the radius of ball {i}: "))
    mass = int(input(f"Enter the mass of ball {i}: "))
    x = int(input(f"Enter the x-coordinate of ball {i}: "))
    y = int(input(f"Enter the y-coordinate of ball {i}: "))
    
    new_ball = Ball(color, radius, mass, x, y)
    perceived_balls.append(new_ball)
    
handle_balls()



    
    

