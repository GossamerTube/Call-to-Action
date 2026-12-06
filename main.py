from src.ball import Ball

def handle_balls():
    for ball in perceived_balls:
        print(f"Color: {ball.color}, Radius: {ball.radius}, Mass: {ball.mass}, Coordinates: ({ball.x}, {ball.y})")


perceived_balls = []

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



    
    

