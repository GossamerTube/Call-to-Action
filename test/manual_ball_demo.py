from src.ball import Ball
perceived_balls = []

if __name__ == "__main__":
    Radius_list = [10, 20, 30]
    Mass_list = [1, 2, 3]
    Coordinate_list = [(0, 0), (1, 1), (2, 2)]
    Color_list = ["red","green","blue"]

    my_ball_red = Ball(Color_list[0], Radius_list[0], Mass_list[0], Coordinate_list[0][0], Coordinate_list[0][1])
    my_ball_green = Ball(Color_list[1], Radius_list[1], Mass_list[1], Coordinate_list[1][0], Coordinate_list[1][1])
    my_ball_blue  = Ball(Color_list[2], Radius_list[2], Mass_list[2], Coordinate_list[2][0], Coordinate_list[2][1])

    perceived_balls.append(my_ball_red)
    perceived_balls.append(my_ball_green)
    perceived_balls.append(my_ball_blue)

for ball in perceived_balls:
        print(
            f"Color: {ball.color}, Radius: {ball.radius}, "
            f"Mass: {ball.mass}, Coordinates: ({ball.x}, {ball.y})"
        )