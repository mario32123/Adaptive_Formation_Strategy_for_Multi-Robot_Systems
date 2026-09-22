# This program calculates the Mean Squared Error (MSE) for robot trajectories in a swarm simulation.
# It compares ideal and real positions for both X and Y coordinates, reads data from a CSV file,
# computes MSE values, plots the error over time, and displays maximum errors.

import csv
import matplotlib.pyplot as plt

def calcular_mse(vector1, vector2):
    """
    Calculates the Mean Squared Error (MSE) between two vectors of equal length.
    """
    # Verify that the vectors have the same length
    if len(vector1) != len(vector2):
        raise ValueError("The vectors must have the same length")

    # Calculate the MSE
    mse = sum((a - b) ** 2 for a, b in zip(vector1, vector2)) / len(vector1)
    return mse

def error(vector_x_ideal, vector_x_real, vector_y_ideal, vector_y_real):
    """
    Plots the absolute error between ideal and real positions for X and Y coordinates,
    and prints the maximum errors for each axis.
    """
    figsi, ax = plt.subplots()
    error_x = []
    error_y = []
    if len(vector_x_ideal) != len(vector_x_real):
        raise ValueError("The vectors must have the same length in X")

    if len(vector_y_ideal) != len(vector_y_real):
        raise ValueError("The vectors must have the same length in Y")

    # Calculate the MSE
    for i in range(len(vector_x_ideal)):
        error_x.append(abs(vector_x_ideal[i] - vector_x_real[i]))
        error_y.append(abs(vector_y_ideal[i] - vector_y_real[i]))

    ax.plot(error_x, label='x(m)', color='green')
    ax.plot(error_y, label='y(m)', color='blue')
    # ax.plot(x_bioinspired, y_bioinspired, label='PP_Bio', color='blue')
    plt.xlabel('samples', fontsize=16)
    plt.ylabel('error', fontsize=16)
    #ax.set_xlim(0, 2)  # Límite fijo para el eje X
    ax.set_ylim(-5, 5)  # Límite fijo para el eje Y
    plt.grid(True)
    plt.legend()
    plt.show()
    print("The greatest error in X is:", max(error_x))
    print("The greatest error in Y is:", max(error_y))

# Initialize empty lists to store the values of each column
robot_x_ideal = []
robot_x_real = []
robot_y_ideal = []
robot_y_real = []

archivo = 'Results_bio_inspired_swarm_robots/results_swarm_robots_with_coppeliasim_path_planning_PSO_selector_controller_PSO_formation_controller_PSO_robot_1_scene_9.csv'

# Read the CSV file
with open(archivo, mode='r') as file:
    csv_reader = csv.reader(file)

    # Ignore the first row (column titles)
    next(csv_reader)

    # Read the values from each row and add them to the corresponding lists
    for row in csv_reader:
        robot_x_ideal.append(float(row[0]))
        robot_x_real.append(float(row[1]))
        robot_y_ideal.append(float(row[2]))
        robot_y_real.append(float(row[3]))


mse_robot_x = calcular_mse(robot_x_ideal, robot_x_real)
mse_robot_y = calcular_mse(robot_y_ideal, robot_y_real)
error(robot_x_ideal, robot_x_real, robot_y_ideal, robot_y_real)

print("The MSE of the Follower between the two X vectors is:", mse_robot_x)
print("The MSE of the Follower between the two Y vectors is:", mse_robot_y)
