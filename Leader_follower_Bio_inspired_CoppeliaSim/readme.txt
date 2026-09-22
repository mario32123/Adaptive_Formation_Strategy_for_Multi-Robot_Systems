The folder consists of three main programs: main_coppeliasim, main_simulator, and MSE_Robot.

main_simulator is used to execute the swarm methodology using only point-based representations.
main_coppeliasim is the main program used to run the swarm with the different scenarios in CoppeliaSim. It is important to first start the CoppeliaSim simulator and then run the Python program.
MSE_Robot is used to compute the errors of each robot in the swarm. This program calculates the Mean Squared Error (MSE) along the X and Y axes, as well as the maximum error for each axis.