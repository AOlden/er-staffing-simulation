# er-staffing-simulation

## Abstract
Every emergency room runs on a queue, and small changes in staffing can make waits much longer or shorter. A baseline 
metric for staffing decisions would be expected demand, or the historical median/average number of patients at a given 
time. How can departments improve those forecasts? One good option is statistical simulations. 

This project illustrates the development of a discrete-event simulation of an ER in Python with SimPy. It includes 
calibration with simulation-based inference and comparison of staffing schedules across the full range of plausible 
outcomes.

This example is a demonstration of method, not a clinical tool. It draws on public national survey data and synthetic 
patient records, so no real hospital's data is involved. The techniques apply to any system that can be simulated, from 
logistics to manufacturing to infrastructure. 
