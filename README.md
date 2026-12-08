# er-staffing-simulation

## Abstract
Every emergency department runs on a queue, and small changes in staffing can make waits much longer or shorter. Yet 
staffing decisions are often made from single averages that hide how uncertain those waits really are. This talk shows 
how to build a discrete-event simulation of an emergency department in Python with SimPy, calibrate it with 
simulation-based inference, and compare staffing schedules across the full range of plausible outcomes.

The example is a demonstration of method, not a clinical tool. It draws on public national survey data and synthetic 
patient records, so no real hospital's data is involved. The techniques apply to any system that can be simulated, from 
logistics to manufacturing to infrastructure.

The best schedule on average isn't always the best once we consider uncertainty. This repo's workflow shows how to test
a simulator well enough to trust it. 