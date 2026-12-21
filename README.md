# TCSS 558 Project

This project is an implementation of a paper's topic and answering some question posed to it.

---

## Dependencies

The following dependencies are required:
  * Python 3.14.10 was used for this project. 
  * Numpy

## How-To?

The demo can be run on a single machine. It simulates having a distributed
system by simulating download speeds when messages are shared across processes
(representing the distributed systems).

This project was tested using the python REPL. To begin, simply run python:

```tty
python
```

Then you can run the experiments by importing `experiment.py`

```tty
import experiment

experiment.experiment0() # performs a basic run with only 1 worker
experiment.experiment1() # distributed run, against c_t and iterations
experiment.experiment2() # distributed run, against c_t and sample size
```

The files used throughout the experiments are provided and documented. The main files of interest are:

* `experiment.py` - the code that handles running experiments on the simulated distributed machine learning
* `trainer.py` - the code for setting up a neural network object in memory
* `worker.py` - the code for simulating distributed machine learning on a neural network
* `give_me_data.py` - a few useful utility functions for experiments
