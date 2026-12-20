import worker
import give_me_data
from multiprocessing import shared_memory
import numpy as np
from collections.abc import Callable
import time

def run(
		n: int = 10,
		iterations: int = 128,
		mu: float = 0.1,
		sample_size: int = 128,
		c_t: float = 0.5,
		trigger_after: int = 32,
		consensus: float = 0.5,
		layers: list[int] | None = None
	):
	"""Runs a basic test of the entire system

	Args:
		n: the number of nodes the system should have
		iterations: the number of iterations to perform
	"""
	print("Importing data...")
	x_train, y_train, x_test, y_test = give_me_data.make_data()

	print("Creating shared memory...")
	# allocate
	shm = shared_memory.SharedMemory(
		create = True,
		size = x_train.nbytes + y_train.nbytes
	)
	shared_x_train = np.ndarray(
		shape = x_train.shape,
		dtype = x_train.dtype,
		buffer = shm.buf,
		offset = 0
	)
	shared_y_train = np.ndarray(
		shape = y_train.shape,
		dtype = y_train.dtype,
		buffer = shm.buf,
		offset = x_train.nbytes
	)
	# copy data over
	shared_x_train[:] = x_train
	shared_y_train[:] = y_train
	del x_train, y_train

	# descriptors to work with
	x_desc = worker.SharedArray(
		name = shm.name,
		shape = shared_x_train.shape,
		dtype = shared_x_train.dtype,
		offset = 0
	)
	y_desc = worker.SharedArray(
		name = shm.name,
		shape = shared_y_train.shape,
		dtype = shared_y_train.dtype,
		offset = shared_x_train.nbytes
	)

	print("Setting up workers...") 
	layers = [784, 128, 64, 10] if layers is None else layers
	worker.setup_trainers(n, layers)
	print("Workers set up")

	print(f"Telling workers to train for {iterations} iterations")

	start = time.perf_counter_ns()

	worker.run_trainers(
        iterations, x_desc, y_desc,
        mu,
        sample_size,
        c_t,
        trigger_after,
        consensus,
    )

	print("Asking workers to join...")
	nn = worker.join_trainers()
	print("Neural Network completed")

	end = time.perf_counter_ns()
	print(f"Training complete, took {(end - start) / 10**6} ms")

	print("Shutting workers down...")
	worker.destroy_trainers(True)
	shm.close()
	shm.unlink()

	print("Testing accuracy...")
	acc = give_me_data.accuracy(nn, x_test, y_test)

	print(f"Resulting neural network accuracy: {acc*100:.2f}%")


# c_t_list = [0] + [2**i/1000 for i in range(10 + 1)] + [2**i for i in range(10 + 1)]
c_t_list = [0] + [2**i for i in range(10, 14 + 1)]

def experiment[T1: (int, float), T2: (int, float)](
		var1_name: str,
		var2_name: str,
		var1: list[T1],
		var2: list[T2],
		f_experiment: Callable[[T1, T2], None]
	):
	"""Performs an experiment on two variables"""

	print("beginning experiment")

	for i in var1:
		print(f"- {var1_name} at {i}")

		for j in var2:
			print(f"-- {var2_name} at {j}")
			f_experiment(i, j)

def experiment0():
	"""Reference experiment"""
	iterations = [60000//2**i for i in range(int(np.log(60000)), -1, -1)]
	sample_sizes = [2**i for i in range(10 + 1)]

	experiment(
		var1_name = "sample_sizes",
		var2_name = "iterations",
		var1 = sample_sizes,
		var2 = iterations,
		f_experiment = lambda iteration, sample_size: run(
			n = 1,
			iterations = iteration,
			sample_size = sample_size,
			c_t = 2**32,
			consensus = 0
		)
	)

def experiment1():
	"""Runs the first experiment: c_t vs iterations vs time/accuracy"""
	iterations = [2**i for i in range(9 + 1)] # 2^0... 2^9

	experiment(
		var1_name = "c_t",
		var2_name = "iterations",
		var1 = c_t_list,
		var2 = iterations,
		f_experiment = lambda c_t, iteration: run(
			iterations = iteration,
			c_t = c_t
		)
	)

def experiment2():
	"""Runs the second experiment: c_t vs sample size vs time/accuracy"""
	sizes = [2**i for i in range(3, 10 + 1)] # 2^3... 2^10

	experiment(
		var1_name = "c_t",
		var2_name = "sizes",
		var1 = c_t_list,
		var2 = sizes,
		f_experiment = lambda c_t, size: run(
			sample_size = size,
			c_t = c_t
		)
	)

def experiment3():
	"""Runs the third experiment: c_t vs consensus vs time/accuracy"""
	consensi = [2**i//2**10 for i in range(10 + 1)]

	experiment(
		var1_name = "c_t",
		var2_name = "consensi",
		var1 = c_t_list,
		var2 = consensi,
		f_experiment = lambda c_t, consensus: run(
			consensus = consensus,
			c_t = c_t
		)
	)
	
	
