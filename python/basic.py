import worker
import trainer
import give_me_data

def run(n: int, iterations: int = 1):
	"""Runs a basic test of the entire system

	Args:
		n: the number of nodes the system should have
		iterations: the number of iterations to perform
	"""
	print("Importing data...")
	x_train, y_train, x_test, y_test = give_me_data.make_data()

	print("Setting up workers...") 
	worker.setup_trainers(n)
	print("Workers set up")

	print(f"Telling workers to train for {iterations} iterations")
	worker.run_trainers(iterations, x_train, y_train)

	print("Asking workers to join...")
	nn = worker.join_trainers()

	print("Neural Network completed")
	acc = give_me_data.accuracy(nn, x_test, y_test)

	print(f"Resulting neural network accuracy: {acc*100:.2f}%")
	
