"""
This file describes the worker, which has a copy of the neural network is runs
and trains.

Initiate the distributed learning process by calling `setup_trainers(...)`.

Then once all the trainers are ready, start the training process by
calling `run_trainers(...)`

The distributed learning can be joined by calling `join_trainers(...)`,
which returns a neural network with the average weights of all of the
individual trainers.

@author Roman Bureacov
@version 2026-12-18
"""

from trainer import NeuralNetwork
from multiprocessing import Process, Queue
from multiprocessing.shared_memory import SharedMemory
from dataclasses import dataclass
from enum import Enum, auto
import time
from numpy.typing import NDArray
from typing import Any
import numpy as np
from typing import TypedDict
from collections.abc import Callable

class MessageType(Enum):
    TRAIN = auto()
    """Instructs to start training"""
    CONSENSUS = auto()
    """Instructs to perform the consensus step"""
    PARAMETERS = auto()
    """Instructs workers to send their neural networks"""
    OK = auto()
    """An OK response"""
    STOP = auto()
    """Instructs to stop running"""
    DONE = auto()
    """Informs meta that the worker is done"""

@dataclass
class Message:
    type: MessageType
    sender: int | str
    iteration: int
    payload: Any = None

mailboxes: dict[int | str, Queue[Message]] = {"meta" : Queue()}
"""List of all mailboxes associated with processes,
the 'meta' mailbox is the one that is used to communicate with all
trainers but is not part of any training process.
"""

trainers: list[Process] = []
"""List of all running trainer processes"""

@dataclass
class SharedArray:
    name : str
    shape : tuple[int, ...]
    dtype : np.dtype
    offset : int = 0

class Meta(TypedDict):
    layers: list[int] 
    mu: float
    iterations: int
    shuffle: bool
    sample_size: int
    trigger_after: int
    c_t: float | int
    consensus: float
    download_speed: Callable[[], float | int]
    upload_speed: Callable[[], float | int]

meta: Meta  = {
    "layers" : [784, 128, 64, 10],
    "mu"  : 0.1,
    "iterations"  : 100,
    "shuffle"  : True,
    "sample_size"  : 100,

    # this is relevant to SPARQ-SGD
    "trigger_after"  : 10,
    "c_t" : 0.2,
    "consensus"  : 0.5,

    # this is relevant to the simulation
    "download_speed"  : lambda: 1000 / 8 * 10**6, # in Mbps to bytes/second
    "upload_speed"  : lambda: 400 / 8 * 10**6 # in Mbps to bytes/second
}

def squared_norm(x: NDArray[np.float64]) -> float:
    """Returns the squared norm of the vector x.

    Args:
        x: the vector to take the squared norm of

    Returns:
        The squared norm of the input
    """
    return float(np.sum(x**2))

def compress(x: NDArray[np.float64]) -> NDArray[np.float16]:
    """Compression function over a vector.

    Args:
        x: the vector to compressed

    Returns:
        the compressed vector
    """
    return x.astype(np.float16)

def setup_trainers(
    n: int,
    layers: list[int]
    ) -> list[Process]:
    """Starts the trainers who will end up training in a distributed fashion.

    Args:
        n: the number of trainers to make
        layers: the dimension of the layers in the networks

    Returns:
        the list of process ids this function created
    """
    global mailboxes
    global trainers

    if len(trainers) > 0: raise ValueError("Previous trainers still exist (call `destroy_trainers`?)")

    for i in range(n): mailboxes[i] = Queue() 

    for i in range(n):
        # lazy neighbor definition
        if i > 3:
            neighbors = list({
                (i - 1) % n,
                (i + 1) % n
            } - {i})
        else:
            neighbors = []

        process = Process(
            target=trainer,
             args=(
                 i,
                 neighbors,
                 mailboxes,
                 layers
             )
        )
        process.start()
        trainers.append(process)

    # TODO: set up some relationship matrix?

    return trainers

def run_trainers(
        iterations: int,
        data: SharedArray,
        expected: SharedArray,
        mu: float = 0.1,
        sample_size: int = 64,
        c_t: float = 0.2,
        trigger_after: int  = 10,
        consensus: float = 0.5
    ):
    """Initiates the training regime.

    Args:
        iterations: the maximum number of iterations to run
        data: the dataset to train on
        expected: the expected dataset to use while training
        mu: the learning rate
        sample_size: the number of samples to take per iteration
        c_t: the triggering condition
        trigger_after: the number of iterations to perform before consensus
        consensus: the consensus factor
    """
    global trainers
    global mailboxes

    msg = Message(
        type = MessageType.TRAIN,
        sender = "meta",
        iteration = -1,
        payload = (
            iterations,
            data,
            expected,
            mu,
            sample_size,
            c_t,
            trigger_after,
            consensus
        )
    )
    for i in range(len(trainers)):
        send(i, msg, mailboxes)
         
        
def destroy_trainers(force: bool = False):
    """Destroys the trainers

    Args:
        force: if the trainers should be forcefully stopped (killed)
    """
    global trainers
    global mailboxes
    
    if force:
        for t in trainers: t.kill()
    else:
        msg = Message(
            type = MessageType.STOP,
            sender = "meta",
            iteration = -1
        )
        for t in range(len(trainers)): send(t, msg, mailboxes)
        for t in trainers: t.join()
    trainers.clear()

    meta_mb = mailboxes["meta"]
    mailboxes = {"meta" : meta_mb}

def join_trainers() -> NeuralNetwork:
    """Combines the individual weights found into one neural network.

    Args:
        trainers_list: the list of trainers that did the learning

    Returns:
        A neural network that is a combination of the efforts of
        all learners
    """ 
    global mailboxes
    global trainers

    mb = mailboxes["meta"]

    # first, wait until all trainers are done
    for i in range(len(trainers)):
        msg = mb.get()
        print(f"{msg.type} from trainer {msg.sender}")

    msg = Message(
        type = MessageType.PARAMETERS,
        sender = "meta",
        iteration = -1,
        payload = None
    )
    for i in range(len(trainers)):
        send(i, msg, mailboxes)

    msg = mb.get()
    # print(f"{msg.type} from trainer {msg.sender}")
    nn_join = msg.payload
    n = len(trainers)

    # initiate the averaging
    for i in nn_join.weights:
        nn_join.weights[i] /= n
        nn_join.biases[i] /= n

    for _ in range(n - 1):
        msg = mb.get()
        # print(f"{msg.type} from trainer {msg.sender}")
        nn = msg.payload

        for j in nn.weights:
            nn_join.weights[j] += nn.weights[j] / n
            nn_join.biases[j]  += nn.biases[j] / n

    return nn_join

def trainer(
        i: int,
        neighbors: list[int],
        mailboxes: dict[int | str, Queue[Message]],
        layers: list[int]
    ):
    """Defines a thread that will perform training

    Args:
        i: this trainer's identifier
        neighbors: the list of neighbors to this trainer
        mailboxes: the list of mailboxes to work with
        layers: the dimension of the layers in the network
    """
   
    nn = NeuralNetwork(layers)
    mb = mailboxes[i]
    t = 0
    
    me_estimate: dict[str, dict[int, NDArray]] = { # build my estimates
        "w" : {
            i : np.zeros_like(w)
            for i, w in nn.weights.items()
        },
        "b" : {
            i : np.zeros_like(b)
            for i, b in nn.biases.items()
        }
    }
    # add estimates of my neighbors
    estimates: dict[int, dict[str, dict[int, NDArray]]] = {
        i : {
            "w" : {
                j : np.zeros_like(w)
                for j, w in nn.weights.items()
            },
            "b" : {
                j : np.zeros_like(b)
                for j, b in nn.biases.items()
            }
        }
        for i in neighbors
    }

    def get_consensus_msg(iteration: int) -> Message:
        """Fetch appropriate consensus message.

        unqueues the mailbox until it find the consensus message.
        if no such message is found, it will wait to receive it.

        messages in the queue that are not the consensus message for the iteration
        are put back into the queue when the correct message is found.

        Args:
            iterations: the current iteration number

        Returns:
            a consensus message for the specified iteration
        """
        received = mb.get()
        messages = []

        while (
            received.type != MessageType.CONSENSUS
            or received.iteration != iteration
        ):
            messages.append(received)
            received = mb.get()

        for m in messages:
            send(i, m, mailboxes)

        return received


    while True:
        msg = mb.get()
        
        match msg.type:
            case MessageType.TRAIN:
                (
                    max_iter,
                    x_desc,
                    y_desc,
                    mu,
                    sample_size,
                    c_t,
                    trigger_after,
                    consensus
                ) = msg.payload

                assert type(x_desc) is SharedArray
                assert type(y_desc) is SharedArray
                assert x_desc.name == y_desc.name

                shm = SharedMemory(
                    name = x_desc.name,
                    create = False
                )
                train_data = np.ndarray(
                    shape = x_desc.shape,
                    dtype = x_desc.dtype,
                    buffer = shm.buf,
                    offset = x_desc.offset
                )
                expected = np.ndarray(
                    shape = y_desc.shape,
                    dtype = y_desc.dtype,
                    buffer = shm.buf,
                    offset = y_desc.offset
                )

                train_data.flags.writeable = False
                expected.flags.writeable = False

                # payload should have the number of iterations to perform
                while t + trigger_after <= max_iter:
                    # train for a number of iterations
                    nn.learn(train_data,
                             expected,
                             mu,
                             trigger_after,
                             shuffle=True,
                             sample_size=sample_size
                    )
                    t += trigger_after

                    # now it's time to SPARQ

                    # first find the norm
                    diff_w = {
                        ind: nn.weights[ind] - me_estimate["w"][ind]
                        for ind in nn.weights
                    }
                    diff_b = {
                        ind: nn.biases[ind] - me_estimate["b"][ind]
                        for ind in nn.biases
                    }
                    norm = (
                        sum(squared_norm(w) for w in diff_w.values())
                        + sum(squared_norm(b) for b in diff_b.values())
                    )
                    if norm > c_t * mu**2:
                        q_w_i = {ind : compress(x) for ind, x in diff_w.items()}
                        q_b_i = {ind : compress(x) for ind, x in diff_b.items()}
                        
                        # update my own parameters
                        e_w = me_estimate["w"] 
                        e_b = me_estimate["b"] 
                        for l in e_w: # keys are the same
                            e_w[l] += q_w_i[l]
                            e_b[l] += q_b_i[l]
                    else:
                        # heartbeat message that I've got nothing new
                        q_w_i = None
                        q_b_i = None

                    # transmit to neighbors
                    for n in neighbors:
                        msg =  Message(
                            type = MessageType.CONSENSUS,
                            sender = i,
                            iteration = t,
                            payload = (
                                (q_w_i, q_b_i)
                                if q_w_i is not None
                                else None
                            )
                        )

                        # simulate uploading the message
                        if msg.payload is not None:
                            assert q_w_i is not None
                            assert q_b_i is not None
                            upload_bytes = (
                                sum(x.nbytes for x in q_w_i.values())
                                + sum(x.nbytes for x in q_b_i.values())
                            )
                            time.sleep(
                                upload_bytes
                                / meta["upload_speed"]()
                            )

                        # then send the message
                        send(n, msg, mailboxes)

                    # what did my neighbors tell me?
                    for n in neighbors:
                        msg = get_consensus_msg(t)

                        # update the estimate of the neighbor
                        if msg.payload is not None:
                            q_w_j, q_b_j = msg.payload

                            # simulate downloading the message
                            download_bytes = (
                                sum(x.nbytes for x in q_w_j.values())
                                + sum(x.nbytes for x in q_b_j.values())
                            )
                            time.sleep(
                                download_bytes
                                / meta["download_speed"]()
                            )
                            
                            # update my estimate of what node j has
                            assert type(msg.sender) is int
                            e_w = estimates[msg.sender]["w"] 
                            e_b = estimates[msg.sender]["b"] 
                            for l in e_w: # keys are the same
                                e_w[l] += q_w_j[l]
                                e_b[l] += q_b_j[l]
                    
                    # consensus step
                    est = estimates.values()
                    consensus_w = {
                        w_i : consensus * np.sum([
                            e["w"][w_i] - me_estimate["w"][w_i]
                            for e in est
                        ], axis=0)
                        for w_i in nn.weights
                    }
                    consensus_b = {
                        b_i : consensus * np.sum([
                            e["b"][b_i] - me_estimate["b"][b_i]
                            for e in est
                        ], axis=0)
                        for b_i in nn.biases
                    }

                    for l in nn.weights: # |weights| = |biases|
                        nn.weights[l] += consensus_w[l]
                        nn.biases[l] += consensus_b[l]

                del train_data, expected
                shm.close()

                
                done_msg = Message(
                    type = MessageType.DONE,
                    sender = i,
                    iteration = t
                )
                send("meta", done_msg, mailboxes)


            case MessageType.PARAMETERS:
                # send out what the current parameters are
                resp =  Message(
                    type = MessageType.PARAMETERS,
                    sender = i,
                    iteration = t,
                    payload = nn
                )

                send(msg.sender, resp, mailboxes)


            case MessageType.STOP:
                break
                

def send(
        to: int | str,
        message: Message,
        mailboxes: dict[int | str, Queue[Message]]
    ):
    """Sends a message from the process to a process at the id

    Args:
        from: the process doing the sending
        to: the pid of the process receiving the message
            (with respect to process list)
        message: the message to send
        mailboxes: the mailboxes to operate one
    """
    mailboxes[to].put(message)
