#import "@preview/lovelace:0.3.1": *
#set text(lang: "en", region: "US", font: "New Computer Modern Math", hyphenate: false, size: 10pt)
#set page(numbering: "1", columns: 2)
#set par(justify: true, spacing: 2em, leading: 0.5em)

#show figure.caption: set text(fill: rgb(100, 100, 100))

#let placeholder(content) = text(fill: red)[#content]

#set document(
  title: [Optimal Parameters in SPARQ-SGD],
  author: "Roman Bureacov"
)

#title()

Roman Bureacov

UW-Tacoma

TCSS 558

Fall Quarter 2026

= Introduction

The classical way of performing machine learning on a neural network is by training the neural network on the entire data set. This can be problematic due to having to take the time to train over the entire data set, where the datasets can be very large, which can directly resulting in very large running times. Although such training would result in potentially more converging neural networks, the issue is time: what good is an algorithm if it is inefficient? Over time this problem was alleviated by Stochastic Gradient Descent (SGD) where on every iteration one single sample is taken and trained on. Later, the mini-batch algorithm was proposed to allow for better coverage of the sample space and reduce noise when descending---where it's just like SGD except you take a batch of samples from the sample space rather than only one sample. Today mini-batch is what is usually referred to when referencing SGD. @sgdexplained

Eventually, CHOCO-SGD was developed, which offered compressed updates. The new algorithm proposed is SPARQ-SGD, which offers the ability to not only send compressed updates, but also send them on an event trigger. This advantage is that of not only sending compressed updates, but also only when it is necessary (on event). @sparqsgd

// TODO: "explain what you are doing and how it relates to existing work"

== Gradient Descent and its Flavors

One attempt to increase the speed of testing is to distribute the learning, so that multiple computer systems may work in parallel to train the neural network. 

Distributed learning, however, still has the issue to train the neural network using the entire dataset: you have to run the entire dataset through the network to get the new weight adjustments, and then you adjust the weights accordingly per iteration.

One can do one better to prevent themselves from spending a lot of time computing weight adjustments. One variant is SGD; SGD is faster, because you don't need to run through the entire dataset, but it has the potential problem of being more noisy (where some samples are less representative of the entire data set than others), and also it relies on chance to find a good representative example in the dataset, so what is relied upon today is mini-batch stochastic gradient descent. @sgdexplained
training the network.

== Proposed Algorithm

The algorithm proposed by the SPARQ-SGD paper in question is one in regards to distributed learning. Traditionally, distributed learning relied on optimizations based on one of two broad classes: sending data that has been compressed or reducing frequency of communicated updates. The proposed algorithm, rather, sends compressed updates on an event trigger: when, after some number of iterations, should a significant amount of change in the local weights since the last communication event occur, a consensus step is taken to combine weights of nodes and their neighbors. @sparqsgd

The algorithm is dubbed by the authors SPARQ-SGD (SParsified Action Regulated Quantized--Stochastic Gradient Descent); it is restated and described in appendix A.

#figure(image("img/runtime_graph.png"), caption: [The running time plotted over iterations and sample sizes])<experiment0_data>

The runtime to train a neural network increases linearly as we attempt to increase the number of iterations and the number of samples per SGD iteration. Notice that @experiment0_data has an exponentially increasing axis and yet the output runtime is exponentially increasing

In an ideal world we would train the neural network such that we have a high number of iterations and use the entire of our training space per training iteration, but---as @experiment0_data suggests---runtime does not do us any favors here: increasing the number of iterations and/or increasing the number of samples leads to a mostly linear increase in running time. 

The paper's authors have already gone in great detail proving the algorithm works and how it is better than modern algorithms like CHOCO-SGD, which performs compressed communication of weights. The goal of this paper is going to be to perform some testing to explore if there are optimal values for the trigger condition $c_t$, which is responsible for deciding if it is necessary to send compressed data and combine weights from neighboring nodes in the network.

= Experimentation

The training is done on a generic, simple neural network implemented with numpy. The training data used is the MNIST numbers, the 28x28 images classified to be some handwritten digit from 0 and 9 @keras_mnist. Details on how the algorithm is implemented is described in appendix A.

The authors already performed experiments on comparing SPARQ-SGD to CHOCO-SGD and classical SGD, including testing the effects of band-limited links between nodes @sparqsgd.

The purpose of this paper will be to test the effects of the how often communication is done and other parameters to find the estimated optimal parameters for a real distributed setup. All testing is done on a i7-6700T system with up to 8GB of RAM.

The algorithm was implemented in python and designed around running on the CPU. It relies on running multiple processes simultaneously on different cores and sending parameters to each other by means of messages. Because this is not a distributed setting, given multiple processes running in place of multiple distributed systems, download and upload speeds are simulated for processes when they send something to mailboxes for other processes to work through. If a process has nothing to send, it sends a message with an empty payload as a heartbeat during consensus to indicate it has nothing new to provide. @sparqsgd-impl

The first experiment will be the testing the effects of changing the triggering condition $c_t$ and the number of samples used per iteration. The second experiment will be adjusting the triggering condition $c_t$ and the number of iterations done. The parameters kept constant were the number of workers (10), iterations (128, where applicable), iterations before testing the trigger condition (32), learning rate $mu$ (0.1), sample size (128, where applicable), consensus $gamma$ (0.5), and the hidden layers of the network ($[784, 128, 64, 10]$).

== Experiment 1

Experiment 1 is a result of changing the triggering condition $c_t$ and the number of iterations.

#figure(image("img/SPARQ_SGD_Runtime_trigger_iterations.png"), caption: [The running time plotted over triggering factor and iterations]) <experiment1_data_runtime>

#figure(image("img/SPARQ_SGD_accuracy_trigger_iterations.png"), caption: [The accuracy plotted over triggering factor and iterations]) <experiment1_data_accuracy>

=== Results

The curious part about these results is that while it is apparent that the number of iterations is linearly related to running time, the triggering condition does not appear to affect the accuracy in any meaningful way. This may also be due to using very large jumps between values in the triggering condition, which could make it degrade the algorithm into making each process perform individual learning rather than combining weights after a set number of iterations.

== Experiment 2

Experiment 2 is a result of changing the triggering factor $c_t$ and the sample size.

#figure(image("img/SPARQ_SGD_Runtime_trigger_sample_size.png"), caption: [The running time plotted over triggering factor and sample size]) <experiment2_data_runtime>

#figure(image("img/SPARQ_SGD_Accuracy_trigger_sample_size.png"), caption: [The accuracy plotted over triggering factor and sample size]) <experiment2_data_accuracy>

=== Results

The running time is obviously a factor in the running time, and the changing of the triggering condition does not influence the running time much if at all. The actual accuracy piques curiosity: there is no real consistency for combination of triggering condition and sample size to lead to a higher accuracy (and therefore convergence). Although the data is noisy, it appears that perhaps in @experiment2_data_accuracy having a lower triggering condition may improve convergence. This may be due to the fact that it makes consensus more frequent, thereby making necessary weight averaging across processes more common. Interestingly, this more frequent communication comes at very little cost in runtime (this could be due to a the triggering condition being checked after a sufficiently enough iterations).

== Conclusion

The results here show us that there is more to be studied about the triggering condition $c_t$. There is more nuance to it that anticipated. Although decreasing it might appear to reveal a higher convergence, the data is too noisy to make concrete conclusions. Changes in the triggering condition did not reveal any appreciable change in runtime, but could have revealed a hint towards its possible contribution to convergence.

The next steps is to perform testing with more fine experiment parameters, ideally making more fine adjustments to the triggering condition $c_t$, as it may reveal if communicating neural network parameters more often is better. Additionally, it is mentioned that SPARQ-SGD can vary the triggering condition $c_t$ given that it is $o(t)$ where $t$ is the iteration number @sparqsgd. Further tests should attempt static and dynamic triggering conditions, where perhaps in the beginning it is more useful to communicate often and later communicate less frequently. Finally, testing of the consensus parameter $gamma$ alongside the trigger condition may yield additional insights, as well as with the indices for which the triggering condition is checked $cal(I)_T$.

#pagebreak()

#set page(columns: 1)
= Appendix

== A: SPARQ-SGD Algorithm and its Implementation

This algorithm and its description is taken directly from the paper @sparqsgd.

#figure(
  pseudocode-list(
    title: "SPARQ-SGD: SParsified Action Regulated Quantized SGD",
    booktabs: true
  )[
    + Initial values $bold(upright(x))_i^((0)) in RR^d$ on each node $i in [n]$,
      
      consensus stepsize $gamma$, 
      
      SGD stepsizes ${eta_t}_(t >= 0)$, 
      
      threshold sequence ${c_t}_(t >= 0)$,
  
      compression operator $cal(C)$ having parameter $omega$,
  
      communication graph $G = ([n], E)$ and a mixing matrix {W},
  
      set of synchronization indices $cal(I)_T$,
  
      initialize $hat(bold(upright(x)))_i^((0)):=bold(0)$ for all $i in [n]$
  
      *for* $t=0$ *to* $T-1$ in parallel for all workers $i in [n]$ *do*
      + Sample $xi_i^((t))$, stochastic gradient
      + $bold(upright(g))_i^((t)) := gradient F_i (bold(upright(x))_i^((t)), xi_i^((t)))$
      + $bold(upright(y))_i^((t + 1)) := bold(upright(x))_i^((t)) - eta_t bold(upright(g))_i^((t))$
      + *if* $(t + 1) in cal(I)_T$ *then*
        + *if* $norm(bold(upright(y))_i^((t+1))-hat(bold(upright(x)))_i^((t)))_2^2 > c_t eta_t^2$ *then*
          + Set $bold(upright(q))_i^((t)) := cal(C) (bold(upright(y))_i^((t+1))-hat(bold(upright(x)))_i^((t)))$
        + *else*
          + Set $bold(upright(q))_i^((t)) := bold(0)$
        + *end if*
  
        + *for* neighbors $j in cal(N)_i union {i}$ *do*
            + Send $bold(upright(q))_i^((t))$ and receive $bold(upright(q))_j^((t))$
            + $hat(bold(upright(x)))_j^((t+1)) := bold(upright(q))_j^((t)) + hat(bold(upright(x)))_j^((t))$
        + *end for*
        + $bold(upright(x))_i^((t+1)) := bold(upright(y))_i^((t+1))
          + gamma sum_(j in cal(N)_i) w_(i j)
          (hat(bold(upright(x)))_j^((t+1)) - hat(bold(upright(x)))_i^((t+1)))$
      + *else*
        + $hat(bold(upright(x)))_i^((t+1)) := hat(bold(upright(x)))_i^((t))$ and
          $bold(upright(x))_i^((t+1)) := bold(upright(y))_i^((t+1))$
      + *end if*
    + *end for*
  ],
  kind: "algorithm",
  supplement: [Algorithm],
) <alg-sparq-sgd>

#set page(columns:2)

Some notes on this algorithm:

- Compression operator $cal(C)$ is (possibly randomized) function over $RR^d arrow RR^d$ only if there exists a constant $omega in (0, 1]$ such that for every $bold(upright(x)) in RR^d$:

  $
  EE_cal(C) [norm(
  bold(upright(x)) 
  - cal(C) (bold(upright(x))))^2_2]
  <=
  (1 - omega) norm(bold(upright(x)))^2_2
  $

- $cal(I)_T = {I_((1)), I_((2)), ..., I_((k)), ...}$ is a set of indices at which workers will decide to check the triggering condition. All workers share the same $cal(I)_T$.

- $c_t$ is the triggering threshold, and is permitted to vary with $t$ given that $c_t$ is $o(t)$.

- The consensus stepsize $gamma$ is essentially the "learning rate" of the distributed network, it influences how much the individual nodes accept the change in parameters.

- $w_(i j)$ is the weight the link between nodes $i$ and $j$ (there exists a $RR^(n times n)$ symmetric matrix $W$ that describes the weights of links between nodes)

The algorithm first finds the gradient descent and updates the local parameters, then it proceeds to check if it should send anything. When it's time to communicate to neighbors: if the change in local parameters exceeds the threshold, then send the compressed change to all neighbors. Finally, perform the consensus step (line 15), to combine the remote parameters of neighbors to the local parameters.

=== Algorithm Implementation

The implementation of this algorithm @sparqsgd-impl sends data between processes. SPARQ-SQD is implemented entirely in Python, and it should be noted that the implementation does not perform a full distributed systems application, rather it performs on a single machine and it simulates sending data by simulating upload and download speeds. It still sends data when there are no new parameters to send, primarily as a means of a heartbeat to tell neighbors that the node has no new information. Given that the heartbeat sends almost no information, it is assumed to be a negligible payload and is not subject to simulated upload and download speeds.

The algorithm is designed to run on CPU rather than GPU. This is obviously a discrepancy between what is done on modern machine learning scenarios. This was a result of limited resources. Further research should attempt to replicate these result using a proper implementation running on the GPU instead of the CPU.

#bibliography("biblio.bib", full:true)