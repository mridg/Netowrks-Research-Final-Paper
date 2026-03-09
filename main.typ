#import "@preview/charged-ieee:0.1.4": ieee

#set page(numbering: "1")

#show: ieee.with(
  title: [Studying Network Behavior in Large-Scale Distributed AI Training],
  abstract: [
    Modern large scale machine learning training places extreme demands on both
    computation and communication infrastructure, especially as model sizes and
    distributed training scales continue to grow. Understanding the interaction
    between training workloads, communication patterns and datacenter network
    behavior is essential for designing efficient AI systems. However, studying
    these interactions directly on physical clusters is often impractical due to
    cost, scale and limited configurability.

    This work focuses on building the technical foundation required to study
    distributed AI training through simulation based approaches. Over the course of
    the semester, I developed a detailed understanding of machine learning training
    workflows, distributed parallelism strategies, collective communication
    primitives and datacenter network architectures. I then applied this background
    to explore and use SimAI, a full stack simulation framework for modeling
    large-scale AI training workloads and their execution over datacenter networks.

    My work involved learning the structure and responsibilities of SimAI's core
    components, debugging and navigating complex simulation toolchains, and
    supporting ongoing research experiments related to network congestion mitigation
    during distributed training. This allowed for me to understand the prerequisites
    for contributing to long term research on communication aware AI system design
    and provided hands-on experience with the tools and methodologies used to study
    network performance at scale.
  ],
  authors: ((
    name: "Mridulla Ganesh",
    department: [Student],
    organization: [Purdue University],
    location: [West Lafayette, IN],
    email: "ganesh47@purdue.edu",
  ), (
    name: "Frank Qiu",
    department: [Graduate Student],
    organization: [Purdue University],
    location: [West Lafayette, IN],
    email: "qiu270@purdue.edu",
  ), (
    name: "Xiaoqi Chen",
    department: [Research Mentor],
    organization: [Purdue University],
    location: [West Lafayette, IN],
    email: "chen4908@purdue.edu",
  ),),
  index-terms: ("Networks", "Artificial Intelligence", "Systems"),
  bibliography: bibliography("refs.bib", full: true),
  figure-supplement: [Fig.],
)
= Introduction
The rapid growth of machine learning models, particularly deep learning and
large language models, has highly increased the demands placed on computing
systems. Modern training workloads routinely involve billions of parameters and
require thousands of accelerators operating in parallel. While advances in
hardware have enabled this scale, communication between devices has emerged as a
critical performance bottleneck. As a result, network behavior is an important
consideration in the design and optimization of large scale AI training systems.

Distributed training enables machine learning models to scale beyond the limits
of a single device by partitioning computation and data across multiple worker
nodes. However, this parallelism introduces frequent synchronization steps. The
performance of these operations depends heavily on network topology,
communication algorithms and low-level transport mechanisms. Even small
inefficiencies can significantly increase training time at scale.

Studying these interactions directly on physical clusters is challenging. Large
scale experiments require access to expensive hardware and are difficult to
reconfigure. Simulation based approaches are a powerful alternative by enabling
controlled experimentation across a wide range of system configurations while
capturing complex interactions between training workloads and datacenter
networks.

= Background
A large portion of what I worked on this semester was getting up to speed with
all the background concepts required to be an informed researcher in the field.
In this section, I have detailed my learning.

== Machine Learning Models and Training Workloads
Machine learning is a subfield of artificial intelligence, where computer
algorithms learn patterns from training data to make predictions or decisions
based on previously unseen inputs. These models are mathematical structures that
generalize traditional regression techniques by automatically adjusting their
parameters during training to capture complex relationships in the data.

In order for the model to 'find' the appropriate parameters to produce the
expected output, it must go through a training process. The model is presented
with a large dataset, of inputs and expected outputs. Based on the provided
inputs, the model makes a prediction for the output. This prediction is compared
to the expected output, and quantified by a loss function. This model then uses
this loss to adjust its parameters. This process repeats until the model has
been trained to the desired quality. Once trained, the model enters the
inference phase, where it uses the learned parameters to make predictions on new
data without further parameter updates.

The process through which the internal parameters are adjusted is known as
gradient descent. This is an optimization algorithm that moves the model's
parameters in the direction of the steepest descent of the loss function. This
direction is determined by the gradient, which represents the partial
derivatives of the loss function with respect to each parameter.

Complex models can get very large, with thousands of parameters. Computing the
true gradient for every parameter over the entire dataset for every update step
can be very computationally intensive. In order to mitigate this, a technique
called stochastic gradient descent can be used. Instead of computing the full
batch gradient, stochastic gradient descent approximates it by using randomly
sampled subsets of the data.

Another method to reduce the computational intensity of training models is to
use sparse models. These models reduce computational overhead by activating and
updating only a subset of model parameters for each input. This conditional
computation allows models to scale in capacity without proportionally increasing
computation or memory bandwidth requirements.

To further optimize this, a mixture of experts (MoE) sparse model can be used.
This is when there are many expert networks that are highly optimized for very
specific tasks, joined by a gating network. First, the gating network determines
which experts to use for a certain input signal, then the input is passed along
into the specific expert network. This allows for more accurate models with less
computational overhead.

== High Performance Computing and Networks
High performance computing refers to computing resources combined in large
quantities. Typically, these networks are made up of individual computers called
nodes, combined together in groups known as clusters. The clusters are then
connected to create the overall network.

The OSI model is a framework for network communication, even in HPC networks. It
encapsulates every type of network communication across both software and
hardware components. It can be used to separate the operating layer of each
system into components based on its main functionality. This model was designed
to allow systems to communicate through a standardized interface based on the
current layer of operation.

The first layer is the physical layer, which is responsible for the transmission
and reception of unstructured, raw data between devices. It converts the digital
bits into electrical, radio, or optical signals. The next layer is the data link
layer, which provides node to node data transfer. It detects and corrects errors
that occur in the physical layer. It defines the protocol to establish
connections between two physically connected devices.

The first layer is the physical layer, which is responsible for the transmission
and reception of the raw data between devices. The next layer is the data link
layer, which provides links between directly connected nodes, and detects and
corrects errors that may occur in the physical layer. The third layer is the
network layer, which provides the means of transferring packets from one node to
another connected in different 'networks'. Here a network is defined as a medium
to which many nodes can be connected, where every node has an address, and
messages can be sent by just specifying the content and the address to which ti
should be sent. After this comes the transport layer, which provides the means
of transferring variable length data sequences from a source to a destination.
The session layer creates the setups, controls the connections and ends the
teardowns between two or more computers. The sixth layer is the presentation
layer, which establishes data formatting and data translation into a format
specified by the application layer. It handles tasks like protocol conversion,
data encryption and compression. The application layer is the seventh and final
layer of the OSI model, and includes functions such as file sharing, message
handling and database access.

== Distributed Training for Large Scale AI
Due to the massive size and complexity of modern large-scale machine learning
models, it can be very difficult to perform all the necessary training
operations on a single device. Distributed training allows us to overcome the
limits of single device memory and compute by splitting up the training workload
and sharing it amongst multiple processors, called worker nodes. The worker
nodes allow us to exploit parallelism to reduce the training time.

There are two main types of distributed training: Data Parallelism and Model
Parallelism.

=== Data Parallelism
In data parallelism, the training dataset is split amongst the different worker
nodes. Each worker node holds a copy of the machine learning model and is given
a subset of the training data. It is important to ensure that each node has the
capacity to support the model that is being trained. Each node then
independently performs gradient descent and updates their corresponding models.
The changes then need to be synchronized amongst all nodes to ensure a
consistent model.

=== Model Parallelism
In model parallelism, the model itself is split into different parts and
distributed amongst the worker nodes. Each portion of the model is then trained
using the same data. This is useful when the machine learning model is too large
for a single node to handle. The compute and memory requirements are usually
lower than if a single node had to run the whole model. Model parallelism can
also be combined with data parallelism, so that each segment of the model
processes a different portion of the input data.

There are three main types of model parallelism, each defined by the way the
model is partitioned.

==== Pipeline Parallelism
Pipeline parallelism is when the model is partitioned sequentially, with each
stage of the model hosted on a separate worker node. The training data is
processed in order through each of the stages. This pipelined structure can
improve the data throughput. However, this structure can also increase latency
as the later stages must remain idle until the previous stages have finished
processing the first batches of training data.

==== Tensor Parallelism
Tensor parallelism is used when even a single layer of the machine learning
model requires too much computational power or storage to fit onto a single
device. The parameters of a single layer are split amongst multiple worker
nodes. Each device computes parts of a single layer's operations, and the
results are aggregated to produce the output.

==== Expert Parallelism
Expert parallelism is used for models with the mixture-of-experts architecture.
Each of the experts are distributed across multiple worker nodes. During
training, experts are selected based on the input type, which is then processed
in parallel. The results are then aggregated to produce the output.

== Communication Patterns in Distributed AI Training
All the parallelism strategies described above allow training to take place on
multiple different devices, allowing for more efficient use of computational
resources. But, splitting the model adds extra steps in the form of parameter
synchronization stages. Studying this part of the training process is crucial,
as latency can be added to the system due to communication bottlenecks.

The synchronization stages require frequent exchange of gradient and parameter
data across the network. To minimize the latency impact of these transfers,
highly specialized and optimized software is needed to manage the low level data
movement and collective operations. In modern datacenters, communication is
often handled through the NVIDIA Collective Communications Library (NCCL). This
library supports a number of important communication primitives that are crucial
for training distributed machine learning systems. When studying the behavior of
networks, it is important to understand the patterns of each of these
operations, and know when each is to be used.

=== All-Reduce
The all-reduce operation is used for performing reductions on data across
devices, and writing the result into each device. This operation is most
frequently used to aggregate and average the local gradients after the backward
pass across all GPUs, and ensures that all copies of the model update
identically.

#figure(image("allreduce.png", width: 80%), caption: [
  All-Reduce Operation
])

=== Broadcast
The broadcast operation copies one piece of data from one device into the memory
of all devices. This operation is used in the parameter server architecture to
send the updated parameters from a central server back to all worker nodes. It
is can also be used at the start of training to ensure that all the workers
start with the same initial model weights.

#figure(image("broadcast.png", width: 80%), caption: [
  Broadcast Operation
])

=== Reduce
The reduce operation performs the same operation as all-reduce, but only writes
the result into one device. A reduce operation followed by a broadcast is
equivalent to the all-reduce operation. This is used in the parameter server
architecture where each worker sends its local gradient to a central server for
aggregation.

#figure(image("reduce.png", width: 80%), caption: [
  Reduce Operation
])

=== All-Gather
The all-gather operation aggregates the data across devices, and writes the
result into each device. It is often used in model parallelism setups to collect
the partial outputs from multiple devices so that the next layer can receive the
full tensor.

#figure(image("allgather.png", width: 80%), caption: [
  All-Gather Operation
])

=== Reduce-Scatter
The reduce-scatter operation performs the same operation as the reduce
operation, except the result is scattered in equal blocks amongst devices. This
is often used as an optimized step within more complex algorithms to break down
the communication of large tensors. It is also used in some data parallelism
setups to reduce the communication of large gradients by combining the reduce
and scatter steps.

#figure(image("reducescatter.png", width: 80%), caption: [
  Reduce-Scatter Operation
])

=== Recursive Doubling
Recursive doubling is a technique that can be used to perform collective
communication operations. With the regular collective communication operations,
communicating between $N$ nodes requires $O(N)$ steps. To optimize this down to $O(log (N))$ operations,
the following steps are taken for $N = 2^k$ nodes:
+ Each node exchanges data with the neighbor at distance $2^0 = 1$, and combines
  the received data with its own.
+ Each node exchanges the combined data with a neighbor at distance $2^1 = 2$ and
  combines this data with its own.
+ Repeat these steps, doubling the communication distance every time until every
  node has the combined data from every other node.
This technique optimizes communication by reducing the communication steps and
using network bandwidth efficiently. Each node sends and receives data from no
more than one node, which helps with congestion at the ingress port.

#figure(image("recursivedoubling.png", width: 80%), caption: [
  Recursive Doubling
])

== Datacenter Network Architectures
The massive communication demands of collective operations require a network
design optimized for high bandwidth and low latency. Meeting these requirements
depends on the network topology, which dictates the path and hop count for data,
and the physical interconnect technologies, which define the speed and
efficiency of data movement over the wire.

=== Network Topology
Datacenter networks consist of a series of interconnected nodes. The network
topology describes how the nodes are arranged in relation to one another. This
in turn dictates how data moves through the network. Choosing an efficient
topology is very important for training machine learning models, as network
congestion can reduce training performance.

==== Leaf-Spine Topology (Clos)
The leaf spine topology is a two layer network topology composed of 'leaf' and 'spine'
switches. Leaf switches are connected directly to the compute elements in the
node. These switches are then connected to the spine switches.

#figure(image("leaf-spine-architecture.svg", width: 80%), caption: [
  Leaf-Spine Topology
])

==== Torus Topology
The torus topology connects every device with the one beside it, and connects
the first and last devices to each other. The devices can be connected in the
form of a one, two, or three-dimensional torus.

#figure(image("torus.png", width: 50%), caption: [
  Torus Topology
])

=== Physical Interconnect Technologies
Physical interconnect technologies refer to the actual hardware used to transfer
data between components in a system. The performance, efficiency, and
scalability of these interconnects has serious consequences for the performance
of the overall network. Choosing the correct types of interconnects between
nodes can greatly impact the communication latency and congestion in a network.
Some of the most common and useful physical interconnects and technologies are
discussed below.

==== Data Center Transmission Control Protocol (DCTCP)
DCTCP is a congestion control algorithm specifically designed for datacenter
network environments. Unlike traditional TCP that reacts to packet loss, DCTCP
uses explicit congestion notification to detect congestion before buffers
overflow. This allows senders to react early and avoid excessive queueing delay.

==== Remote Direct Memory Access (RDMA)
RDMA is a technology that allows one computer to directly access the memory of
another computer without involving the CPU, OS or cache of the target system.
This offloads data movement from the CPU, reducing the processing overhead.

==== RDMA over Converged Ethernet (RoCE)
RoCE is a network protocol that enables RDMA in standard Ethernet networks,
allowing datacenters to use RDMA without haivng to install specialized
interconnects. RoCE preserves the low latency and low overhead benefits of RDMA
while leveraging widely adopted Ethernet infrastructure. In order to support
RoCE, Ethernet networks must use other congestion management techniques, as RDMA
assumes a lossless network.

==== Edge Queued Datagram Service (EQDS)
EQDS is a network protocol designed to eliminate congestion in high speed
datacenters by shifting the responsibility of packet queuing from internal
network switches to the sending and receiving servers. In traditional networks,
switches can often become clogged when multiple sendersoverwhelm a single path,
which can lead to packet loss and hiigh latency. EQDS prevents this by using a
receiver driven system. The sender is only allowed to transmit data when it has
received an explicit signal from the destination. This makes sure the nework
core is free of bottlenecks, and allows diverse types of traffic to coexist on
the same hardware without interfering with one another.

== Network Performance Bottlenecks in AI Training
As machine learning training can scale across hundreds of accelerators, network
performance can be a major limiting factor in overall system efficiency. While
computation on modern GPUs and accelerators has greatly improved, communication
costs have not scaled at the same pace. Distributed training workloads require
frequent synchronization of model parameters and gradients, making them
particularly sensitive to network latency, bandwidth availability, and
congestion.

One major bottleneck comes from synchronization overhead caused by the
collective communication operations. These operations usually occur at fixed
points during training. Since all participating workers must complete the
collective before progressing, the slowest communication path determines the
overall iteration time. As cluster size increases, even small delays or
performance imbalances can significantly impact training time.

Tail latency plays a disproportionate role in training performance. While
average communication latency may remain low, congestion events can cause long
delays for a small subset of packets or flows. Since distributed training
requires strict synchronization, these tail events may stall all workers and
reduce effective hardware utilization. Because of this, optimizing for the worst
case latency is an important aspect of datacenter networks.

= Research Overview
As model sizes and training workloads continue to grow, understanding the
behavior of training workloads at massive scale requires innovative frameworks.
Simulation based approaches can capture complex system interactions without
requiring access to large physical clusters. My main role during this semester
was to improve my understanding of these network simulation tools, and learn to
exploit their features to extract necessary information. Gaining this
understanding was a necessary prerequisite in order to be able to contribute to
long-term research efforts.

A large portion of my research involved working with large simulator frameworks
designed to model AI training workloads and their integration with datacenter
networks. These frameworks operate across multiple layers of abstraction,
ranging from high level representations of network training algorithms, to low
level models of network communication and packet traversal. Effective use of
these tools requires familiarity with machine learning concepts, system
architecture and networking.

Simulation plays an important role in studying network performance as it allows
for experimentation across a range of configurations and scales. The simulation
can be used to model the communication patterns generated by distributed
training algorithms and the behavior of the underlying datacenter network. This
approach allows us to explore the impact of architectural and algorithmic
choices without the cost and logistical constraints of deploying a hardware
system. However, simulation based studies introduce their own challenges.
Accurately interpreting simulation results requires understanding the
assumptions and abstractions used at each layer of the simulator.

The simulation toolchain I focused on is called `SimAI`, which is a collection
of multiple components responsible for modeling different aspects of distributed
AI training. It includes mechanisms for generating training workloads,
translating the workloads into communication operations, and simulating their
execution over a modeled datacenter network.

`SimAI` uses a simplified version of `AstraSim`, which is used to represent the
behavior of distributed training systems. `AICB`, a component of SimAI, provides
the functionality to generate workloads in the form of collective communication
operations corresponding to specific model configurations. Network level
behavior is modeled using simulation backends derived from `ns-3`, which allows
for packet level analysis of communication performance. Together, these
components form a layered simulation pipeline that maps high level training
algorithms to low level network activity.

Understanding the responsibilities and limitations of each component was a
central focus. Establishing this understanding allowed for further exploration
of system behavior, debugging execution issues, and analysis of communication,
which are described in later sections.

= Methodology and Workflow
This semester, I followed a more exploratory research approach, spending time
exploring the tools I would be working with. My goal was to understand how
network behavior is studied. This provided the technical background I needed to
eventually meaningfully contribute.

Working closely with the research group was an important part of my process. I
met weekly with a graduate student mentor that helped keep things moving. Before
every meeting, I put together structured slides to show what I'd worked on,
where I got stuck, and what I had observed so far. These updates allowed us to
focus on the most important problems and stay organized.

A majority of our meeting time was spent collaboratively debugging. We worked on
fixing build errors, runtime crashes and other unusual system behaviors in the
simulation tools. These sessions helped me learn how the system works
internally, how the different components depend on one another, and how to
navigate the codebase independently.

As I got more comfortable with the infrastructure, my role shifted. Toward the
end of the semester, I was able to support the group's active experiments,
specifically helping with the setup and execution of experiments for an upcoming
paper. This transition was only possible because of the deep dive I did early
on.

I also met periodically with my faculty advisor to discuss the bigger picture.
These conversations helped me see how my work fit into the lab's long term
research goals.

= Tools Overview
During the semester, there were a number of tools that I worked with that
required my detailed understanding. This section details my learnings.

== SimAI
SimAI is a full-stack, high-precision simulator for AI large scale training. It
allows for detailed modeling and simulation of the entire training process,
including frameworks, collective communication, network layers, and more.

Given the complexity of the simulation stack, the first step was to identify the
relevant and important system components and execution paths. SimAI is made of a
number of independent components that work together to support its
functionality. These components can be combined in different ways to achieve
different functionalities. The components are as follows:
+ `AICB`
+ `SimCCL`
+ `astra-sim-alibabacloud`
+ `ns-3-alibabacloud`

#figure(image("SimAI_Arc.png", width: 80%), caption: [
  SimAI Architecture
])

Outlined below are the foundations of the simulator:
+ A flexible and precise workload generator that can handle various models,
  parameters, and scales. (`SimAI-WG`)
+ A high precision collective communication simulator that incorporates
  optimizations and enhancements. (`SimAI-CM`)
+ An efficient computation simulator that delivers precision and scalability for
  large scale simulations. (`SimAI-CP`)
+ The simulator must be scalable and be capable of running large scale LLM
  simulations efficiently.

The workload generator generates the computation operations and dependencies
based on the model and framework chosen by the user, and uses NCCL to get
detailed flow information. The model and the framework are input into the
system, and outputs are computation and communication operations and
dependencies.

This is where AICB comes into play. AICB stands for Artificial Intelligence
Communication Benchmark, and it is a high performance networking benchmark
tailored for large-scale AI clusters. Although it is a benchmarking utility, it
also provides tools that supports the generation and analysis of communication
workloads across different cluster scales, model types, and configuration
parameters. These workloads can then be fed into the execution engine that
performs the computations for the simulation.

The nest stage is the simulation of point to point communications. Without
access to a large scale GPU cluster, it can be very difficult to consider the
interactions of multiple peer hosts when operating on one host. In order to do
this, a method called 'hijacking' is used, The NCCL framework is tricked into
believing it runs in a cluster with the target number of GPUs. The inter-host
topology is also set to simulate a universal cluster configuration. All of the
real communication in NCCL is skipped. This component is called SimCCL, however
it has not been fully integrated into the current SimAI repository. The
implementation is a heavily simplified version of this framework.

Custom versions of astra-sim and ns-3 are used for training framework and
network simulation respectively. These tools both provide much of the basic
functionality that allows for network simulations, but lacks some of the
features and precision necessary. Using these tools in conjunction with custom
made modules allows for more control and a higher level of precision.

== htsim
The htsim simulator is a high performance discrete event simulator optimized for
large scale datacenter topology simulation. It provides a lightweight
infrastructure that only models the transport layer. There are no models for
links or switches, and instead, the route for each packet is pre-computed as a
sequence of queues that it will pass through. Due to this design, htsim is very
flexible, and new topologies can be added.

Although there are many other strong candidates for network simulation,
including SimAI, OMNet++, ns-3 and more, htsim was selected due to its speed and
flexibility. It also contains support for many important datacenter
communication protocols, reducing the amount of modifications required to
customize the simulator for our purposes.

In order to get information about collective communication operations, htsim was
used in conjunction with PyTorch DDP hooks. These communication hooks provide an
interface to control how gradients are communicated across workers. These hooks
are used to hijack the communication interface, and insert custom behavior into
the training simulation based on our experiment requirements.

= Research Process
Once I was able to understand the toolchain at a higher level, I shifted my
focus to building and executing end to end simulations. This involved generating
workload files using AICB, generating network topology descriptions using
SimAI's topology generation scripts, and running simulations through the SimAI
and ns-3 integration. To better understand the performance bottlenecks and
executing behavior, debugging and profiling tools such as GDB, strace and perf
were used extensively. Flame graphs were generated to visualize call stacks and
identify dominant execution paths, particularly within ns-3's multithreaded
simulation engine.

A major challenge in this project was the complexity and scale of the software
stack. Astra-Sim, SimAI, SimCCL and ns-3 together form a large and loosely
documented system with deep call stacks and many implicit assumtions. There were
difficulties with the simulator, even starting with the initial setup. There
were frequent build errors, missing dependencies and unclear configuration
requirements. Debugging issues such as segmentation faults, illegal instruction
errors, and assertion failures required extensive low level investigation and
manual code modification to ensure correct execution.

Another difficulty stemmed from the opaque runtime behavior of long running
simulations. Many realistic workloads took hours to execute, making rapid
execution impractical. This limited the ability to perform parameter sweeps or
validate large configurations. Instead, smaller synthetic workloads were used to
make progress. Additionally, interpreting profiling data, particularly flame
graphs from multi threaded executions were challenging due to the dominance of
scheduler and synchronization overheads in ns-3, which obscured other higher
level logic.

Understanding the interactions between simulated collective communication and
actual scheduling in ns-3 also proved to be difficult. The abstraction layers
made it difficult to identify how important aspects worked togehter. Tracing how
collective operations propagate from workload parsing to event scheduling
required careful manual analysis across multiple source files and namespaces.

Limited documentation and reliance on informal knowledge transfer also added to
the challenge. Many insights were obtained through trial and error,
experimentation, and debugging, rather than from reference material. Although
this was time consuming, it led to a much deeper understanding of the system's
internals.

= Experiments
This semester, our research group is planning on publishing an extended version
of the paper `When ML Training Cuts Through Congestion: Just-in-Time Gradient Compression via Packet Trimming`.
This paper proposes a solution to network congestion through 'just-in-time'
compression. The packets that carry information about the gradients are
specifically constructed to be compressed via packet trimming. When congestion
is detected, the trimmable parts of the packets are discarded. This avoids
retransmission delays as the packets do not have to be compressed and
retransmitted.

We want to study the performance of the networks that incorporate this
compression scheme, and observe the impact it has on both the overall network
traffic. We decided to use both physical clusters as well as simulations to
collect network information. Although SimAI is a powerful tool for such
simulations, SimCCL has not been fully updated and included in the currently
available version of the tool. SimCCL is the hijacked version of the collective
communication libraries that are used for inter-node communication. The current
code that is used to simulate the inter-node communication is a highly
simplified placeholder, and is likely not accurate enough for our purposes.
Instead, we have opted to use htsim, and manually implement the communication
operations through PyTorch DDP hooks.

== htsim Experiments
We chose htsim as our main simulator as it is faster and more flexible than
other options. It also already contains native support for many important
datacenter network protocols, which reduces the modifications we need to make to
customize the simulator for our experiments.

In order to run our simulations, we use a python script to parse some
informative files and generate the run command. We use one file to describe the
connection matrix, and another to describe the topology. Once the information is
extracted from these files, it is passed into the simulator through command line
arguments. Then, the simulator is executed, and the result files are stored in
specified locations.

Since there are a limited number of topolgies that we consider for our
experiments, the topology files are generated by hand. The connection matrices
are generated using a separate script. This script accepts parameters for inputs
like node count, rack size, job count, job size, and more. It then divides nodes
into racks and assigns the racks to jobs. Next, it uses a flow model to generate
flows between the nodes, and optionally loads background traffic data as well.
It also computes triggers for synchronizing flows, especially for collective
operations.

One of the cases that we handle in our simulation based experiments is when AI
training is taking place along with some other background processes in the
datacenter. This means that the nodes that are performing the training are going
to be more scattered throughout the datacenter based on availability. During the
early stages of our experimentation, we used naive job placements, and randomly
placed the workers, or used some predetermined placements. I was also able to
help make this part of the simulation more accurate by implementing algorithms
that would place the training tasks most efficiently and realistically. This can
be based on the nodes that we know are busy and free, as well as the placement
of each node with respect to others.

Traditional placement tries to pack workers into the smallest number of idle
machines. While this works for the current job, it can cause issues when placing
later jobs that need a larger number of workers. There might be enough available
clusters for the job, but none that are contiguous for the job. In order to
remedy this issue, worker placement can be treated as a multi objective
optimization algorithm. This can then be reduced to the multiple knapsack
problem. The items are treated as the workers, and the knapsacks are the
machines with a certain GPU capacity and bandwidth limits. Since this problem is
NP-Hard, the best way to approach this issue is by identifying the most valuable
placement iteratively.

== Physical Cluster Experiments
In order to run our experiments on physical clusters, we use NVIDIA's
Multi-Instance GPU feature. This allows us to set up the desired topology
without having to make any physical changes to the configuration of our physical
cluster. As the experiments run, different flows are recorded, along with their
start and end times, as well as other metadata. These log files are then
processed with python scripts to generate graphs and visualizations. During this
semester, I had the opportunity to write a few scripts that are used for
analyzing these log files and extracting the useful information from them.

= Conclusion and Takeaways
During my time working with this research group, I developed a strong technical
foundation in the systems and networking aspects of large scale distributed AI
training. My exploratory research process allowed me to gain a comprehensive
understanding of how modern machine learning workloads interact with
communication libraries and datacenter networks. This perspective was essential
for understanding the complexity of real world AI infrastructure and preparing
to contribute meaningfully to ongoing systems research.

A major outcome of this work was becoming fluent across the full simulations
stack used to study distributed training performance. By working with SimAI and
its constituent components, I learned how high level training algorithms are
translated into collective communication patterns and low level network
behavior. Understanding the responsibilities, assumptions, and limitations of
each layer was critical for correctly interpreting results and diagnosing
unexpected system behavior.

Another key takeaway was the important role of communication efficiency in large
scale training performance. By studying collective primitives, parallelism
strategies and network topologies, it became clear that network congestion and
synchronization overheads can dictate the overall training time, even when
computation is highly optimized. This reinforces the motivation for research
into communication aware training techniques and congestion mitigation
mechanisms.

// I also learned about the value of understanding a system deeply before
// attempting optimization or novel design. Much of the work involved debugging
// complex toolchains, and tracing execution across multiple software components.
// While challenging, this process provided critical insight into how large
// research codebases are structured and maintained, and it significantly improved
// my ability to work independently with unfamiliar systems.

This experience prepared me to transition from a learning focused role to active
research contribution. By the end of the semester, I was able to support ongoing
experiments related to network congestion mitigation, assist with experimental
setup on both simulated and physical clusters, and contribute to data collection
and analysis workflows. These contributions were made possible by the
foundational understanding developed earlier in the semester.

In addition to the technical outcomes, this project strongly shaped my research
interests and academic direction. Through hands on exposure to distributed
training systems, communication libraries, and network simulation, I developed a
deep interest in the intersection of machine learning, systems, and networking.
I am particularly motivated by problems that require understanding behavior
across multiple layers of abstraction. This experience confirmed my desire to
specialize in this area in the future, and to continue working in communication
aware and system level optimizations for large scale AI workloads. The
challenges encountered during this project were engaging and rewarding, and
reinforced my interest in pursuing long-term research in this domain.

Overall, this project provided valuable hands on experience in distributed
systems research and clarified the challenges involved in designing and
evaluating scalable AI infrastructure. The skills and insights gained during
this work form a strong basis for continued research in communication aware AI
system design and large scale performance analysis.
