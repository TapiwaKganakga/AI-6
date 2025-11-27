# Report
PART 1: THEORETICAL ANALYSIS
Q1: How Edge AI Reduces Latency & Enhances Privacy (with real-world example)

Edge AI refers to running AI models directly on local devices such as smartphones, IoT sensors, drones, and embedded systems—rather than in distant cloud servers.

1. Latency Reduction

Cloud AI requires:

Sending data → Server

Waiting for processing

Receiving decision back

This introduces delays—especially over slow or unstable connections.

Edge AI eliminates network dependency by performing inference locally, resulting in:

Response times as low as 1–10 ms

Higher reliability in remote/off-grid areas

Real-time feedback critical for safety

2. Enhanced Privacy

Cloud-based systems transfer user data (video feeds, voice recordings, health data) to external servers.

Edge AI keeps data on the device, reducing risks:

No user data stored in the cloud

No transmission of sensitive content

Less exposure to breaches or leaks

Real-World Example: Autonomous Drones

Autonomous drones rely on:

Object detection

Collision avoidance

Mapping (SLAM)

If cloud AI were used:

Network delays could cause crashes

Drones in rural or military zones would be unusable

Video feeds could be exposed and intercepted

Edge AI allows drones to:

Detect obstacles instantly

Navigate without connectivity

Keep footage local → safer for defense and privacy

Conclusion:
Edge AI = real-time performance + data protection, making it ideal for healthcare devices, self-driving cars, and robotics.

Q2: Quantum AI vs Classical AI in Optimization Problems
Classical AI Approach

Classical AI algorithms (e.g., neural networks, genetic algorithms, gradient descent) solve optimization by:

Searching large solution spaces

Iteratively approximating optimal values

Getting stuck in local minima when the problem is complex

Large-scale optimization (e.g., logistics scheduling) becomes extremely computationally heavy.

Quantum AI Approach

Quantum AI uses quantum phenomena such as:

Superposition → exploring multiple states simultaneously

Entanglement → solving interconnected variables

Quantum tunneling → skipping local minima and finding global optima

Advantages Over Classical AI
Feature	Classical AI	Quantum AI
Search space	Linear	Parallel (superposition)
Speed	Limited by CPU/GPU	Exponential speedups
Optimization	Often approximate	Can find global optimum
Best for	ML, vision, NLP	Optimization-heavy tasks
Industries Likely to Benefit

Pharmaceuticals – protein folding, molecule simulation

Finance – portfolio optimization, risk prediction

Supply Chain & Logistics – route optimization

Energy Sector – power grid optimization, renewable balancing

Cybersecurity – cryptographic analysis

Quantum AI will not replace classical AI but will transform optimization-heavy industries.

PART 2: PRACTICAL IMPLEMENTATION
Task 1: Edge AI Prototype (TensorFlow Lite)

A lightweight image classifier for recyclable items.

Objective

Train a small CNN to classify: plastic, paper, metal.

Convert the model to TensorFlow Lite.

Perform inference on sample images.
