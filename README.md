# IlanNet

## About 
A simple neural network written from scratch using C. 

The network can currently learn XOR, a classic milestone in machine learning.

## Build and run
```bash
make
./nn
```

## Example output
```
0 0 -> 0.010119
0 1 -> 0.984420
1 0 -> 0.984111
1 1 -> 0.022437
```

## How it works
- `layer.c` holds all operations that apply to a single layer of the network.
- `network.c` holds all operations that apply to the entire network, which is made of many `layer_t`s.
- `main.c` trains and tests the network on XOR.

Weights are initialized using Xavier initialization, and sigmoid is used as the activation function.