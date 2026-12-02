#include "network.h"
#include <stdio.h>
#include <stdlib.h>

int build_network(network_t *net, const int *sizes, int n_sizes) {
  int n_layers = n_sizes - 1;
  net->layers = malloc(sizeof(layer_t) * n_layers);
  if (net->layers == NULL) {
    return 1;
  }
  net->n_layers = n_layers;
  for (int i = 0; i < n_layers; i++) {
    if (build_layer(&net->layers[i], sizes[i], sizes[i + 1]) != 0) { // Passes in the layer to be built
      return 1;
    }
  }
  return 0;
}

void free_network(network_t *net) {
  for (int i = 0; i < net->n_layers; i++) {
    free_layer(&net->layers[i]);
  }
  free(net->layers);
  net->layers = NULL;
  net->n_layers = 0;
}

void forward_pass(network_t *net, float *input) {
  for (int i = 0; i < net->n_layers; i++) {
    if (i == 0) {
      layer_forward(&net->layers[i], input);
    } else {
      layer_forward(&net->layers[i], net->layers[i - 1].a);
    }
  }
}

void backward_pass(network_t *net, float *input, float *target) {
  for (int i = net->n_layers - 1; i >= 0; i--) { // Loop backward from the last layer
    layer_t *curr_layer = &net->layers[i];
    if (i == net->n_layers - 1) {
      output_layer_delta(curr_layer, target);
    } else {
      hidden_layer_delta(curr_layer, &net->layers[i + 1]);
    }
    if (i == 0) {
      layer_grads(curr_layer, input);
    } else {
      layer_grads(curr_layer, net->layers[i - 1].a);
    }
  }
}

void update(network_t *net, float learning_rate) {
  for (int i = 0; i < net->n_layers; i++) {
    update_layer(&net->layers[i], learning_rate);
  }
}

void train(network_t *net, float *inputs, float *targets, int n_examples, int epochs, float learning_rate) {
  int n_in = net->layers[0].n_in;                   // Number of inputs to the network
  int n_out = net->layers[net->n_layers - 1].n_out; // Number of outputs of the network

  for (int i = 0; i < epochs; i++) {
    for (int j = 0; j < n_examples; j++) {
      forward_pass(net, &inputs[j * n_in]);
      backward_pass(net, &inputs[j * n_in], &targets[j * n_out]);
      update(net, learning_rate);
      if ((j + 1) % 10000 == 0) {
        printf("epoch %d: %d / %d\n", i + 1, j + 1, n_examples);
        fflush(stdout);
      }
    }
  }
}

static int argmax(const float *values, int n) {
  int best = 0;
  for (int i = 1; i < n; i++) {
    if (values[i] > values[best]) {
      best = i;
    }
  }
  return best;
}

int predict(network_t *net, const float *input) {
  forward_pass(net, input);
  const layer_t *out = &net->layers[net->n_layers - 1]; // Values from last layer
  return argmax(out->a, out->n_out);
}