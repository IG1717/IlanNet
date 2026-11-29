#include "network.h"
#include <stdio.h>
#include <stdlib.h>

static void test(network_t *net, float x0, float x1) {
  float input[2] = {x0, x1};
  forward_pass(net, input);
  printf("%.0f %.0f -> %f\n", x0, x1, net->layers[1].a[0]);
}

int main(void) {
  srand(42); // Seed random number generator

  int layer_sizes[] = {2, 3, 1};
  network_t net;
  if (build_network(&net, layer_sizes, 3) != 0) {
    return 1;
  }

  float inputs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};

  float targets[4] = {0, 1, 1, 0};

  train(&net, &inputs[0][0], targets, 4, 10000, 0.5);

  test(&net, 0, 0);
  test(&net, 0, 1);
  test(&net, 1, 0);
  test(&net, 1, 1);

  free_network(&net);
  return 0;
}
