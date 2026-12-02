#include "data.h"
#include "network.h"
#include <stdio.h>
#include <stdlib.h>

// static void test(network_t *net, float x0, float x1) {
//   float input[2] = {x0, x1};
//   forward_pass(net, input);
//   printf("%.0f %.0f -> %f\n", x0, x1, net->layers[1].a[0]);
// }

// The digit a one-hot label stands for: the position of its 1
static int label_digit(const float *label) {
  for (int k = 0; k < NUM_CLASSES; k++) {
    if (label[k] == 1.0f) {
      return k;
    }
  }
  return -1;
}

// Fraction of the dataset the network gets right
static float accuracy(network_t *net, const dataset_t *data) {
  int correct = 0;
  for (int i = 0; i < data->count; i++) {
    int predicted = predict(net, &data->images[i * IMAGE_SIZE]);
    int actual = label_digit(&data->labels[i * NUM_CLASSES]);
    if (predicted == actual) {
      correct++;
    }
  }
  return (float)correct / data->count;
}

int main(void) {
  srand(42); // Seed random number generator

  dataset_t train_set, test_set;

  if (load_data("data", &train_set, &test_set) != 0) {
    return 1;
  }

  print_image(&train_set, 10);

  int layer_sizes[] = {IMAGE_SIZE, 128, 64, NUM_CLASSES};
  network_t net;

  if (build_network(&net, layer_sizes, 4) != 0) {
    free_data(&train_set);
    free_data(&test_set);
    return 1;
  }

  printf("Accuracy before training: %.2f%%\n", 100 * accuracy(&net, &test_set));

  train(&net, train_set.images, train_set.labels, train_set.count, 5, 0.5);

  printf("Accuracy after training: %.2f%%\n", 100 * accuracy(&net, &test_set));

  // XOR
  // float inputs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};

  // float targets[4] = {0, 1, 1, 0};

  // test(&net, 0, 0);
  // test(&net, 0, 1);
  // test(&net, 1, 0);
  // test(&net, 1, 1);

  free_network(&net);
  free_data(&train_set);
  free_data(&test_set);
  return 0;
}