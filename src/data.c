#include "data.h"
#include <stdio.h>
#include <stdlib.h>

// Read one 4-byte big-endian integer (Python: struct.unpack(">I", ...))
static int read_be_int(FILE *f, int *out) {
  unsigned char b[4];
  if (fread(b, 1, 4, f) != 4) {
    return 1;
  }
  *out = (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3];
  return 0;
}

// Read an IDX file: check the magic number, read the n_dims size fields
// into dims, and return the raw bytes that follow (Python: array("B", file.read()))
static unsigned char *read_idx(const char *path, int expected_magic, int n_dims, int *dims) {
  FILE *f = fopen(path, "rb");
  if (f == NULL) {
    printf("Could not open %s\n", path);
    return NULL;
  }

  int magic = 0;
  if (read_be_int(f, &magic) != 0 || magic != expected_magic) {
    printf("Magic number mismatch in %s, expected %d, got %d\n", path, expected_magic, magic);
    fclose(f);
    return NULL;
  }

  size_t n_bytes = 1;
  for (int i = 0; i < n_dims; i++) {
    if (read_be_int(f, &dims[i]) != 0) {
      fclose(f);
      return NULL;
    }
    n_bytes *= dims[i];
  }

  unsigned char *raw = malloc(n_bytes);
  if (raw == NULL || fread(raw, 1, n_bytes, f) != n_bytes) {
    printf("Could not read data from %s\n", path);
    free(raw);
    fclose(f);
    return NULL;
  }

  fclose(f);
  return raw;
}

// Load one images file and its labels file into a dataset
static int read_images_labels(const char *images_path, const char *labels_path, dataset_t *data) {
  int label_dims[1]; // count
  int image_dims[3]; // count, rows, cols
  unsigned char *raw_labels = read_idx(labels_path, 2049, 1, label_dims);
  unsigned char *raw_images = read_idx(images_path, 2051, 3, image_dims);

  if (raw_labels == NULL || raw_images == NULL || image_dims[0] != label_dims[0] ||
      image_dims[1] * image_dims[2] != IMAGE_SIZE) {
    free(raw_labels);
    free(raw_images);
    return 1;
  }

  int count = image_dims[0];
  size_t n_pixels = (size_t)count * IMAGE_SIZE;
  data->images = malloc(n_pixels * sizeof(float));
  data->labels = calloc((size_t)count * NUM_CLASSES, sizeof(float));
  if (data->images == NULL || data->labels == NULL) {
    free(data->images);
    free(data->labels);
    free(raw_labels);
    free(raw_images);
    return 1;
  }

  // Pixels: 0 to 255 -> 0.0 to 1.0
  for (size_t i = 0; i < n_pixels; i++) {
    data->images[i] = raw_images[i] / 255.0f;
  }

  // Labels: digit -> one-hot row of 10
  for (int i = 0; i < count; i++) {
    data->labels[i * NUM_CLASSES + raw_labels[i]] = 1.0f;
  }

  data->count = count;
  free(raw_labels);
  free(raw_images);
  return 0;
}

int load_data(const char *dir, dataset_t *train, dataset_t *test) {
  char images_path[512];
  char labels_path[512];

  snprintf(images_path, sizeof(images_path), "%s/train-images.idx3-ubyte", dir);
  snprintf(labels_path, sizeof(labels_path), "%s/train-labels.idx1-ubyte", dir);
  if (read_images_labels(images_path, labels_path, train) != 0) {
    return 1;
  }

  snprintf(images_path, sizeof(images_path), "%s/t10k-images.idx3-ubyte", dir);
  snprintf(labels_path, sizeof(labels_path), "%s/t10k-labels.idx1-ubyte", dir);
  if (read_images_labels(images_path, labels_path, test) != 0) {
    free_data(train);
    return 1;
  }

  return 0;
}

void free_data(dataset_t *data) {
  free(data->images);
  free(data->labels);
  data->images = NULL;
  data->labels = NULL;
  data->count = 0;
}

// Print one image as ASCII art with its label (C version of show_images)
void print_image(const dataset_t *data, int index) {
  const float *image = &data->images[index * IMAGE_SIZE];
  const float *label = &data->labels[index * NUM_CLASSES];

  int digit = 0;
  for (int k = 0; k < NUM_CLASSES; k++) {
    if (label[k] == 1.0f) {
      digit = k;
    }
  }
  printf("image [%d] = %d\n", index, digit);

  for (int row = 0; row < 28; row++) {
    for (int col = 0; col < 28; col++) {
      float pixel = image[row * 28 + col];
      putchar(pixel > 0.5f ? '#' : (pixel > 0.1f ? '+' : '.'));
    }
    putchar('\n');
  }
}