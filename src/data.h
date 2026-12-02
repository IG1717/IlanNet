/**
 * Data loader has been converted from Python numpy to C by Claude
 */

#define IMAGE_SIZE 784 // 28 x 28 pixels
#define NUM_CLASSES 10 // digits 0 to 9

typedef struct {
  int count;     // Number of examples
  float *images; // count * IMAGE_SIZE floats, pixels in [0, 1]
  float *labels; // count * NUM_CLASSES floats, one-hot
} dataset_t;

int load_data(const char *dir, dataset_t *train, dataset_t *test);
void free_data(dataset_t *data);
void print_image(const dataset_t *data, int index);