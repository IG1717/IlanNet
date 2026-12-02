typedef struct layer {
  int n_in;      // Number of input nodes to this layer
  int n_out;     // Number of nodes in this layer
  float *W;      // Weights inside the layer
  float *b;      // Offsets of each node
  float *z;      // rawsum of each node
  float *a;      // sum of each node after activation function applied
  float *delta;  // error term
  float *grad_W; // weight gradient
  float *grad_b; // bias gradient
} layer_t;

/**
 * Function to create a layer
 *
 * \param n_in - number of input nodes to the layer
 * \param n_out - number of nodes inside the layer
 *
 * \return 0 on success, 1 on failure
 */
int build_layer(layer_t *layer, int n_in, int n_out);

/**
 * Function to free the memory allocated to a layer
 *
 * \param layer - pointer to layer with memory to be freed
 */
void free_layer(layer_t *layer);

/**
 * Function to run inputs through a forward pass of layer
 *
 * \param layer - pointer to layer to run the pass through
 * \param input - pointer to the input to run through the layer
 *
 */
void layer_forward(layer_t *layer, const float *input);

/**
 * Function to calculate the deltas on the output layer
 *
 * \param layer - pointer to the output layer
 * \param target - target values
 */
void output_layer_delta(layer_t *layer, const float *target);

/**
 * Function to calculate the deltas of a hidden layer
 *
 * \param curr_layer - pointer to the current layer
 * \param next_layer - pointer to the layer after the current layer
 */
void hidden_layer_delta(layer_t *curr_layer, const layer_t *next_layer);

/**
 * Function to calculate the gradients of a layer
 *
 * \param layer - pointer to the layer to calculate for
 * \param input - pointer to the input which is run through the layer
 */
void layer_grads(layer_t *layer, const float *input);

/**
 * Function to update the weights and biases of a layer
 *
 * \param layer - pointer to the layer to update
 * \param learning_rate - learning rate of the network
 */
void update_layer(layer_t *layer, float learning_rate);