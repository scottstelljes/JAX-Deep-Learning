from jax import random

LAYER_SIZES = [28 * 28, 512, 10]
PARAM_SCALE = 0.01


def init_network_params(sizes, key=random.PRNGKey(0), scale=1e-2):
    """Initializes all layers for a fully connected neural network with given sizes."""

    def random_layer_params(m, n, key, scale=1e-2):
        """A helper function to initialize weights and biases."""
        w_key, b_key = random.split(key)
        return scale * random.normal(w_key, (n, m)), scale * random.normal(b_key, (n,))

    keys = random.split(key, len(sizes))
    return [random_layer_params(m, n, k, scale) for m, n, k in zip(sizes[:-1], sizes[1:], keys)]
