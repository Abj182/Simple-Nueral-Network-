# Neural Network From Scratch (NumPy)
Built by [Abhijay Nayak](https://github.com/Abj182)

A small neural network built from scratch with only NumPy, with no PyTorch or TensorFlow. It learns the **XOR** function and is meant to show how every part of a neural network works under the hood.

XOR is a classic test problem. A single neuron cannot solve it, because the four points are not separable by a straight line. A network with a hidden layer and a non-linear activation can.

| Input 1 | Input 2 | Target |
|:------:|:------:|:------:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

## Network architecture

```mermaid
flowchart LR
    subgraph Input["Input layer (2)"]
        X1["x1"]
        X2["x2"]
    end
    subgraph Hidden["Hidden layer (4 neurons, sigmoid)"]
        H1["h1"]
        H2["h2"]
        H3["h3"]
        H4["h4"]
    end
    subgraph Output["Output layer (1 neuron, sigmoid)"]
        O["y"]
    end
    X1 --> H1 & H2 & H3 & H4
    X2 --> H1 & H2 & H3 & H4
    H1 & H2 & H3 & H4 --> O
```

## Training process

```mermaid
flowchart TD
    A["Load dataset X and targets y (XOR, 4 examples)"] --> B["Initialize weights W1, W2 randomly and biases b1, b2 to zero"]
    B --> C

    subgraph LOOP["Repeat for every epoch"]
        C["FORWARD PASS"] --> C1["hidden = sigmoid(X @ W1 + b1)"]
        C1 --> C2["output = sigmoid(hidden @ W2 + b2)"]
        C2 --> D["LOSS: mean squared error between output and y"]
        D --> E["BACKWARD PASS (backpropagation)"]
        E --> E1["Blame at output: 2 * (out - y) / N * sigmoid slope"]
        E1 --> E2["dW2 = hidden.T @ output blame"]
        E2 --> E3["Pass blame back through W2 and hidden sigmoid slope"]
        E3 --> E4["dW1 = X.T @ hidden blame"]
        E4 --> F["GRADIENT DESCENT UPDATE: w = w - learning_rate * gradient"]
        F --> G{"More epochs?"}
        G -- Yes --> C
    end

    G -- No --> H["Final predictions: approx 0, 1, 1, 0"]
```

## How it works

1. **Neuron.** Each neuron multiplies its inputs by weights, sums them and adds a bias: `inputs · weights + bias`.
2. **Activation function.** The sum is passed through a non-linear function (here, sigmoid, which squashes any number into 0 to 1). Without this, stacked layers would collapse into a single linear function and could never learn XOR.
3. **Layers and the forward pass.** Many neurons side by side form a layer, and the outputs of one layer become the inputs of the next. Passing data from input to output is the *forward pass*.
4. **Loss function.** Mean squared error gives one number for how wrong the network is. Squaring removes the sign and punishes large mistakes more heavily.
5. **Backpropagation.** The chain rule is applied from the output back to the input, to work out how much each weight contributed to the error (its *gradient*). Each layer receives the "blame" from the layer after it and passes it further back.
6. **Gradient descent.** Every weight takes a small step against its gradient: `w = w - learning_rate * gradient`. Repeating this over many epochs (full passes through the dataset) lowers the loss.

## Results

Trained for 10,000 epochs with a learning rate of 1.0 and a random seed of 1.

| Epoch | Loss |
|------:|-----:|
| 0 | 0.2649 |
| 1000 | 0.0092 |
| 5000 | 0.0006 |
| 10000 | 0.00025 |

Final predictions:

| Input | Target | Prediction |
|:-----:|:------:|:----------:|
| 0, 0 | 0 | 0.008 |
| 0, 1 | 1 | 0.986 |
| 1, 0 | 1 | 0.984 |
| 1, 1 | 0 | 0.021 |

## Run it

```bash
pip install numpy
python nn.py
```

## Experiments to try

- Lower the learning rate to `0.1` and compare how fast the loss falls.
- Try a different seed (`np.random.seed(5)`). XOR can occasionally get stuck from an unlucky start.
- Reduce the hidden layer from 4 neurons to 2 and see how reliability changes.
- Replace the targets with AND (`[[0],[0],[0],[1]]`) and train the same code on a different pattern.
- Swap the hidden sigmoid for ReLU, whose slope is `1` for positive inputs and `0` otherwise, and compare.

## Next steps

- Rebuild the same network in PyTorch to see how autograd replaces the hand-written backward pass.
- Train on a real dataset such as MNIST.

## License
MIT License. See the LICENSE file for details.
