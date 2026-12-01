# Custom Feed Forward Neural Network

A fully connected feedforward neural network written from scratch in Java, with no libraries. It trains with backpropagation and is set up here to count how many fingers (1 to 5) are held up in a photo of a hand.

Everything is in one file, `Project6.java`. The network's shape, training settings, and data files all come from a plain-text config file, so you can change the network without touching the code.

## What it does

- Builds a network with any number of layers and any number of nodes per layer.
- Trains it with backpropagation, using sigmoid activations.
- Saves the trained weights to a binary file and loads them back to run the network later.
- Runs the network on a set of test cases and prints each output next to the expected answer.

The included config trains this network:

| Layer | Nodes | |
|---|---|---|
| Input | 102,400 | one per pixel of a 256 × 400 grayscale photo |
| Hidden 1 | 100 | |
| Hidden 2 | 40 | |
| Output | 5 | one per finger count |

That's about 10.2 million weights.

## The data

`images/` holds 30 photos of a hand, six for each finger count, already processed into the format the network reads.

- `images/inputs/x_y.bin` is a photo. `x` is the number of fingers held up (1 to 5) and `y` is which photo it is (1 to 6).
- `images/outputs/x_y.bin` is the correct answer for that photo.

Photos 1 to 5 of each finger count (25 in total) are for training. Photo 6 of each (5 in total) is held back for testing, so the network is checked on photos it has never seen.

Each photo was converted to grayscale, cropped to a fixed box centered on the hand, and scaled to 256 × 400 pixels. Every pixel became one value between 0 and 1.

### File formats

All binary files use Java's `DataOutputStream` format (big-endian).

- **Input file:** 102,400 doubles, one per pixel.
- **Output file:** 5 doubles, all `0.0` except a `1.0` in the position for the right finger count. For example, `3_2.bin` is `0, 0, 1, 0, 0`.
- **Weights file:** the number of nodes in each layer as ints, then every weight as a double, layer by layer.

## Running it

You need Java 14 or newer.

Compile:

```bash
javac -encoding UTF-8 Project6.java
```

The `-encoding UTF-8` matters because some variable names use Greek letters (λ, Θ, ψ).

### Train

```bash
java Project6
```

This reads `config.txt`, trains on the 25 training photos, and saves the weights to `savedWeights.bin`. It prints the average error every 100 iterations and saves the weights each time, so you can stop training whenever you like and keep the progress. The trained weights file is about 82 MB, which is why it isn't included here.

### Test on the held-out photos

Copy `config.txt` to a new file such as `test.txt`, and change these lines:

```
isTraining = false
weightLoading = 2
weightLoadingFileName = savedWeights.bin
numberOfTestCases = 5
yStart = 6
yEnd = 6
```

Then run it with that config:

```bash
java Project6 test.txt
```

For each test photo it prints the expected answer, the network's five outputs, and the error. The highest output is the network's guess.

## Config reference

| Setting | What it does |
|---|---|
| `layerSizes` | Nodes in each layer, input first, separated by commas |
| `isTraining` | `true` to train, `false` to only run the network |
| `runAfterTraining` | After training, also run the network on the training cases |
| `keepAlive` | Print progress and save weights every this many iterations (`0` turns it off) |
| `lambda` | Learning rate |
| `errorThreshold` | Stop training once the average error falls below this |
| `maxIterations` | Stop training after this many passes over the data |
| `weightLoading` | Starting weights: `0` hard-coded, `1` random, `2` loaded from a file |
| `minWeight`, `maxWeight` | Range for random starting weights |
| `runWithTable` | Run on the full set of cases rather than a single input |
| `numberOfTestCases` | How many cases there are (must match the files read) |
| `printWeights` | Print every weight at the end (very long for the image network) |
| `saveWeights` | Save weights when training finishes |
| `weightLoadingFileName`, `weightSavingFileName` | Weights files to load from and save to |
| `readFromFolders` | Read cases from `x_y.bin` files in folders instead of text files |
| `inputsFolder`, `outputsFolder` | Folders holding the input and output files |
| `xStart`, `xEnd`, `yStart`, `yEnd` | Which `x_y.bin` files to read |
| `tableInPath`, `tableOutPath` | Text files of inputs and outputs, used when `readFromFolders` is `false` |
| `runningInputs` | Text file with a single input, used when `runWithTable` is `false` |

The text-file options let you use the same program on small problems such as logic gates. Write the inputs and expected outputs as whitespace-separated numbers, one case after another.

## How it works

**Forward pass.** Each node adds up every value in the layer before it, multiplied by the weight of its connection, then passes the sum through the sigmoid function, 1 / (1 + e<sup>−x</sup>). The output layer's five values are the network's answer.

**Error.** For each case, the error is half the sum of the squared differences between the outputs and the correct answer. Training stops when the average error over all cases drops below `errorThreshold`, or after `maxIterations` passes.

**Backpropagation.** After each case, the network works backwards from the output layer. It finds how much each node contributed to the error and nudges every weight in the direction that reduces it, scaled by the learning rate `lambda`.

**Getting it to generalize.** Smaller hidden layers learned the training photos but got new photos wrong: they memorized instead of learning. The final settings are hidden layers of 100 and 40 nodes, a learning rate of 0.65, and random starting weights between −1.5 and 1.5.
