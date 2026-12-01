# I Dropped a Neural Net

A readable replay of the solution to [Jane Street’s shuffled neural network puzzle](https://huggingface.co/spaces/jane-street/droppedaneuralnet). Read the [write-up](write-up.md) here or [on Bear Blog](https://danhussey.bearblog.dev/i-dropped-a-neural-net/).

For each candidate up/down pair, the solver averages cosine similarity over corresponding hidden units. The most negative scores identify 48 distinct blocks. It then runs two phases of simulated annealing over block permutations, scoring each order by mean squared error against the original model’s recorded predictions.

The search starts from `start_order.json`, the saved block order produced by the earlier soft-order and hill-climbing experiments. That checkpoint stores only the up-projection indexes. The solver recomputes the down-projection partners from the weights and uses the published hash to verify the final permutation.

## Run it

Use Python 3.10 or later. Download and extract [Jane Street’s puzzle archive](https://huggingface.co/spaces/jane-street/droppedaneuralnet/resolve/main/historical_data_and_pieces.zip). Pass the directory containing `pieces/` and `historical_data.csv`.

```sh
python -m pip install -r requirements.txt
python solve.py /path/to/extracted-archive
```

The original run used PyTorch 2.1.1 on macOS ARM64. The script reports training and held-out mean squared error, prints the 97-piece permutation, and checks it against the hash in [Jane Street’s original checker](https://huggingface.co/spaces/jane-street/droppedaneuralnet/blob/main/app.py#L92-L107). Floating-point differences across systems can change the search path.
