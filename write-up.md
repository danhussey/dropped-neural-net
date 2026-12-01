# I Dropped a Neural Net

I decided to take on Jane Street’s [*I Dropped a Neural Net* puzzle](https://huggingface.co/spaces/jane-street/droppedaneuralnet) after remembering and then looking up the solution to a previous problem from them that I attempted but couldn’t solve.

It turned out that I’d actually gotten pretty close, and the final step was really more just a brute-force search. That encouraged me to give another one a try, starting from scratch without looking at previous answers and seeing if I could solve it.

This was all done with ChatGPT 6.1 Terra on medium thinking as my coding agent and thinking partner. This piece has been written by myself.

The puzzle was that there was a machine learning model that had been dropped, and all the layers had been jumbled up in their order. We needed to put them back together again.

The weights were still intact, and we also had the input data, the predictions from the full model, and the true target variable values, alongside the source code, which was written in PyTorch. That source code told us what the structure of each of the layers was.

It turned out to be a network of linear layers with ReLU activations and a residual stream structure. Here’s the forward pass for one residual block. [Jane Street’s original PyTorch code](https://huggingface.co/spaces/jane-street/droppedaneuralnet/blob/main/app.py#L126-L147)

```python
def forward(self, x):
    residual = x
    x = self.inp(x)
    x = self.activation(x)
    x = self.out(x)
    return residual + x
```

Looking at the pieces, there were 96 linear layers in 48 residual blocks, plus one final linear layer. Each block projected from 48 dimensions up to 96 and back down to 48. The final layer mapped 48 dimensions to one output. [Puzzle data and weights](https://huggingface.co/spaces/jane-street/droppedaneuralnet/resolve/main/historical_data_and_pieces.zip) We had to give back the indexes of all the pieces in the original, unscrambled network order.

## Pairing the layers

In order to get a first handle on the problem, I decided to tackle pairing the layers. After an initial data exploration, it was clear from the dimensions of the layers that the network had pairs. They looked like they were up-projecting and down-projecting activations.

That created two subproblems: finding the pairs, and then ordering the pairs.

In order to find the pairs, I followed an intuition that there would be some kind of relationship between the weights of sequential layers in the network that we could detect.

This intuition came from two things. Firstly, the assumption that the network was trained using backpropagation, which calculates gradients backwards from the error signal created at the end of the network. Maybe the sequential nature of this process could potentially leave some kind of relationship between proximate layers, or sequential layers. That was the intuition.

And secondly, that this was a network with a residual stream, which I’ll touch on a bit more in a moment.

My general intuition of residual networks is that each residual block ends up making some kind of alteration on the residual stream and then passing it on, adding it to that stream. And often they work in different dimensions or focus their changes along certain dimensions.

So that was another intuition I had: because of that, an up-projection and a down-projection, or a combination of changes, would potentially have some relationship.

I wouldn’t expect the down-projection to just be an inverse of the up-projection. But if they’re trained together, maybe a delta flows downstream that we can detect.

In order to find potential pairings, we calculated similarity metrics between each up-projection and each of the down-projections. For each potential pair, we compared each row of the up-projection with the corresponding column of the down-projection using cosine similarity, and then averaged those similarities.

That gave us a 48 × 48 similarity matrix with a score for every possible up- and down-projection pairing. Each score averaged 96 cosine similarities, one for each of the hidden units in that layer.

![Cosine similarity matrices in shuffled piece-index order and with the strongest matches aligned](layer-similarity.png)

*Here’s the similarity matrix produced by calculating the cosine similarity between each up-projection and each down-projection. For each potential pair, we calculated 96 similarities (one for each hidden unit) and averaged them. Alongside it is the same matrix with the down-projection indexes arranged so that the strongest matches line up. The related pairs are much stronger in the negative direction and stand out clearly.*

The matches stood out quite strongly. The average score for the 48 strongly matched pairs was approximately **−0.317**, while the average for the other combinations was approximately **−0.003**.

The cosine similarities between what we assumed were the paired layers were actually negative, which surprised me initially.

I guess it makes sense that they’re negatively correlated in that, in a stable residual network, layers are making some change to the residual stream in a higher dimension, then returning it back to the lower dimensionality with some changes, but generally stable and similar to its original state. Potentially, this could contribute to the negative correlation.

This is kind of just me riffing here, though. Hyunwoo Park gives a related explanation if the block preserves the size of small perturbations on average and each ReLU unit is active on half the inputs. Under those assumptions, the sum of the diagonal entries of the product of the down- and up-projection matrices is negative. That’s related to the cosine similarities we measured. [Appendix B of Park’s paper](https://arxiv.org/html/2602.19845#A2)

I was glad to find a strong signal of layer pairings because that reduced the search space down quite a lot, although we still had to find the order.

## Finding the order

So now we had the pairs, but not the order. The search space was still huge, though. We had something like **48! potential permutations** to search through, which we wouldn’t be able to brute-force.

So we needed to use some other signal or clue to reduce this search space down, or find a way to order them.

One thing I found interesting was that Jane Street had given us the predictions from the true model alongside the true value in each of the examples. We had 10,000 examples of what the network would end up outputting in the true order.

That seemed unusual to me. It’s usually not something you get in a normal dataset, and that suggested to me that it might be a good place to focus the next piece of analysis.

What that told me was that we could create a kind of error signal between our ordering and the true ordering if we ran an inference pass through our reconstructed network. We used mean squared error against the recorded predictions, the `pred` column.

This led me to investigate ways that we could use the error signal to permute the layer order and see if we could reduce the error down to zero, which would indicate that we’d found the original ordering of the network.

We started off with some small experiments, seeing how much changing the order of the layers made a difference to the error between our network and the true network. We ran examples through our reconstructed network, creating output values that we could compare to the examples’ recorded true network output values.

We found that some changes made large differences in the error and some changes made small differences. This didn’t really tell us too much other than that there was some signal. It wasn’t a guarantee that a large drop in error meant that a layer had moved into its original position.

## Local optima and simulated annealing

We first trained a soft ordering and extracted a permutation from it. Hill climbing and a few restarts improved that order, but the search still got stuck in local minima when we swapped whole residual blocks.

That was when I got ChatGPT to search for optimization methods specialized for this type of problem: finding permutations using an error signal. It came back with Gumbel-Sinkhorn, a method for soft permutation search, and simulated annealing. [The Gumbel-Sinkhorn paper](https://arxiv.org/abs/1802.08665)

I got ChatGPT to run both. The Gumbel-Sinkhorn run didn’t improve the actual ordering we already had. I don’t know exactly why that was. We only tried one set of settings. Simulated annealing was the method that ended up working.

Simulated annealing is an interesting one that makes more intuitive sense to me. It takes inspiration from metallurgy, where metal is heated and then allowed to cool.

How it applies that idea in optimization is that it allows the error to increase sometimes when perturbing the current solution. When the simulated temperature is high, the search is more willing to accept worse solutions. As the temperature reduces over time, it becomes less willing to do so, allowing it to make smaller jumps over smaller hills.

![Illustration of simulated annealing as the cost changes over iterations](simulated-annealing.png)

*Here’s a nice visual that I found which explains the basic idea of simulated annealing, where local minima are overcome by accepting a cost increase per perturbation iteration, at a probability that reduces as the temperature decreases towards zero.* [Source: Jatin Pandya’s project page](https://jatinp101.github.io/projects/timeTabling).

It’s not guaranteed to find a solution. In our case, it started from the best ordering we’d already found. After 6,000 proposed changes and then another 5,583 in a lower-temperature run, it found the correct permutation.

![Animated prediction error during annealing on a linear scale, with a dotted marker at 6,000 proposals](prediction-error-during-annealing.gif)

The error went to effectively zero, approximately 2.1 × 10⁻¹⁴ on 1,000 separate examples. We were then able to check the hash of the permutation against the hash in [Jane Street’s published checker](https://huggingface.co/spaces/jane-street/droppedaneuralnet/blob/main/app.py), and it matched.

## Some thoughts afterwards

This was only the second time I’d attempted one of Jane Street’s neural network archaeology problems. The first one was the problem where we had to find the two words that would result in a neural network outputting the number one, with nothing other than the weights and structure of the network available to us. Jane Street later published [a write-up of that problem](https://blog.janestreet.com/can-you-reverse-engineer-our-neural-network/).

The general idea I’m getting from these is that you’re really trying to reduce the search space down, especially in the beginning. Once you’ve done some search-space reduction, if you can brute-force it, then you can do that. Otherwise, you can potentially use optimization methods to do some kind of intelligent search, if you have a signal to optimize over.

Another thing I’ve noticed is that I’m not going to know all of the methods needed to solve these problems off the cuff. The reason I went searching for optimization methods for permutations was that I didn’t really know how to get past the local-minimum problem, or whether there were better ways of doing it.

I remember reading an interview with a Kaggle grandmaster about how he solved problems, and being surprised that a lot of it was about finding the literature and the current methods used to solve the type of problem he’d been given. Once I was satisfied here that the kind of problem we’d ended up with was optimizing a permutation using an error signal, I felt comfortable looking for methods that could do that.

All in all, this was really fun. I was happy to get it done while feeling like the direction and the things I picked up on were the clues we followed. It was interesting that I’m not sure how useful ChatGPT’s ideas were in general, except for the cosine similarity: it picked the similarity metric, and that was useful. But yeah, it was just a fun problem, and I’ll probably be doing more.
