# Gradient descent and learning rate

Gradient descent minimizes a differentiable objective by repeatedly moving its parameters in the direction of the negative gradient. The gradient points toward the direction of steepest local increase. The learning rate scales the update. A rate that is too small can make progress slow, and a rate that is too large can cause the objective to increase or the iterates to diverge.

For the objective f(x) = x², the derivative is 2x. Starting at x = 3 with a learning rate of 0.1 gives the update 3 - 0.1 × 6 = 2.4. The objective falls from 9 to 5.76 in this step.

Stochastic gradient descent (SGD) estimates a gradient from a random example or batch. Its updates are noisier than full-batch updates and can be cheaper to compute. A minibatch averages gradients from a subset of the training data.
