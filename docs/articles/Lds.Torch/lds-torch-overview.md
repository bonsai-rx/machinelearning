# Bonsai.ML.Lds.Torch - Overview

The `Bonsai.ML.Lds.Torch` package provides an implementation of the Kalman filter, Rauch-Tung-Striebel (RTS) smoother, expectation maximization (EM) algorithm, and stochastic subspace identification, developed for online filtering, smoothing, and parameter estimation from data streams in Bonsai using the `Bonsai.ML.Torch` package. The package runs entirely in Bonsai and does not require Python.

## Installation Guide

Install the `Bonsai.ML.Lds.Torch` package from the Bonsai package manager. Install the `Bonsai.ML.Lds.Torch.Design` package as well to get the visualizers for the package.

The package depends on `Bonsai.ML.Torch`, so you will also need to follow the [instructions for setting up the Bonsai.ML.Torch package](../Torch/torch-overview.md) for running on the CPU or GPU.

## Model

The package models the data as a linear Gaussian dynamical system, in which a latent state $x_t$ evolves linearly over time and each observation $y_t$ is a linear function of the state:

$$
x_t = A x_{t-1} + b + w_t, \quad w_t \sim \mathcal{N}(0, Q)
$$

$$
y_t = C x_t + d + v_t, \quad v_t \sim \mathcal{N}(0, R)
$$

The initial state is Gaussian with mean $m_0$ and covariance $V_0$. The parameters of the model correspond to the following properties. On the `CreateKalmanFilter` operator, the two noise covariances are named `ProcessNoiseVariance` and `MeasurementNoiseVariance`.

| Parameter | Property | Default |
| --- | --- | --- |
| $A$ | `TransitionMatrix` | Identity matrix |
| $C$ | `MeasurementFunction` | Identity matrix |
| $Q$ | `ProcessNoiseCovariance` | Variance of 1 for every state |
| $R$ | `MeasurementNoiseCovariance` | Variance of 1 for every observation |
| $m_0$ | `InitialMean` | Zero |
| $V_0$ | `InitialCovariance` | Identity matrix |
| $b$ | `StateOffset` | No offset |
| $d$ | `ObservationOffset` | No offset |

## Bonsai Implementation

The following workflow showcases the core functionality of the `Bonsai.ML.Lds.Torch` package.

:::workflow
![Kalman Filter Implementation](~/workflows/KalmanFilterTorchImplementation.bonsai)
:::

The top branch estimates the parameters of a model from a batch of `TrainingData`. The `ExpectationMaximization` operator emits a result after each iteration, so the results are filtered to keep the one for which `Finished` is true. The `Parameters` of that result are passed to the `CreateKalmanFilter` operator, which creates the model and shares it through a `BehaviorSubject` called `KalmanFilter`.

The bottom branch infers the latent state online. The model is mapped to the `Model` property of the `Filter` operator, which updates its estimate of the state with each new `Observation`.

## Data Format

Observations are passed as tensors with time along the first dimension and observations along the second, so a batch has the shape (time x observations) and a single observation has the shape (1 x observations). The state estimates have the same layout, with a mean of shape (time x states) and a covariance of shape (time x states x states).

## Creating a Model

The `CreateKalmanFilter` operator creates a model from the parameters set on its properties, where each parameter is written as a tensor using Python-like syntax, such as `[[1, 0], [0, 1]]`. The noise covariances can be given as a matrix or as a single value used as the variance of every state or observation. Parameters which are not specified take the default values listed above, and the `NumStates` and `NumObservations` properties are only needed when they cannot be inferred from the parameters.

When the operator receives a sequence of `KalmanFilterParameters`, it creates a model from those parameters instead. Parameters come from one of the following operators.

- `CreateKalmanFilterParameters` creates the parameters without creating a model, which is how an initial estimate is provided to the EM algorithm.
- `ExpectationMaximization` and `StochasticSubspaceIdentification` estimate the parameters from data.
- `LoadKalmanFilterParameters` reads parameters saved by `SaveKalmanFilterParameters`, which writes one file for each parameter into a folder.

The `UpdateKalmanFilterParameters` operator replaces the parameters of an existing model, which allows a model to keep filtering while its parameters are estimated again.

## Estimating Parameters

### Expectation Maximization

The `ExpectationMaximization` operator takes a batch of observations and iteratively improves the parameters of the model to increase the likelihood of the data. The estimate starts from the parameters mapped to the `ModelParameters` property. If no parameters are provided, it starts from the default parameters with the number of states given by `NumStates`.

The algorithm runs for `MaxIterations` iterations, or until the log likelihood improves by less than the `Tolerance`. Each of the `Estimate` properties selects whether one parameter is estimated or kept at its initial value. The offsets are not estimated by default.

The algorithm runs in the background and the operator emits an `ExpectationMaximizationResult` after each iteration, containing the `LogLikelihood` after each iteration so far, the current `Parameters` and whether the algorithm has `Finished`. When `Verbose` is enabled, the log likelihood of each iteration is also printed to the console.

### Stochastic Subspace Identification

The `StochasticSubspaceIdentification` operator estimates the parameters directly from the covariance between past and future observations, without iterating. The `MaxLag` property is the largest time lag considered. The number of states of the model is the number of singular values which are larger than the `Threshold`, taken as a fraction of the largest singular value, up to the `TargetNumStates`. The result contains the `Parameters`, the `SingularValues`, and the number of `EffectiveStates` of the model.

Subspace identification is fast and does not depend on an initial estimate, which makes its result a good starting point for the EM algorithm.

## Inferring the State

The `Filter` operator applies the Kalman filter to each tensor of observations it receives and emits a `FilteredState`. The model keeps its estimate of the state between observations, so observations can be filtered one at a time as they arrive or in batches. The `FilteredState` contains the `PredictedState`, which is the estimate before the observation is taken into account, and the `UpdatedState`, which is the estimate after. The `Mean` and `Covariance` of the result are those of the updated state.

The `Smooth` operator applies the RTS smoother to a `FilteredState`. Smoothing runs backwards through the time points of a filtered batch and revises each estimate using the observations which came after it, so it applies to a batch and not to a single observation.

The `Orthogonalize` operator projects the mean and covariance of a state onto the orthogonal directions of the measurement function, ordered from the largest singular value to the smallest. This gives the latent states a consistent orientation, which is otherwise arbitrary in a model estimated from data.

## Visualizers

The `Bonsai.ML.Lds.Torch.Design` package adds two visualizers. The state visualizer plots the mean of each state over time with a band showing its uncertainty, and is available on operators which emit a `FilteredState` or a `LinearDynamicalSystemState`. The expectation maximization visualizer plots the log likelihood of each iteration, and is available on the `ExpectationMaximization` operator.

## Further Examples

The [Examples](~/examples/README.md) tab contains complete workflows for the package under the Neural Latents section of Linear Dynamical Systems, including estimating parameters from recorded neural activity, filtering online with saved parameters, and initializing the EM algorithm with subspace identification.
