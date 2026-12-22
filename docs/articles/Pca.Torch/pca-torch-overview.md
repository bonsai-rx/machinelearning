# Bonsai.ML.Pca.Torch - Overview

The `Bonsai.ML.Pca.Torch` package provides principal component analysis (PCA) for reducing the dimensionality of data in Bonsai. It is built on the `Bonsai.ML.Torch` package and includes a standard batch model, a probabilistic model, and two online models which are updated incrementally as data arrives.

## Installation Guide

Install the `Bonsai.ML.Pca.Torch` package from the Bonsai package manager. The package depends on `Bonsai.ML.Torch`, so you will also need to follow the [instructions for setting up the Bonsai.ML.Torch package](../Torch/torch-overview.md) for running on the CPU or GPU.

## Bonsai Implementation

The following workflow showcases the core functionality of the `Bonsai.ML.Pca.Torch` package.

:::workflow
![PCA Implementation](~/workflows/PcaImplementation.bonsai)
:::

The `CreatePca` operator creates a new unfitted model each time it is subscribed to, and disposes of the model when the subscription ends. Here the model is shared with the rest of the workflow through a `BehaviorSubject` called `PcaModel`, so that every branch works with the same model. Every other operator in the package takes a pair of the model and a tensor of data, in either order, which is why the data is combined with the model using `WithLatestFrom` before each step.

The `Fit` operator fits the model to the `TrainingData` and passes the pair through once the model has been fitted. The `Transform` operator projects `Data` onto the components of the fitted model, and the `Reconstruct` operator maps the transformed data back into the original feature space. A model must be fitted before it can transform or reconstruct data.

## Data Format

Data is passed to the model as a 2D tensor with the shape (samples x features). A single observation is a tensor with the shape (1 x features). The data is converted to the data type of the model, which is set by the `Type` property, before it is used.

| Operator | Input | Output |
| --- | --- | --- |
| `Fit` | Model and data (samples x features) | The same pair, once the model is fitted |
| `Transform` | Model and data (samples x features) | Transformed data (samples x components) |
| `FitAndTransform` | Model and data (samples x features) | Model and transformed data (samples x components) |
| `Reconstruct` | Model and transformed data (samples x components) | Reconstructed data (samples x features) |

## Model Types

The `ModelType` property of the `CreatePca` operator selects the model. The properties of the selected model appear on the operator, and the output of the operator has the type of the selected model. The properties are copied to the model when it is created, so a change made while the workflow is running takes effect the next time the workflow starts. All models have a `NumComponents` property, which is the number of principal components kept by the model and cannot be greater than the number of features.

### Pca

The standard model computes the principal components from the singular value decomposition of the centered data. Each call to `Fit` replaces the fitted model, so the data is passed as a single batch containing at least as many samples as components. After fitting, the model provides the `Components`, the `Mean` of the data and the `SingularValues` of the kept components.

### ProbabilisticPca

The probabilistic model describes the data as a linear combination of latent variables plus isotropic Gaussian noise, and is fitted to a batch of data with the expectation maximization (EM) algorithm. The `Iterations` property sets the maximum number of EM iterations, and fitting stops early when the weights and the noise variance both change by less than the `Tolerance` between iterations. The `InitialVariance` property is the starting value of the noise variance.

After fitting, the `Variance` of the model is the estimated variance of the noise and `LogLikelihood` holds the log likelihood at each iteration. Transforming data returns the posterior mean of the latent variables.

### OnlinePcaGha

This model updates the components with one step of the generalized Hebbian algorithm (GHA) each time it is fitted, so it can follow a stream of data without storing it. Each call to `Fit` or `FitAndTransform` takes a batch of one or more samples. The `LearningRate` is relative to the total variance of the data seen so far, so it does not need to be adjusted to the scale of the data.

### OnlineProbabilisticPca

This model fits the probabilistic model with a stochastic online EM algorithm, updating its estimate with each batch of data. The size of each update is set by one of two properties, and only one of them can be specified:

- `Rho` is a constant learning rate in the range (0, 1). A constant rate keeps adapting to the data, which suits data whose structure changes over time.
- `Kappa` is the exponent of a decaying learning rate in the range (0.5, 1]. The rate decreases with each update, so the model converges on data whose structure is fixed. The `SampleOffset` property starts the schedule further along, which makes the first updates smaller.

The first batch of data initializes the mean, and the `InitialVariance` should be of the same order as the variance of the data. The components span the principal subspace but are only aligned to the principal axes when the `ReorthogonalizePeriod` property is set, which is the number of updates between reorthogonalization steps.

## Fitting Online

The online models are fitted from a stream by sending each new batch of data to the `FitAndTransform` operator, which updates the model and transforms the same batch in a single step. The number of components, the number of features, the data type and the device of an online model cannot be changed once it has been fitted.

The models which are initialized randomly have a `Generator` property, which accepts a random number generator created by the `CreateGenerator` operator of the `Bonsai.ML.Torch` package. Setting the seed of the generator makes the result of fitting reproducible.

## Reading the Fitted Model

The fitted values of a model are properties of the model itself, so they can be selected from the model with a `MemberSelector`. The `NumFeatures` property has no value until the model has been fitted. The `Components` of every model are a tensor with the shape (features x components), with one column for each component.

## Running on the GPU

A model operates on the device of the data it is fitted to unless its `Device` property is set. To run on the GPU, create the data on the GPU or move it there with the `ToDevice` operator, as described in the [Bonsai.ML.Torch overview](../Torch/torch-overview.md).

## Further Examples

The [Examples](~/examples/README.md) tab contains complete workflows for the package under the Principal Component Analysis (PCA) section, including batch and online fitting of images, tracking a rotating axis, estimating the noise level with probabilistic PCA and online PCA of neural population activity.
