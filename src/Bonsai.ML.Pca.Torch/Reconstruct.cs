using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Pca.Torch;

/// <summary>
/// Represents an operator that reconstructs the input data from transformed data using a PCA model.
/// </summary>
[Combinator]
[Description("Reconstructs the input data from transformed data using a PCA model.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class Reconstruct
{
    /// <summary>
    /// Reconstructs the input data from transformed data using a PCA model.
    /// </summary>
    /// <typeparam name="T">The type of the PCA model.</typeparam>
    /// <param name="source">
    /// A sequence of pairs of a PCA model and the transformed data, a 2D tensor with shape
    /// (samples x components).
    /// </param>
    /// <returns>
    /// A sequence of the reconstructed data, 2D tensors with shape (samples x features).
    /// </returns>
    public IObservable<Tensor> Process<T>(IObservable<Tuple<T, Tensor>> source) where T : PcaBaseModel
    {
        return source.Select(value => value.Item1.Reconstruct(value.Item2));
    }

    /// <summary>
    /// Reconstructs the input data from transformed data using a PCA model.
    /// </summary>
    /// <typeparam name="T">The type of the PCA model.</typeparam>
    /// <param name="source">
    /// A sequence of pairs of a PCA model and the transformed data, a 2D tensor with shape
    /// (samples x components).
    /// </param>
    /// <returns>
    /// A sequence of the reconstructed data, 2D tensors with shape (samples x features).
    /// </returns>
    public IObservable<Tensor> Process<T>(IObservable<Tuple<Tensor, T>> source) where T : PcaBaseModel
    {
        return source.Select(value => value.Item2.Reconstruct(value.Item1));
    }
}
