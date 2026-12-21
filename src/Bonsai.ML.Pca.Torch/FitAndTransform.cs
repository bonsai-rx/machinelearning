using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Pca.Torch;

/// <summary>
/// Represents an operator that fits a PCA model to the input data and transforms it.
/// </summary>
/// <remarks>
/// Online models update their current state with each fit; offline models are refitted from scratch for each batch of data.
/// </remarks>
[Combinator]
[Description("Fits a PCA model to the input data and transforms it.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class FitAndTransform
{
    /// <summary>
    /// Fits a PCA model to the input data and transforms it.
    /// </summary>
    /// <typeparam name="T">The type of the PCA model.</typeparam>
    /// <param name="source">
    /// A sequence of pairs of a PCA model and the data to fit and transform, a 2D tensor with
    /// shape (samples x features).
    /// </param>
    /// <returns>
    /// A sequence of pairs of the PCA model and the transformed data, a 2D tensor with shape
    /// (samples x components).
    /// </returns>
    public IObservable<Tuple<T, Tensor>> Process<T>(IObservable<Tuple<T, Tensor>> source) where T : PcaBaseModel
    {
        return source.Select(value => Tuple.Create(value.Item1, value.Item1.FitAndTransform(value.Item2)));
    }

    /// <summary>
    /// Fits a PCA model to the input data and transforms it.
    /// </summary>
    /// <typeparam name="T">The type of the PCA model.</typeparam>
    /// <param name="source">
    /// A sequence of pairs of a PCA model and the data to fit and transform, a 2D tensor with
    /// shape (samples x features).
    /// </param>
    /// <returns>
    /// A sequence of pairs of the PCA model and the transformed data, a 2D tensor with shape
    /// (samples x components).
    /// </returns>
    public IObservable<Tuple<Tensor, T>> Process<T>(IObservable<Tuple<Tensor, T>> source) where T : PcaBaseModel
    {
        return source.Select(value => Tuple.Create(value.Item2.FitAndTransform(value.Item1), value.Item2));
    }
}
