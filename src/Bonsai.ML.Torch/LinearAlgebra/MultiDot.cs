using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.LinearAlgebra;

/// <summary>
/// Represents an operator that performs matrix multiplication of 2 or more tensors, choosing the
/// order that needs the fewest operations.
/// </summary>
/// <remarks>
/// Every tensor in the input sequence must be 2D, except for the first or last tensor which may be
/// 1D. If the first tensor is 1D, it is treated as a row vector and if the last tensor is 1D, it is
/// treated as a column vector. The output will be 2D if both the first and last tensors are 2D,
/// otherwise the output will be 1D.
/// </remarks>
[Combinator]
[Description("Performs matrix multiplication of 2 or more tensors, choosing the order that needs the fewest operations.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class MultiDot
{
    /// <summary>
    /// Performs optimized matrix multiplication of 2 tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.multi_dot([value.Item1, value.Item2]));
    }

    /// <summary>
    /// Performs optimized matrix multiplication of 3 tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.multi_dot([value.Item1, value.Item2, value.Item3]));
    }

    /// <summary>
    /// Performs optimized matrix multiplication of 4 tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor, Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.multi_dot([value.Item1, value.Item2, value.Item3, value.Item4]));
    }

    /// <summary>
    /// Performs optimized matrix multiplication of 5 tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor, Tensor, Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.multi_dot([value.Item1, value.Item2, value.Item3, value.Item4, value.Item5]));
    }

    /// <summary>
    /// Performs optimized matrix multiplication of 6 tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.multi_dot([value.Item1, value.Item2, value.Item3, value.Item4, value.Item5, value.Item6]));
    }

    /// <summary>
    /// Performs optimized matrix multiplication of 7 tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.multi_dot([value.Item1, value.Item2, value.Item3, value.Item4, value.Item5, value.Item6, value.Item7]));
    }

    /// <summary>
    /// Performs optimized matrix multiplication of an enumerable of tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<IEnumerable<Tensor>> source)
    {
        return source.Select(value =>
        {
            Tensor[] tensors = [.. value];
            if (tensors.Length < 2)
                throw new ArgumentException("At least two tensors are required for matrix multiplication.");

            return linalg.multi_dot(tensors);
        });
    }
}
