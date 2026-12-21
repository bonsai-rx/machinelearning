using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.LinearAlgebra;

/// <summary>
/// Represents an operator that computes the solution X to the system tensordot(A, X) = B.
/// </summary>
[Combinator]
[Description("Computes the solution X to the system tensordot(A, X) = B.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class TensorSolve
{
    /// <summary>
    /// Gets or sets the dimensions of the first tensor to be moved. If not specified, no dimensions are moved.
    /// </summary>
    [TypeConverter(typeof(UnidimensionalArrayConverter))]
    [Description("The dimensions of the first tensor to be moved. If not specified, no dimensions are moved.")]
    public long[] Dimensions { get; set; } = [];

    /// <summary>
    /// Computes the solution X to the system tensordot(A, X) = B.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.tensorsolve(value.Item1, value.Item2, Dimensions));
    }
}
