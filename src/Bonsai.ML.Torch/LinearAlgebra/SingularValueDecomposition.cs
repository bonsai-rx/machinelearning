using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.LinearAlgebra;

/// <summary>
/// Represents an operator that computes the singular value decomposition (SVD) of a matrix.
/// </summary>
[Combinator]
[Description("Computes the singular value decomposition (SVD) of a matrix.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class SingularValueDecomposition
{
    /// <summary>
    /// Gets or sets a value indicating whether the full or the reduced SVD is computed.
    /// </summary>
    /// <remarks>
    /// True to compute the full SVD, in which the vector matrices U and Vh may be padded with extra
    /// columns/rows to make them square and unitary; otherwise the reduced SVD is computed, in which
    /// U and Vh have only the minimum number of columns/rows.
    /// </remarks>
    [Description("True to compute the full SVD; otherwise the reduced SVD is computed.")]
    public bool FullMatrices { get; set; } = true;

    /// <summary>
    /// Computes the singular value decomposition (SVD) of a matrix.
    /// </summary>
    public IObservable<SingularValueDecompositionResult> Process(IObservable<Tensor> source)
    {
        return source.Select(tensor => new SingularValueDecompositionResult(linalg.svd(tensor, fullMatrices: FullMatrices)));
    }
}
