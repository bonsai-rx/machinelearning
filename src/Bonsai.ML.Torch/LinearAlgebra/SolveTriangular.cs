using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.LinearAlgebra;

/// <summary>
/// Represents an operator that computes the solution to a triangular system of linear equations
/// with a unique solution.
/// </summary>
[Combinator]
[Description("Computes the solution to a triangular system of linear equations with a unique solution.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class SolveTriangular
{
    /// <summary>
    /// Gets or sets a value indicating whether the first matrix is upper triangular.
    /// </summary>
    /// <remarks>
    /// True to treat the first matrix as upper triangular; otherwise it is treated as lower
    /// triangular.
    /// </remarks>
    [Description("True to treat the first matrix as upper triangular; otherwise it is treated as lower triangular.")]
    public bool Upper { get; set; } = true;

    /// <summary>
    /// Gets or sets a value indicating whether the system is solved with the first matrix on the
    /// left (AX = B) or on the right (XA = B).
    /// </summary>
    /// <remarks>
    /// True to solve the system with the first matrix on the left (AX = B); otherwise it is solved
    /// with the first matrix on the right (XA = B).
    /// </remarks>
    [Description("True to solve AX = B, with the first matrix on the left; otherwise XA = B is solved.")]
    public bool Left { get; set; } = true;

    /// <summary>
    /// Gets or sets a value indicating whether the first matrix has a unit diagonal, i.e., all
    /// diagonal elements are assumed to be 1.
    /// </summary>
    /// <remarks>
    /// True to assume that all diagonal elements of the first matrix are 1; otherwise the diagonal
    /// elements are used as-is.
    /// </remarks>
    [Description("True to assume that all diagonal elements of the first matrix are 1; otherwise they are used as-is.")]
    public bool UnitDiagonal { get; set; }

    /// <summary>
    /// Computes the solution to a triangular system of linear equations for each pair of input
    /// tensors.
    /// </summary>
    public IObservable<Tensor> Process(IObservable<Tuple<Tensor, Tensor>> source)
    {
        return source.Select(value => linalg.solve_triangular(value.Item1, value.Item2, upper: Upper, left: Left, unitriangular: UnitDiagonal));
    }
}
