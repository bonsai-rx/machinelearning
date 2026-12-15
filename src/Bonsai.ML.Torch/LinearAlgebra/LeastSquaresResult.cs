using static TorchSharp.torch;

namespace Bonsai.ML.Torch.LinearAlgebra;

/// <summary>
/// Represents the result of solving of linear equations using the least squares method.
/// </summary>
/// <remarks>
/// Which members are computed depends on the backend driver. TorchSharp does not expose the driver,
/// so the default for the device is used. On the CPU, <see cref="Residuals"/> and
/// <see cref="SingularValues"/> are empty tensors. On CUDA, <see cref="Rank"/> and
/// <see cref="SingularValues"/> are empty tensors.
/// </remarks>
public readonly struct LeastSquaresResult((
    Tensor solution,
    Tensor residuals,
    Tensor rank,
    Tensor singularValues
) result)
{
    /// <summary>
    /// Gets the solution to the system of equations.
    /// </summary>
    public Tensor Solution => result.solution;

    /// <summary>
    /// Gets the residual error.
    /// </summary>
    public Tensor Residuals => result.residuals;

    /// <summary>
    /// Gets the effective rank of the first input matrix.
    /// </summary>
    public Tensor Rank => result.rank;

    /// <summary>
    /// Gets the singular values of the first input matrix.
    /// </summary>
    public Tensor SingularValues => result.singularValues;
}
