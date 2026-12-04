using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents the device and data type of a module.
/// </summary>
public class ModuleAttributes
{
    internal ModuleAttributes(Device device, ScalarType type)
    {
        Device = device;
        Type = type;
    }

    /// <summary>
    /// Gets the device of the module.
    /// </summary>
    public Device Device { get; }

    /// <summary>
    /// Gets the data type of the floating point parameters and buffers of the module.
    /// </summary>
    public ScalarType Type { get; }
}
