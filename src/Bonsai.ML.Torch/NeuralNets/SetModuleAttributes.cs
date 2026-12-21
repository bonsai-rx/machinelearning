using System;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Xml.Serialization;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that sets the device and data type of the module whose workflow contains the operator, and emits the device and data type of the module.
/// </summary>
/// <remarks>
/// <para>
/// The module is moved to the specified device and data type when it is created, together with every child module, parameter and buffer it has at that moment. Tensors which are not registered on the module, components registered after the module is created and the inputs of the module are not moved.
/// </para>
/// <para>
/// The output can be mapped to the properties of the operators inside the workflow which create or move such tensors. It is emitted each time the workflow is subscribed to, which includes each time the module is moved after it is created. A device or data type which was neither specified nor set by moving the module is reported as the default device or the default data type.
/// </para>
/// <para>
/// A module created inside the workflow of another module is also moved together with that module, to the device and data type specified for it.
/// </para>
/// </remarks>
[Combinator]
[ResetCombinator]
[Description("Sets the device and data type of the module whose workflow contains the operator, and emits the device and data type of the module.")]
[WorkflowElementCategory(ElementCategory.Combinator)]
public class SetModuleAttributes
{
    /// <summary>
    /// Gets or sets the desired device of the module. If not specified, the components of the module stay on the device they were created on.
    /// </summary>
    [XmlIgnore]
    [Description("The desired device of the module.")]
    public Device Device { get; set; } = null;

    /// <summary>
    /// Gets or sets the desired data type of the floating point parameters and buffers of the module. If not specified, they keep the data type they were created with.
    /// </summary>
    [Description("The desired data type of the floating point parameters and buffers of the module.")]
    [TypeConverter(typeof(ScalarTypeConverter))]
    public ScalarType? Type { get; set; } = null;

    /// <summary>
    /// Sets the device and data type of the module whose workflow contains the operator, and emits the device and data type of the module.
    /// </summary>
    /// <returns>A sequence containing the device and data type of the module.</returns>
    public IObservable<ModuleAttributes> Process()
    {
        return Observable.Defer(() =>
        {
            var frame = ModuleScope.Current ?? throw new InvalidOperationException(
                $"The {nameof(SetModuleAttributes)} operator can only be used inside the workflow of a module.");
            return Observable.Return(frame.GetAttributes(Device, Type));
        });
    }
}
