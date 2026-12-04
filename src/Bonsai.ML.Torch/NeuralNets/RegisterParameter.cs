using System;
using System.ComponentModel;
using System.Reactive.Linq;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that registers a trainable parameter on the module whose workflow
/// contains the operator.
/// </summary>
/// <remarks>
/// The first tensor to arrive initializes the parameter, which holds its own copy of the values.
/// The operator emits the parameter of the module for every tensor in the sequence, so every
/// subscription to the workflow of the module shares the same parameter. Outside the workflow of
/// a module, the operator converts each tensor into a parameter which belongs to no module.
/// </remarks>
[Combinator]
[Description("Registers a trainable parameter on the module whose workflow contains the operator.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class RegisterParameter
{
    /// <summary>
    /// Gets or sets the name of the parameter.
    /// </summary>
    [Description("The name of the parameter.")]
    public string Name { get; set; }

    /// <summary>
    /// Gets or sets a value specifying whether gradients are computed for the parameter.
    /// </summary>
    [Description("Specifies whether gradients are computed for the parameter.")]
    public bool RequiresGradient { get; set; } = true;

    /// <summary>
    /// Registers a parameter initialized with the first tensor of an observable sequence.
    /// </summary>
    /// <param name="source">The sequence of tensors with the initial values of the parameter.</param>
    /// <returns>A sequence containing the parameter for each tensor in the source sequence.</returns>
    public IObservable<Parameter> Process(IObservable<Tensor> source)
    {
        return Observable.Defer(() =>
        {
            var frame = ModuleScope.Current;
            if (frame is null)
                return source.Select(value => ModuleScope.CreateParameter(value, RequiresGradient));

            var name = ModuleScope.ValidateName(Name, "parameter");
            return source.Select(value => frame.RegisterParameter(name, value, RequiresGradient));
        });
    }
}
