using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that registers a buffer on the module whose workflow contains the
/// operator.
/// </summary>
/// <remarks>
/// A buffer is a tensor which is part of the state of the module but is not trained. The first
/// tensor to arrive becomes the buffer. The operator emits the buffer of the module for every
/// tensor in the sequence, so every subscription to the workflow of the module shares the same
/// buffer. Outside the workflow of a module, the tensors are passed through unchanged.
/// </remarks>
[Combinator]
[Description("Registers a buffer on the module whose workflow contains the operator.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class RegisterBuffer
{
    /// <summary>
    /// Gets or sets the name of the buffer.
    /// </summary>
    [Description("The name of the buffer.")]
    public string Name { get; set; }

    /// <summary>
    /// Gets or sets a value specifying whether the buffer is saved together with the parameters
    /// of the module.
    /// </summary>
    [Description("Specifies whether the buffer is saved together with the parameters of the module.")]
    public bool Persistent { get; set; } = true;

    /// <summary>
    /// Registers the first tensor of an observable sequence as a buffer.
    /// </summary>
    /// <param name="source">The sequence of tensors with the initial values of the buffer.</param>
    /// <returns>A sequence containing the buffer for each tensor in the source sequence.</returns>
    public IObservable<Tensor> Process(IObservable<Tensor> source)
    {
        return Observable.Defer(() =>
        {
            var frame = ModuleScope.Current;
            if (frame is null)
                return source;

            var name = ModuleScope.ValidateName(Name, "buffer");
            return source.Select(value => frame.RegisterBuffer(name, value, Persistent));
        });
    }
}
