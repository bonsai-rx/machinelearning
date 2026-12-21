using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that registers each module in the sequence as a child of the module
/// whose workflow contains the operator.
/// </summary>
/// <remarks>
/// Modules created inside the workflow of a module are its children. This operator is for modules
/// created elsewhere, such as a module shared through a subject, which then remains usable on its
/// own while its parameters are trained, saved and moved together with the module it was
/// registered on. Outside the workflow of a module, the modules are passed through unchanged.
/// <para>
/// The modules are registered while the module whose workflow contains the operator is being created. Every later subscription to that workflow gets the registered modules in the same order, in place of the modules in its own sequence, so an operator which creates a new module for each subscription adds a single child. A module which arrives after the module is created, in a position at which nothing was registered, is passed through unchanged and is not registered.
/// </para>
/// </remarks>
[Combinator]
[Description("Registers each module in the sequence as a child of the module whose workflow contains the operator.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class RegisterModule
{
    /// <summary>
    /// Gets or sets the name of the child module. If no name is specified, the module is named
    /// after its position among the children.
    /// </summary>
    [Description("The name of the child module.")]
    public string Name { get; set; }

    /// <summary>
    /// Registers each module in an observable sequence as a child module.
    /// </summary>
    /// <typeparam name="TModule">The type of the module.</typeparam>
    /// <param name="source">The sequence of modules to register.</param>
    /// <returns>A sequence containing the registered module for each module in the source sequence.</returns>
    public IObservable<TModule> Process<TModule>(IObservable<TModule> source) where TModule : nn.Module
    {
        return Observable.Defer(() =>
        {
            var frame = ModuleScope.Current;
            return frame is null ? source : source.Select(module => frame.Register(this, module, Name));
        });
    }
}
