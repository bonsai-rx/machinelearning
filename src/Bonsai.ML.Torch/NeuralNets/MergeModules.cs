using System;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Linq;
using System.Collections.Generic;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that merges derived modules into a collection of base module types.
/// </summary>
[Combinator]
[Description("Merges derived modules into a collection of base module types.")]
[WorkflowElementCategory(ElementCategory.Combinator)]
public class MergeModules
{
    /// <summary>
    /// Merges the first module of each input sequence into a collection of base module types.
    /// </summary>
    /// <param name="sources">The sequences of modules to merge, in the order of the collection.</param>
    /// <returns>A sequence containing the collection of modules.</returns>
    /// <exception cref="ArgumentException">
    /// One of the modules does not take a single tensor as input and return a single tensor.
    /// </exception>
    public IObservable<IEnumerable<Module<Tensor, Tensor>>> Process(params IObservable<Module>[] sources)
    {
        return Observable
            .Concat(sources.Select(source =>
                source.FirstAsync()))
            .Select(module => module as Module<Tensor, Tensor> ?? throw new ArgumentException(
                $"The module {module.GetType().Name} cannot be merged because it does not take a single tensor as input and return a single tensor, which is required for merging."))
            .ToList()
            .Select(modules => modules.AsEnumerable());
    }
}
