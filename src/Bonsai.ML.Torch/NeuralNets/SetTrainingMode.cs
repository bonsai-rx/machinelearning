using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that sets the training mode of the input module.
/// </summary>
[Combinator]
[Description("Sets the training mode of the input module.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class SetTrainingMode
{
    /// <summary>
    /// The training mode to set for the module.
    /// </summary>
    [Description("The training mode to set for the module.")]
    public TrainingMode Mode { get; set; } = TrainingMode.Train;

    /// <summary>
    /// Sets the training mode of each module in the sequence.
    /// </summary>
    /// <typeparam name="TModule">The type of the module.</typeparam>
    /// <param name="source">The sequence of modules.</param>
    /// <returns>The sequence of modules, after their training mode has been set.</returns>
    public IObservable<TModule> Process<TModule>(IObservable<TModule> source) where TModule : nn.Module
    {
        return source.Do(module => module.train(Mode == TrainingMode.Train));
    }
}
