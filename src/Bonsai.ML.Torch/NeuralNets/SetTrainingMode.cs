using System;
using System.Linq;
using System.Linq.Expressions;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Reactive.Subjects;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that sets the training mode of a module.
/// </summary>
/// <remarks>
/// When the name of a shared subject is set, the module is the latest value of that subject and
/// the elements of the input sequence are passed through unchanged. Otherwise, the input sequence
/// must contain the module.
/// </remarks>
[Description("Sets the training mode of a module.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class SetTrainingMode : SubjectReferenceBuilder<nn.Module>
{
    /// <summary>
    /// Gets or sets the training mode to set for the module.
    /// </summary>
    [Description("The training mode to set for the module.")]
    public TrainingMode Mode { get; set; } = TrainingMode.Train;

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var sourceType = source.Type.GetGenericArguments()[0];
        var instance = Expression.Constant(this);
        if (HasReference)
        {
            var module = BuildReference(out Type moduleType);
            return Expression.Call(instance, nameof(ProcessReference), [sourceType, moduleType], source, module);
        }

        if (!typeof(nn.Module).IsAssignableFrom(sourceType))
            throw new InvalidOperationException("The SetTrainingMode operator requires either the name of a shared module, or a module as input.");

        return Expression.Call(instance, nameof(ProcessInput), [sourceType], source);
    }

    IObservable<TModule> ProcessInput<TModule>(IObservable<TModule> source) where TModule : nn.Module
    {
        return source.Do(module => module.train(Mode == TrainingMode.Train));
    }

    IObservable<TSource> ProcessReference<TSource, TModule>(IObservable<TSource> source, IObservable<TModule> module) where TModule : nn.Module
    {
        return ModuleReference.DoWithLatest(source, module, (TSource _, TModule current) => current.train(Mode == TrainingMode.Train));
    }

    static IObservable<TSource> Process<TSource>(ISubject<TSource> subject)
    {
        return subject;
    }
}
