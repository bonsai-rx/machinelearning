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
/// Represents an operator that sets the gradients of the parameters of an optimizer to zero.
/// </summary>
/// <remarks>
/// When the name of a shared subject is set, the optimizer is the latest value of that subject and
/// the elements of the input sequence are passed through unchanged. Otherwise, the input sequence
/// must contain the optimizer.
/// </remarks>
[Description("Sets the gradients of the parameters of an optimizer to zero.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class ZeroGradient : SubjectReferenceBuilder<optim.Optimizer>, INamedElement
{
    string INamedElement.Name => HasReference ? Name + ".ZeroGradient" : "ZeroGradient";

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var sourceType = source.Type.GetGenericArguments()[0];
        if (HasReference)
        {
            var optimizer = BuildReference(out Type optimizerType);
            return Expression.Call(typeof(ZeroGradient), nameof(ProcessReference), [sourceType, optimizerType], source, optimizer);
        }

        if (!typeof(optim.Optimizer).IsAssignableFrom(sourceType))
            throw new InvalidOperationException("The ZeroGradient operator requires either the name of a shared optimizer, or an optimizer as input.");

        return Expression.Call(typeof(ZeroGradient), nameof(ProcessInput), [sourceType], source);
    }

    static IObservable<TOptimizer> ProcessInput<TOptimizer>(IObservable<TOptimizer> source) where TOptimizer : optim.Optimizer
    {
        return source.Do(optimizer => optimizer.zero_grad());
    }

    static IObservable<TSource> ProcessReference<TSource, TOptimizer>(IObservable<TSource> source, IObservable<TOptimizer> optimizer) where TOptimizer : optim.Optimizer
    {
        return ModuleReference.DoWithLatest(source, optimizer, (TSource _, TOptimizer current) => current.zero_grad());
    }

    static IObservable<TSource> Process<TSource>(ISubject<TSource> subject)
    {
        return subject;
    }
}
