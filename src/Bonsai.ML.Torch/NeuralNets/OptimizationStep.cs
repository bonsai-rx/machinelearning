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
/// Represents an operator that performs a single optimization step.
/// </summary>
/// <remarks>
/// <para>
/// When the name of a shared subject is set, the optimizer is the latest value of that subject.
/// Otherwise, the input sequence must contain the optimizer.
/// </para>
/// <para>
/// With a named optimizer, the elements of the input sequence are passed through unchanged after
/// the step, unless each element is itself an observable sequence of tensors. Such a sequence is
/// used as the closure of the step: the optimizer subscribes to it each time it needs the loss to
/// be evaluated again and takes its first element as the loss, which is also the output of the
/// operator. The closure is responsible for clearing the gradients and computing them.
/// </para>
/// </remarks>
[Description("Performs a single optimization step.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class OptimizationStep : SubjectReferenceBuilder<optim.Optimizer>, INamedElement
{
    string INamedElement.Name => HasReference ? Name + ".Step" : "OptimizationStep";

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var sourceType = source.Type.GetGenericArguments()[0];
        if (HasReference)
        {
            var optimizer = BuildReference(out Type optimizerType);
            var method = typeof(IObservable<Tensor>).IsAssignableFrom(sourceType) ? nameof(ProcessClosure) : nameof(ProcessReference);
            return Expression.Call(typeof(OptimizationStep), method, [sourceType, optimizerType], source, optimizer);
        }

        if (!typeof(optim.Optimizer).IsAssignableFrom(sourceType))
            throw new InvalidOperationException("The OptimizationStep operator requires either the name of a shared optimizer, or an optimizer as input.");

        return Expression.Call(typeof(OptimizationStep), nameof(ProcessInput), [sourceType], source);
    }

    static IObservable<TOptimizer> ProcessInput<TOptimizer>(IObservable<TOptimizer> source) where TOptimizer : optim.Optimizer
    {
        return source.Do(optimizer => optimizer.step());
    }

    static IObservable<TSource> ProcessReference<TSource, TOptimizer>(IObservable<TSource> source, IObservable<TOptimizer> optimizer) where TOptimizer : optim.Optimizer
    {
        return ModuleReference.DoWithLatest(source, optimizer, (_, current) => current.step());
    }

    static IObservable<Tensor> ProcessClosure<TSource, TOptimizer>(IObservable<TSource> source, IObservable<TOptimizer> optimizer)
        where TSource : IObservable<Tensor>
        where TOptimizer : optim.Optimizer
    {
        return ModuleReference.WithLatest(source, optimizer, (closure, current) =>
            current.step(() => closure.FirstAsync().Wait()));
    }

    static IObservable<TSource> Process<TSource>(ISubject<TSource> subject)
    {
        return subject;
    }
}
