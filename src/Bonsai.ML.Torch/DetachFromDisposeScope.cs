using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch;

/// <summary>
/// Represents an operator that removes the tensors of each element from every dispose scope.
/// </summary>
/// <remarks>
/// A detached tensor is not disposed when a scope is closed, which leaves it to the garbage collector. The tensors of an element are the element itself, the tensors of a collection, and the tensors held by the items of a tuple.
/// </remarks>
[Combinator]
[Description("Removes the tensors of each element from every dispose scope.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class DetachFromDisposeScope
{
    static readonly Action<Tensor> Detach = tensor => tensor.DetachFromDisposeScope();

    /// <summary>
    /// Removes the tensors of each element of an observable sequence from every dispose scope.
    /// </summary>
    /// <typeparam name="TSource">The type of the elements in the source sequence.</typeparam>
    /// <param name="source">The sequence of elements holding the tensors to detach.</param>
    /// <returns>A sequence identical to the source sequence.</returns>
    public IObservable<TSource> Process<TSource>(IObservable<TSource> source)
    {
        var visit = TensorVisitor<TSource>.Visit ?? throw new InvalidOperationException(
            $"The {nameof(DetachFromDisposeScope)} operator requires a tensor, a collection of tensors, or a tuple of them as input.");
        return source.Do(value => visit(value, Detach));
    }
}
