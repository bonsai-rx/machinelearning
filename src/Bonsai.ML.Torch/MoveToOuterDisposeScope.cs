using System;
using System.ComponentModel;
using System.Reactive.Linq;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch;

/// <summary>
/// Represents an operator that moves the tensors of each element to the dispose scope outside the one they belong to.
/// </summary>
/// <remarks>
/// A moved tensor is disposed when the outer scope is closed. A tensor whose scope has no outer scope is removed from every scope, which leaves it to the garbage collector. The tensors of an element are the element itself, the tensors of a collection, and the tensors held by the items of a tuple.
/// </remarks>
[Combinator]
[Description("Moves the tensors of each element to the dispose scope outside the one they belong to.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class MoveToOuterDisposeScope
{
    static readonly Action<Tensor> Move = tensor => tensor.MoveToOuterDisposeScope();

    /// <summary>
    /// Moves the tensors of each element of an observable sequence to the dispose scope outside the one they belong to.
    /// </summary>
    /// <typeparam name="TSource">The type of the elements in the source sequence.</typeparam>
    /// <param name="source">The sequence of elements holding the tensors to move.</param>
    /// <returns>A sequence identical to the source sequence.</returns>
    public IObservable<TSource> Process<TSource>(IObservable<TSource> source)
    {
        var visit = TensorVisitor<TSource>.Visit ?? throw new InvalidOperationException(
            $"The {nameof(MoveToOuterDisposeScope)} operator requires a tensor, a collection of tensors, or a tuple of them as input.");
        return source.Do(value => visit(value, Move));
    }
}
