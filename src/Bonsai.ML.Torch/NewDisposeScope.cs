using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Linq;
using System.Linq.Expressions;
using Bonsai.Expressions;

namespace Bonsai.ML.Torch;

/// <summary>
/// Represents an operator that disposes the tensors created by the encapsulated workflow for each notification of its inputs, except the tensors in its output.
/// </summary>
/// <remarks>
/// <para>
/// Each notification of an input is sent to the encapsulated workflow inside a new dispose scope. The tensors of an element emitted by the WorkflowOutput are moved to the scope outside the operator, or are left to the garbage collector if there is none, and the element is emitted after the scope is closed. Every other tensor created inside the scope is disposed when the scope is closed.
/// </para>
/// <para>
/// The tensors of an output element are the element itself, the tensors of a collection, and the tensors held by the items of a tuple. Tensors created outside the scope, such as the inputs, are not disposed.
/// </para>
/// <para>
/// A tensor which is used after the notification which created it has returned, such as one stored for the next element or sent to a subject which is read later, has to leave the scope through the <see cref="MoveToOuterDisposeScope"/> or <see cref="DetachFromDisposeScope"/> operators.
/// </para>
/// <para>
/// A dispose scope belongs to the thread which opens it. Tensors created on another thread, or after the notification has returned, are not in the scope.
/// </para>
/// </remarks>
/// <remarks>
/// Initializes a new instance of the <see cref="NewDisposeScope"/> class with the specified expression builder workflow.
/// </remarks>
/// <param name="workflow">The expression builder workflow which runs inside the dispose scope.</param>
[WorkflowElementCategory(ElementCategory.Combinator)]
[Description("Disposes the tensors created by the encapsulated workflow for each notification of its inputs, except the tensors in its output.")]
public class NewDisposeScope(ExpressionBuilderGraph workflow) : WorkflowExpressionBuilder(workflow)
{
    /// <summary>
    /// Initializes a new instance of the <see cref="NewDisposeScope"/> class.
    /// </summary>
    public NewDisposeScope()
        : this(new ExpressionBuilderGraph())
    {
    }

    /// <inheritdoc/>
    public override Range<int> ArgumentRange => Range.Create(lowerBound: 1, upperBound: Math.Max(1, base.ArgumentRange.UpperBound));

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        if (base.ArgumentRange.UpperBound == 0)
        {
            throw new InvalidOperationException(
                "The workflow requires at least one WorkflowInput, since a dispose scope is opened for each notification of an input.");
        }

        var dispatcher = Expression.Constant(new DisposeScopeDispatcher());
        var sources = arguments.Select(source => Expression.Call(
            dispatcher,
            nameof(DisposeScopeDispatcher.Enter),
            [GetElementType(source.Type)],
            source));
        return BuildWorkflow(sources, null, output => Expression.Call(
            dispatcher,
            nameof(DisposeScopeDispatcher.Exit),
            [GetElementType(output.Type)],
            output));
    }

    static Type GetElementType(Type type)
    {
        var observableType = new[] { type }
            .Concat(type.GetInterfaces())
            .First(candidate => candidate.IsGenericType && candidate.GetGenericTypeDefinition() == typeof(IObservable<>));
        return observableType.GetGenericArguments()[0];
    }
}
