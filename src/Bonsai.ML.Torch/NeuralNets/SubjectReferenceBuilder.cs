using System;
using System.Linq.Expressions;
using Bonsai.Expressions;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Provides a base class for operators which act on an object shared through a named subject.
/// </summary>
/// <typeparam name="TTarget">The type of the shared object.</typeparam>
/// <remarks>
/// The shared subject is resolved when the workflow is built, in the same scope and with the same
/// rules as <see cref="SubscribeSubject"/>, so the declared type of the shared object is known to
/// the operator. Derived classes must declare a private static generic method named <c>Process</c>
/// taking a subject and returning it as an observable sequence.
/// </remarks>
public abstract class SubjectReferenceBuilder<TTarget> : SubscribeSubject<TTarget>
{
    /// <inheritdoc/>
    public override Range<int> ArgumentRange => Range.Create(1, 1);

    /// <summary>
    /// Gets a value indicating whether the operator refers to a shared subject.
    /// </summary>
    protected bool HasReference => !string.IsNullOrEmpty(Name);

    /// <summary>
    /// Builds the expression for the observable sequence of the shared object.
    /// </summary>
    /// <param name="targetType">The declared type of the shared object.</param>
    /// <returns>An expression whose type is an observable sequence of the shared object.</returns>
    protected Expression BuildReference(out Type targetType)
    {
        var subject = base.Build([]);
        targetType = subject.Type.GetGenericArguments()[0];
        if (!typeof(TTarget).IsAssignableFrom(targetType))
        {
            throw new InvalidOperationException(
                $"The subject '{Name}' has type {targetType.Name}, which is not a {typeof(TTarget).Name}.");
        }

        return subject;
    }
}
