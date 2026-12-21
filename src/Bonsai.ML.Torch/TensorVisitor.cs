using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Linq.Expressions;
using System.Reflection;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch;

/// <summary>
/// Provides access to the tensors held by the values of a type.
/// </summary>
/// <typeparam name="T">The type of the values.</typeparam>
internal static class TensorVisitor<T>
{
    /// <summary>
    /// The method which calls an action on each tensor held by a value, or <see langword="null"/> if the values of the type hold no tensors.
    /// </summary>
    internal static readonly Action<T, Action<Tensor>> Visit = TensorVisitor.Create<T>();
}

/// <summary>
/// Finds the tensors held by a value. A value holds tensors if it is a tensor, a collection of tensors, or a tuple with items which hold tensors.
/// </summary>
internal static class TensorVisitor
{
    internal static Action<T, Action<Tensor>> Create<T>()
    {
        var value = Expression.Parameter(typeof(T), "value");
        var action = Expression.Parameter(typeof(Action<Tensor>), "action");
        var body = Build(value, action);
        return body is null ? null : Expression.Lambda<Action<T, Action<Tensor>>>(body, value, action).Compile();
    }

    static Expression Build(Expression value, ParameterExpression action)
    {
        var type = value.Type;
        if (typeof(Tensor).IsAssignableFrom(type))
            return Expression.Call(typeof(TensorVisitor), nameof(VisitTensor), null, value, action);

        if (typeof(IEnumerable<Tensor>).IsAssignableFrom(type))
            return Expression.Call(typeof(TensorVisitor), nameof(VisitCollection), null, value, action);

        if (!IsTuple(type))
            return null;

        const BindingFlags Flags = BindingFlags.Public | BindingFlags.Instance;
        var members = type.GetFields(Flags).Cast<MemberInfo>().Concat(type.GetProperties(Flags));
        var items = members
            .Where(member => member.Name.StartsWith("Item") || member.Name == "Rest")
            .Select(member => Build(Expression.MakeMemberAccess(value, member), action))
            .Where(item => item is not null)
            .ToArray();
        if (items.Length == 0)
            return null;

        var body = Expression.Block(items);
        return type.IsValueType ? body : Expression.IfThen(Expression.NotEqual(value, Expression.Constant(null, type)), body);
    }

    static bool IsTuple(Type type)
    {
        if (!type.IsGenericType)
            return false;

        var name = type.GetGenericTypeDefinition().FullName;
        return name.StartsWith("System.Tuple`") || name.StartsWith("System.ValueTuple`");
    }

    static void VisitTensor(Tensor tensor, Action<Tensor> action)
    {
        if (tensor is not null)
            action(tensor);
    }

    // A sequence which is not a collection may create its tensors every time it is enumerated
    static void VisitCollection(IEnumerable<Tensor> tensors, Action<Tensor> action)
    {
        if (tensors is ICollection || tensors is IReadOnlyCollection<Tensor>)
        {
            foreach (var tensor in tensors)
            {
                VisitTensor(tensor, action);
            }
        }
    }
}
