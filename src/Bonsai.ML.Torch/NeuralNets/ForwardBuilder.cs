using System;
using System.Linq;
using System.Linq.Expressions;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Reflection;
using static TorchSharp.torch;
using Bonsai.Expressions;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that runs forward inference on the input using the specified module.
/// </summary>
/// <remarks>
/// The input sequence must contain pairs of the module input and the module, in that order. When the
/// module takes more than one argument, the module input is a tuple with one element for each argument.
/// Arguments of the module which have a default value can be omitted.
/// </remarks>
[Description("Runs forward inference on the input using the specified module.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class ForwardBuilder : SingleArgumentExpressionBuilder
{
    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var sourceType = source.Type.GetGenericArguments()[0];
        if (!sourceType.IsGenericType || sourceType.GetGenericTypeDefinition() != typeof(Tuple<,>))
            throw new InvalidOperationException("The Forward operator requires a pair containing the module input and the module, in that order.");

        var inputType = sourceType.GetGenericArguments()[0];
        var moduleType = sourceType.GetGenericArguments()[1];
        if (!typeof(nn.Module).IsAssignableFrom(moduleType))
        {
            throw new InvalidOperationException(typeof(nn.Module).IsAssignableFrom(inputType)
                ? "The Forward operator requires the module to be the second element of the input pair."
                : "The second element of the input pair is not a torch module.");
        }

        var pair = Expression.Parameter(sourceType, "pair");
        var input = Expression.Property(pair, nameof(Tuple<object, object>.Item1));
        var module = Expression.Property(pair, nameof(Tuple<object, object>.Item2));

        // A tuple input provides one argument for each of its elements
        Expression[] moduleArguments = IsTuple(inputType)
            ? [.. inputType.GetGenericArguments().Select((_, i) => Expression.Property(input, $"Item{i + 1}"))]
            : [input];

        var call = FindCall(module, moduleArguments);
        if (call is null && moduleArguments.Length != 1)
            call = FindCall(module, [input]);

        if (call is null)
        {
            var argumentTypes = string.Join(", ", moduleArguments.Select(argument => argument.Type.Name));
            throw new InvalidOperationException($"The module {moduleType.Name} cannot be called with the arguments ({argumentTypes}).");
        }

        var selector = Expression.Lambda(call, pair);
        return Expression.Call(typeof(Observable), nameof(Observable.Select), [sourceType, call.Type], source, selector);
    }

    private static bool IsTuple(Type type)
    {
        return type.IsGenericType && type.FullName.StartsWith("System.Tuple`");
    }

    private static bool IsValueTuple(Type type)
    {
        return type.IsGenericType && type.FullName.StartsWith("System.ValueTuple`");
    }

    // Finds the call method of the module with the fewest parameters which accepts the arguments,
    // using the default value of any parameter after the last argument
    private static Expression FindCall(Expression module, Expression[] arguments)
    {
        MethodInfo bestMethod = null;
        Expression[] bestArguments = null;
        var methods = module.Type
            .GetMethods(BindingFlags.Instance | BindingFlags.Public)
            .Where(method => method.Name == nameof(nn.Module<Tensor, Tensor>.call) && !method.IsGenericMethod);

        foreach (var method in methods)
        {
            var parameters = method.GetParameters();
            if (parameters.Length < arguments.Length || bestMethod is not null && parameters.Length >= bestMethod.GetParameters().Length)
                continue;

            var callArguments = new Expression[parameters.Length];
            for (int i = 0; i < parameters.Length; i++)
            {
                var parameter = parameters[i];
                if (i < arguments.Length)
                    callArguments[i] = ConvertArgument(arguments[i], parameter.ParameterType);
                else if (parameter.HasDefaultValue)
                    callArguments[i] = Expression.Constant(parameter.DefaultValue, parameter.ParameterType);

                if (callArguments[i] is null)
                    break;
            }

            if (callArguments[parameters.Length - 1] is null)
                continue;

            bestMethod = method;
            bestArguments = callArguments;
        }

        return bestMethod is null ? null : Expression.Call(module, bestMethod, bestArguments);
    }

    private static Expression ConvertArgument(Expression argument, Type parameterType)
    {
        if (parameterType.IsAssignableFrom(argument.Type))
            return argument.Type == parameterType ? argument : Expression.Convert(argument, parameterType);

        var valueType = Nullable.GetUnderlyingType(parameterType) ?? parameterType;
        if (valueType == argument.Type)
            return Expression.Convert(argument, parameterType);

        // Modules declare grouped arguments, such as the hidden and cell state of an LSTM, as value tuples
        if (IsTuple(argument.Type) && IsValueTuple(valueType))
        {
            var elementTypes = valueType.GetGenericArguments();
            if (!elementTypes.SequenceEqual(argument.Type.GetGenericArguments()))
                return null;

            var elements = elementTypes.Select((_, i) => Expression.Property(argument, $"Item{i + 1}"));
            var valueTuple = Expression.New(valueType.GetConstructor(elementTypes), elements);
            return valueType == parameterType ? valueTuple : Expression.Convert(valueTuple, parameterType);
        }

        return null;
    }
}
