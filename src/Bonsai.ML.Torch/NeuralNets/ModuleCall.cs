using System;
using System.Linq;
using System.Linq.Expressions;
using System.Reactive.Linq;
using System.Reflection;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Provides methods for building expressions that call a module with a given input.
/// </summary>
internal static class ModuleCall
{
    const string CallMethodName = nameof(nn.Module<Tensor, Tensor>.call);
    const string ProcessMethodName = "Process";

    /// <summary>
    /// Builds an expression calling the module with the input, or returns <see langword="null"/>
    /// if the module has no call method which accepts the input.
    /// </summary>
    /// <remarks>
    /// A tuple input provides one argument for each of its elements. Arguments of the module which
    /// have a default value can be omitted.
    /// </remarks>
    internal static Expression Build(Expression module, Expression input)
    {
        Expression[] arguments = IsTuple(input.Type)
            ? [.. input.Type.GetGenericArguments().Select((_, i) => Expression.Property(input, $"Item{i + 1}"))]
            : [input];

        var call = FindCall(module, arguments);
        if (call is null && arguments.Length != 1)
            call = FindCall(module, [input]);

        return call;
    }

    /// <summary>
    /// Builds an expression applying the module to the source sequence, or returns
    /// <see langword="null"/> if the module does not accept the elements of the sequence.
    /// </summary>
    /// <remarks>
    /// A module which can be applied to a sequence, such as a module defined by a workflow, is
    /// applied to the sequence as a whole. Any other module is called once for each element of
    /// the sequence.
    /// </remarks>
    internal static Expression BuildApply(Expression module, Expression source)
    {
        var process = BuildProcess(module, source);
        if (process is not null)
            return process;

        var inputType = source.Type.GetGenericArguments()[0];
        var input = Expression.Parameter(inputType, "input");
        var call = Build(module, input);
        if (call is null)
            return null;

        var selector = Expression.Lambda(call, input);
        return Expression.Call(typeof(Observable), nameof(Observable.Select), [inputType, call.Type], source, selector);
    }

    /// <summary>
    /// Builds an expression applying the module to the source sequences as a whole, or returns
    /// <see langword="null"/> if the module cannot be applied to the sequences.
    /// </summary>
    /// <remarks>
    /// A module can be applied to sequences if it declares a public method named <c>Process</c>
    /// which accepts the sequences and returns an observable sequence, following the convention
    /// for combinators. Modules defined by a workflow declare one such method taking a sequence
    /// for each input of the module, and one taking a single sequence of tuples.
    /// </remarks>
    internal static Expression BuildProcess(Expression module, params Expression[] sources)
    {
        foreach (var method in module.Type.GetMethods(BindingFlags.Instance | BindingFlags.Public))
        {
            if (method.Name != ProcessMethodName || method.IsGenericMethod)
                continue;

            var returnType = method.ReturnType;
            if (!returnType.IsGenericType || returnType.GetGenericTypeDefinition() != typeof(IObservable<>))
                continue;

            var parameters = method.GetParameters();
            if (parameters.Length == sources.Length &&
                parameters.Zip(sources, (parameter, source) => parameter.ParameterType.IsAssignableFrom(source.Type)).All(match => match))
            {
                return Expression.Call(module, method, sources);
            }
        }

        return null;
    }

    /// <summary>
    /// Creates the exception reported when a module cannot be called with an input.
    /// </summary>
    internal static InvalidOperationException CreateException(Type moduleType, Type inputType, string moduleName = null)
    {
        var description = string.IsNullOrEmpty(moduleName)
            ? $"The module {GetTypeName(moduleType)}"
            : $"The module '{moduleName}' ({GetTypeName(moduleType)})";

        var signatures = GetCallMethods(moduleType)
            .Select(method => $"({string.Join(", ", method.GetParameters().Select(DescribeParameter))})")
            .Distinct()
            .ToArray();

        if (signatures.Length == 0)
        {
            return new InvalidOperationException(
                $"{description} cannot be called because its type does not declare the inputs it accepts.");
        }

        return new InvalidOperationException(
            $"{description} cannot be called with an input of type {GetTypeName(inputType)}. " +
            $"The module accepts: {string.Join(" or ", signatures)}.");
    }

    internal static bool IsTuple(Type type)
    {
        return type.IsGenericType && type.FullName.StartsWith("System.Tuple`");
    }

    static bool IsValueTuple(Type type)
    {
        return type.IsGenericType && type.FullName.StartsWith("System.ValueTuple`");
    }

    static MethodInfo[] GetCallMethods(Type moduleType)
    {
        return moduleType
            .GetMethods(BindingFlags.Instance | BindingFlags.Public)
            .Where(method => method.Name == CallMethodName && !method.IsGenericMethod)
            .ToArray();
    }

    static string DescribeParameter(ParameterInfo parameter)
    {
        var name = GetTypeName(parameter.ParameterType);
        return parameter.HasDefaultValue ? $"[{name}]" : name;
    }

    static string GetTypeName(Type type)
    {
        var underlyingType = Nullable.GetUnderlyingType(type);
        if (underlyingType is not null)
            return GetTypeName(underlyingType);

        if (!type.IsGenericType)
            return type.Name;

        var name = type.Name;
        var index = name.IndexOf('`');
        if (index >= 0)
            name = name.Substring(0, index);

        return $"{name}<{string.Join(", ", type.GetGenericArguments().Select(GetTypeName))}>";
    }

    // Finds the call method of the module with the fewest parameters which accepts the arguments,
    // using the default value of any parameter after the last argument
    static Expression FindCall(Expression module, Expression[] arguments)
    {
        MethodInfo bestMethod = null;
        Expression[] bestArguments = null;
        foreach (var method in GetCallMethods(module.Type))
        {
            var parameters = method.GetParameters();
            if (parameters.Length == 0 || parameters.Length < arguments.Length ||
                bestMethod is not null && parameters.Length >= bestMethod.GetParameters().Length)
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

    static Expression ConvertArgument(Expression argument, Type parameterType)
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
