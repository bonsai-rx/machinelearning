using System;
using System.Linq;
using System.Linq.Expressions;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Reactive.Subjects;
using static TorchSharp.torch;
using Bonsai.Expressions;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that runs forward inference on the input using the specified module.
/// </summary>
/// <remarks>
/// When the name of a shared subject is set, the module is the latest value of that subject and
/// the input sequence contains the module input. Otherwise, the input sequence must contain pairs
/// of the module input and the module, in that order. When the module takes more than one argument,
/// the module input is a tuple with one element for each argument. Arguments of the module which
/// have a default value can be omitted. A module defined by a workflow which is referred to by name
/// is applied to the input sequence as a whole, so its workflow can respond asynchronously.
/// </remarks>
[Description("Runs forward inference on the input using the specified module.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class ForwardBuilder : SubjectReferenceBuilder<nn.Module>, INamedElement
{
    string INamedElement.Name => HasReference ? Name + ".Forward" : "Forward";

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var sourceType = source.Type.GetGenericArguments()[0];
        return HasReference
            ? BuildNamed(source, sourceType)
            : BuildPair(source, sourceType);
    }

    private Expression BuildNamed(Expression source, Type inputType)
    {
        var subject = BuildReference(out Type moduleType);
        var module = Expression.Parameter(moduleType, "module");
        var sequence = Expression.Parameter(typeof(IObservable<>).MakeGenericType(inputType), "source");
        var process = ModuleCall.BuildProcess(module, sequence);
        if (process is not null)
        {
            return Expression.Call(
                typeof(ModuleReference),
                nameof(ModuleReference.SwitchLatest),
                [inputType, moduleType, process.Type.GetGenericArguments()[0]],
                source, subject, Expression.Lambda(process, sequence, module));
        }

        var input = Expression.Parameter(inputType, "input");
        var call = ModuleCall.Build(module, input) ?? throw ModuleCall.CreateException(moduleType, inputType, Name);
        var selector = Expression.Lambda(call, input, module);
        return Expression.Call(
            typeof(ModuleReference),
            nameof(ModuleReference.WithLatest),
            [inputType, moduleType, call.Type],
            source, subject, selector);
    }

    private static Expression BuildPair(Expression source, Type sourceType)
    {
        if (!sourceType.IsGenericType || sourceType.GetGenericTypeDefinition() != typeof(Tuple<,>))
            throw new InvalidOperationException("The Forward operator requires either the name of a shared module, or a pair containing the module input and the module, in that order.");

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
        var call = ModuleCall.Build(module, input) ?? throw ModuleCall.CreateException(moduleType, inputType);
        var selector = Expression.Lambda(call, pair);
        return Expression.Call(typeof(Observable), nameof(Observable.Select), [sourceType, call.Type], source, selector);
    }

    // Resolved by the base class to obtain the shared subject with its declared element type
    static IObservable<TSource> Process<TSource>(ISubject<TSource> subject)
    {
        return subject;
    }
}
