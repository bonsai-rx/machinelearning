using System;
using System.Collections.Generic;
using System.Linq;
using System.Linq.Expressions;
using System.Reactive.Linq;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Provides methods which decide what a module operator does from the type of its input.
/// </summary>
/// <remarks>
/// An operator with no input emits the module. An input which the module accepts is passed through
/// the module, which is created once for each subscription. An input which is itself a module is
/// composed with the module into a sequential module. Inside the workflow of a module, an operator
/// creates its module once and gives the same module to every subscription to the workflow.
/// </remarks>
internal static class ModuleDispatch
{
    static readonly Expression Unnamed = Expression.Constant(null, typeof(string));

    // Identifies the operator being built, so that the module it creates can be found again
    // by other subscriptions to the workflow the operator is part of
    static Expression CreateKey()
    {
        return Expression.Constant(new object());
    }

    /// <summary>
    /// Builds the expression for a module operator with no input.
    /// </summary>
    internal static Expression BuildCreate(Expression create, Expression name = null)
    {
        var moduleType = create.Type.GetGenericArguments()[0];
        return typeof(Module).IsAssignableFrom(moduleType)
            ? Expression.Call(typeof(ModuleDispatch), nameof(Create), [moduleType], create, CreateKey(), name ?? Unnamed)
            : create;
    }

    /// <summary>
    /// Builds the expression for a module operator from the type of its input, or returns
    /// <see langword="null"/> if the input is neither accepted by the module nor a module which
    /// can be composed with it.
    /// </summary>
    internal static Expression BuildInput(Expression create, Expression source, Expression name = null)
    {
        var moduleType = create.Type.GetGenericArguments()[0];
        if (!typeof(Module).IsAssignableFrom(moduleType))
            return null;

        var sourceType = source.Type.GetGenericArguments()[0];
        var apply = BuildApply(create, [source], name, (module, inputs) => ModuleCall.BuildApply(module, inputs[0]));
        if (apply is not null)
            return apply;

        if (typeof(Module<Tensor, Tensor>).IsAssignableFrom(sourceType) &&
            typeof(Module<Tensor, Tensor>).IsAssignableFrom(moduleType))
        {
            return Expression.Call(
                typeof(ModuleDispatch),
                nameof(Compose),
                [sourceType, moduleType],
                source, create, CreateKey(), name ?? Unnamed);
        }

        return null;
    }

    /// <summary>
    /// Builds the expression for a module operator which applies its module to one sequence for
    /// each input of the module, or returns <see langword="null"/> if the module cannot be applied
    /// to the sequences.
    /// </summary>
    internal static Expression BuildInputs(Expression create, Expression[] sources, Expression name = null)
    {
        return BuildApply(create, sources, name, ModuleCall.BuildProcess);
    }

    // The sources are evaluated when the workflow is built, and the module is applied to them
    // when the operator is subscribed to
    static Expression BuildApply(
        Expression create,
        Expression[] sources,
        Expression name,
        Func<Expression, ParameterExpression[], Expression> buildSelector)
    {
        var moduleType = create.Type.GetGenericArguments()[0];
        var module = Expression.Parameter(moduleType, "module");
        var inputs = Array.ConvertAll(sources, source => Expression.Parameter(
            typeof(IObservable<>).MakeGenericType(source.Type.GetGenericArguments()[0])));
        var body = buildSelector(module, inputs);
        if (body is null)
            return null;

        var selector = Expression.Invoke(Expression.Lambda(Expression.Lambda(body, module), inputs), sources);
        return Expression.Call(
            typeof(ModuleDispatch),
            nameof(Apply),
            [moduleType, body.Type.GetGenericArguments()[0]],
            create, CreateKey(), name ?? Unnamed, selector);
    }

    static IObservable<TModule> Resolve<TModule>(ModuleScope.Frame frame, object key, IObservable<TModule> create)
        where TModule : Module
    {
        return frame is null ? create.Take(1) : frame.Resolve(key, create);
    }

    static IObservable<TModule> Create<TModule>(IObservable<TModule> create, object key, string name) where TModule : Module
    {
        return Observable.Defer(() =>
        {
            var frame = ModuleScope.Current;
            return frame is null ? create : frame.Resolve(key, create).Select(module => frame.Register(module, name));
        });
    }

    static IObservable<TResult> Apply<TModule, TResult>(
        IObservable<TModule> create,
        object key,
        string name,
        Func<TModule, IObservable<TResult>> selector)
        where TModule : Module
    {
        // The module is registered after subscribing to the source, so that the modules of a
        // chain are registered in the order the data flows through them
        return Observable.Defer(() =>
        {
            var frame = ModuleScope.Current;
            return Resolve(frame, key, create).SelectMany(module => Observable.Create<TResult>(observer =>
            {
                var subscription = selector(module).SubscribeSafe(observer);
                frame?.Register(module, name);
                return subscription;
            }));
        });
    }

    static IObservable<Sequential> Compose<TSource, TModule>(
        IObservable<TSource> source,
        IObservable<TModule> create,
        object key,
        string name)
        where TSource : Module<Tensor, Tensor>
        where TModule : Module<Tensor, Tensor>
    {
        return Observable.Defer(() =>
        {
            var frame = ModuleScope.Current;
            return source.SelectMany(upstream => Resolve(frame, key, create).SelectMany(module =>
            {
                // The sequential module is resolved like its layers, so that every subscription to the workflow of a module gets the same one
                frame?.Register(module, name);
                var compose = Observable.Defer(() => Observable.Return(Sequential(Flatten(upstream).Concat([module]))));
                return Resolve(frame, (key, typeof(Sequential)), compose);
            }));
        });
    }

    // A sequential module is composed from its layers so that chains of any length give a flat module
    static IEnumerable<Module<Tensor, Tensor>> Flatten(Module<Tensor, Tensor> module)
    {
        if (module is Sequential sequential)
            return sequential.children().Cast<Module<Tensor, Tensor>>().ToArray();

        return [module];
    }

    /// <summary>
    /// Projects each module of the sequence into the collection of its parameters.
    /// </summary>
    internal static IObservable<IEnumerable<Parameter>> Parameters<TModule>(IObservable<TModule> source) where TModule : Module
    {
        return source.Select(module => module.parameters(recurse: true));
    }
}
