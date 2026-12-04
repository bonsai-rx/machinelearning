using System;
using System.Reactive;
using System.Reactive.Disposables;
using System.Reactive.Linq;
using System.Reactive.Subjects;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents a module whose forward computation is specified by a workflow.
/// </summary>
/// <typeparam name="T">The type of the input of the module.</typeparam>
/// <typeparam name="TResult">The type of the output of the module.</typeparam>
/// <remarks>
/// <para>
/// The workflow is subscribed to when the module is created. Every module, parameter and buffer
/// the workflow creates during that subscription belongs to this module.
/// </para>
/// <para>
/// Calling the module pushes the input into the workflow and returns the element the workflow
/// emits in response, so the workflow must emit an element for the input before the notification
/// of the input returns. Applying the module to a sequence has no such requirement.
/// </para>
/// </remarks>
public class WorkflowModule<T, TResult> : nn.Module<T, TResult>
{
    readonly Func<IObservable<T>, IObservable<TResult>> selector;
    readonly Subject<T> input = new();
    readonly WorkflowModuleCore<TResult> core;

    /// <summary>
    /// Initializes a new instance of the <see cref="WorkflowModule{T, TResult}"/> class.
    /// </summary>
    /// <param name="name">The name of the module.</param>
    /// <param name="selector">The function which builds the output sequence of the workflow from its input sequence.</param>
    public WorkflowModule(string name, Func<IObservable<T>, IObservable<TResult>> selector)
        : base(string.IsNullOrEmpty(name) ? nameof(WorkflowModule<T, TResult>) : name)
    {
        this.selector = selector ?? throw new ArgumentNullException(nameof(selector));
        core = new WorkflowModuleCore<TResult>(this, () => selector(input));
        core.Move();
    }

    /// <inheritdoc/>
    public override TResult forward(T input)
    {
        lock (core)
        {
            core.Begin();
            this.input.OnNext(input);
            return core.End();
        }
    }

    /// <summary>
    /// Applies the module to an observable sequence.
    /// </summary>
    /// <param name="source">The sequence of inputs to the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<T> source)
    {
        return core.Apply(frame => selector(ModuleScope.Bind(source, frame)));
    }

    /// <inheritdoc/>
    protected override void _toEpilog(ScalarType? dtype, Device device, bool non_blocking)
    {
        base._toEpilog(dtype, device, non_blocking);
        lock (core) core.Moved(device, dtype);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            core.Dispose();
            input.Dispose();
        }

        base.Dispose(disposing);
    }
}

/// <summary>
/// Represents a module with two inputs whose forward computation is specified by a workflow.
/// </summary>
/// <typeparam name="T1">The type of the first input of the module.</typeparam>
/// <typeparam name="T2">The type of the second input of the module.</typeparam>
/// <typeparam name="TResult">The type of the output of the module.</typeparam>
/// <remarks>
/// Calling the module pushes the inputs into the workflow from the last to the first, and returns
/// the last element the workflow emits in response. The first input is therefore the one which
/// should drive the computation when the workflow combines its inputs.
/// </remarks>
public class WorkflowModule<T1, T2, TResult> : nn.Module<T1, T2, TResult>
{
    readonly Func<IObservable<T1>, IObservable<T2>, IObservable<TResult>> selector;
    readonly Subject<T1> input1 = new();
    readonly Subject<T2> input2 = new();
    readonly WorkflowModuleCore<TResult> core;

    /// <summary>
    /// Initializes a new instance of the <see cref="WorkflowModule{T1, T2, TResult}"/> class.
    /// </summary>
    /// <param name="name">The name of the module.</param>
    /// <param name="selector">The function which builds the output sequence of the workflow from its input sequences.</param>
    public WorkflowModule(string name, Func<IObservable<T1>, IObservable<T2>, IObservable<TResult>> selector)
        : base(string.IsNullOrEmpty(name) ? nameof(WorkflowModule<T1, T2, TResult>) : name)
    {
        this.selector = selector ?? throw new ArgumentNullException(nameof(selector));
        core = new WorkflowModuleCore<TResult>(this, () => selector(input1, input2));
        core.Move();
    }

    /// <inheritdoc/>
    public override TResult forward(T1 input1, T2 input2)
    {
        lock (core)
        {
            core.Begin();
            this.input2.OnNext(input2);
            this.input1.OnNext(input1);
            return core.End();
        }
    }

    /// <summary>
    /// Applies the module to a pair of observable sequences.
    /// </summary>
    /// <param name="source1">The sequence of values for the first input of the module.</param>
    /// <param name="source2">The sequence of values for the second input of the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<T1> source1, IObservable<T2> source2)
    {
        return core.Apply(frame => selector(
            ModuleScope.Bind(source1, frame),
            ModuleScope.Bind(source2, frame)));
    }

    /// <summary>
    /// Applies the module to an observable sequence of pairs, where each pair contains one value
    /// for each input of the module.
    /// </summary>
    /// <param name="source">The sequence of inputs to the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<Tuple<T1, T2>> source)
    {
        return Observable.Create<TResult>(observer =>
        {
            var input1 = new Subject<T1>();
            var input2 = new Subject<T2>();
            var output = core.Apply(_ => selector(input1, input2)).SubscribeSafe(observer);
            var inputs = source.SubscribeSafe(Observer.Create<Tuple<T1, T2>>(
                value =>
                {
                    input2.OnNext(value.Item2);
                    input1.OnNext(value.Item1);
                },
                error =>
                {
                    input2.OnError(error);
                    input1.OnError(error);
                },
                () =>
                {
                    input2.OnCompleted();
                    input1.OnCompleted();
                }));
            return new CompositeDisposable(inputs, output);
        });
    }

    /// <inheritdoc/>
    protected override void _toEpilog(ScalarType? dtype, Device device, bool non_blocking)
    {
        base._toEpilog(dtype, device, non_blocking);
        lock (core) core.Moved(device, dtype);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            core.Dispose();
            input1.Dispose();
            input2.Dispose();
        }

        base.Dispose(disposing);
    }
}

/// <summary>
/// Represents a module with three inputs whose forward computation is specified by a workflow.
/// </summary>
/// <typeparam name="T1">The type of the first input of the module.</typeparam>
/// <typeparam name="T2">The type of the second input of the module.</typeparam>
/// <typeparam name="T3">The type of the third input of the module.</typeparam>
/// <typeparam name="TResult">The type of the output of the module.</typeparam>
/// <remarks>
/// Calling the module pushes the inputs into the workflow from the last to the first, and returns
/// the last element the workflow emits in response. The first input is therefore the one which
/// should drive the computation when the workflow combines its inputs.
/// </remarks>
public class WorkflowModule<T1, T2, T3, TResult> : nn.Module<T1, T2, T3, TResult>
{
    readonly Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<TResult>> selector;
    readonly Subject<T1> input1 = new();
    readonly Subject<T2> input2 = new();
    readonly Subject<T3> input3 = new();
    readonly WorkflowModuleCore<TResult> core;

    /// <summary>
    /// Initializes a new instance of the <see cref="WorkflowModule{T1, T2, T3, TResult}"/> class.
    /// </summary>
    /// <param name="name">The name of the module.</param>
    /// <param name="selector">The function which builds the output sequence of the workflow from its input sequences.</param>
    public WorkflowModule(string name, Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<TResult>> selector)
        : base(string.IsNullOrEmpty(name) ? nameof(WorkflowModule<T1, T2, T3, TResult>) : name)
    {
        this.selector = selector ?? throw new ArgumentNullException(nameof(selector));
        core = new WorkflowModuleCore<TResult>(this, () => selector(input1, input2, input3));
        core.Move();
    }

    /// <inheritdoc/>
    public override TResult forward(T1 input1, T2 input2, T3 input3)
    {
        lock (core)
        {
            core.Begin();
            this.input3.OnNext(input3);
            this.input2.OnNext(input2);
            this.input1.OnNext(input1);
            return core.End();
        }
    }

    /// <summary>
    /// Applies the module to three observable sequences.
    /// </summary>
    /// <param name="source1">The sequence of values for the first input of the module.</param>
    /// <param name="source2">The sequence of values for the second input of the module.</param>
    /// <param name="source3">The sequence of values for the third input of the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<T1> source1, IObservable<T2> source2, IObservable<T3> source3)
    {
        return core.Apply(frame => selector(
            ModuleScope.Bind(source1, frame),
            ModuleScope.Bind(source2, frame),
            ModuleScope.Bind(source3, frame)));
    }

    /// <summary>
    /// Applies the module to an observable sequence of triples, where each triple contains one
    /// value for each input of the module.
    /// </summary>
    /// <param name="source">The sequence of inputs to the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<Tuple<T1, T2, T3>> source)
    {
        return Observable.Create<TResult>(observer =>
        {
            var input1 = new Subject<T1>();
            var input2 = new Subject<T2>();
            var input3 = new Subject<T3>();
            var output = core.Apply(_ => selector(input1, input2, input3)).SubscribeSafe(observer);
            var inputs = source.SubscribeSafe(Observer.Create<Tuple<T1, T2, T3>>(
                value =>
                {
                    input3.OnNext(value.Item3);
                    input2.OnNext(value.Item2);
                    input1.OnNext(value.Item1);
                },
                error =>
                {
                    input3.OnError(error);
                    input2.OnError(error);
                    input1.OnError(error);
                },
                () =>
                {
                    input3.OnCompleted();
                    input2.OnCompleted();
                    input1.OnCompleted();
                }));
            return new CompositeDisposable(inputs, output);
        });
    }

    /// <inheritdoc/>
    protected override void _toEpilog(ScalarType? dtype, Device device, bool non_blocking)
    {
        base._toEpilog(dtype, device, non_blocking);
        lock (core) core.Moved(device, dtype);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            core.Dispose();
            input1.Dispose();
            input2.Dispose();
            input3.Dispose();
        }

        base.Dispose(disposing);
    }
}

/// <summary>
/// Represents a module with four inputs whose forward computation is specified by a workflow.
/// </summary>
/// <typeparam name="T1">The type of the first input of the module.</typeparam>
/// <typeparam name="T2">The type of the second input of the module.</typeparam>
/// <typeparam name="T3">The type of the third input of the module.</typeparam>
/// <typeparam name="T4">The type of the fourth input of the module.</typeparam>
/// <typeparam name="TResult">The type of the output of the module.</typeparam>
/// <remarks>
/// Calling the module pushes the inputs into the workflow from the last to the first, and returns
/// the last element the workflow emits in response. The first input is therefore the one which
/// should drive the computation when the workflow combines its inputs.
/// </remarks>
public class WorkflowModule<T1, T2, T3, T4, TResult> : nn.Module<T1, T2, T3, T4, TResult>
{
    readonly Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<T4>, IObservable<TResult>> selector;
    readonly Subject<T1> input1 = new();
    readonly Subject<T2> input2 = new();
    readonly Subject<T3> input3 = new();
    readonly Subject<T4> input4 = new();
    readonly WorkflowModuleCore<TResult> core;

    /// <summary>
    /// Initializes a new instance of the <see cref="WorkflowModule{T1, T2, T3, T4, TResult}"/> class.
    /// </summary>
    /// <param name="name">The name of the module.</param>
    /// <param name="selector">The function which builds the output sequence of the workflow from its input sequences.</param>
    public WorkflowModule(string name, Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<T4>, IObservable<TResult>> selector)
        : base(string.IsNullOrEmpty(name) ? nameof(WorkflowModule<T1, T2, T3, T4, TResult>) : name)
    {
        this.selector = selector ?? throw new ArgumentNullException(nameof(selector));
        core = new WorkflowModuleCore<TResult>(this, () => selector(input1, input2, input3, input4));
        core.Move();
    }

    /// <inheritdoc/>
    public override TResult forward(T1 input1, T2 input2, T3 input3, T4 input4)
    {
        lock (core)
        {
            core.Begin();
            this.input4.OnNext(input4);
            this.input3.OnNext(input3);
            this.input2.OnNext(input2);
            this.input1.OnNext(input1);
            return core.End();
        }
    }

    /// <summary>
    /// Applies the module to four observable sequences.
    /// </summary>
    /// <param name="source1">The sequence of values for the first input of the module.</param>
    /// <param name="source2">The sequence of values for the second input of the module.</param>
    /// <param name="source3">The sequence of values for the third input of the module.</param>
    /// <param name="source4">The sequence of values for the fourth input of the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(
        IObservable<T1> source1,
        IObservable<T2> source2,
        IObservable<T3> source3,
        IObservable<T4> source4)
    {
        return core.Apply(frame => selector(
            ModuleScope.Bind(source1, frame),
            ModuleScope.Bind(source2, frame),
            ModuleScope.Bind(source3, frame),
            ModuleScope.Bind(source4, frame)));
    }

    /// <summary>
    /// Applies the module to an observable sequence of tuples, where each tuple contains one
    /// value for each input of the module.
    /// </summary>
    /// <param name="source">The sequence of inputs to the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<Tuple<T1, T2, T3, T4>> source)
    {
        return Observable.Create<TResult>(observer =>
        {
            var input1 = new Subject<T1>();
            var input2 = new Subject<T2>();
            var input3 = new Subject<T3>();
            var input4 = new Subject<T4>();
            var output = core.Apply(_ => selector(input1, input2, input3, input4)).SubscribeSafe(observer);
            var inputs = source.SubscribeSafe(Observer.Create<Tuple<T1, T2, T3, T4>>(
                value =>
                {
                    input4.OnNext(value.Item4);
                    input3.OnNext(value.Item3);
                    input2.OnNext(value.Item2);
                    input1.OnNext(value.Item1);
                },
                error =>
                {
                    input4.OnError(error);
                    input3.OnError(error);
                    input2.OnError(error);
                    input1.OnError(error);
                },
                () =>
                {
                    input4.OnCompleted();
                    input3.OnCompleted();
                    input2.OnCompleted();
                    input1.OnCompleted();
                }));
            return new CompositeDisposable(inputs, output);
        });
    }

    /// <inheritdoc/>
    protected override void _toEpilog(ScalarType? dtype, Device device, bool non_blocking)
    {
        base._toEpilog(dtype, device, non_blocking);
        lock (core) core.Moved(device, dtype);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            core.Dispose();
            input1.Dispose();
            input2.Dispose();
            input3.Dispose();
            input4.Dispose();
        }

        base.Dispose(disposing);
    }
}

/// <summary>
/// Represents a module with five inputs whose forward computation is specified by a workflow.
/// </summary>
/// <typeparam name="T1">The type of the first input of the module.</typeparam>
/// <typeparam name="T2">The type of the second input of the module.</typeparam>
/// <typeparam name="T3">The type of the third input of the module.</typeparam>
/// <typeparam name="T4">The type of the fourth input of the module.</typeparam>
/// <typeparam name="T5">The type of the fifth input of the module.</typeparam>
/// <typeparam name="TResult">The type of the output of the module.</typeparam>
/// <remarks>
/// Calling the module pushes the inputs into the workflow from the last to the first, and returns
/// the last element the workflow emits in response. The first input is therefore the one which
/// should drive the computation when the workflow combines its inputs.
/// </remarks>
public class WorkflowModule<T1, T2, T3, T4, T5, TResult> : nn.Module<T1, T2, T3, T4, T5, TResult>
{
    readonly Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<T4>, IObservable<T5>, IObservable<TResult>> selector;
    readonly Subject<T1> input1 = new();
    readonly Subject<T2> input2 = new();
    readonly Subject<T3> input3 = new();
    readonly Subject<T4> input4 = new();
    readonly Subject<T5> input5 = new();
    readonly WorkflowModuleCore<TResult> core;

    /// <summary>
    /// Initializes a new instance of the <see cref="WorkflowModule{T1, T2, T3, T4, T5, TResult}"/> class.
    /// </summary>
    /// <param name="name">The name of the module.</param>
    /// <param name="selector">The function which builds the output sequence of the workflow from its input sequences.</param>
    public WorkflowModule(string name, Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<T4>, IObservable<T5>, IObservable<TResult>> selector)
        : base(string.IsNullOrEmpty(name) ? nameof(WorkflowModule<T1, T2, T3, T4, T5, TResult>) : name)
    {
        this.selector = selector ?? throw new ArgumentNullException(nameof(selector));
        core = new WorkflowModuleCore<TResult>(this, () => selector(input1, input2, input3, input4, input5));
        core.Move();
    }

    /// <inheritdoc/>
    public override TResult forward(T1 input1, T2 input2, T3 input3, T4 input4, T5 input5)
    {
        lock (core)
        {
            core.Begin();
            this.input5.OnNext(input5);
            this.input4.OnNext(input4);
            this.input3.OnNext(input3);
            this.input2.OnNext(input2);
            this.input1.OnNext(input1);
            return core.End();
        }
    }

    /// <summary>
    /// Applies the module to five observable sequences.
    /// </summary>
    /// <param name="source1">The sequence of values for the first input of the module.</param>
    /// <param name="source2">The sequence of values for the second input of the module.</param>
    /// <param name="source3">The sequence of values for the third input of the module.</param>
    /// <param name="source4">The sequence of values for the fourth input of the module.</param>
    /// <param name="source5">The sequence of values for the fifth input of the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(
        IObservable<T1> source1,
        IObservable<T2> source2,
        IObservable<T3> source3,
        IObservable<T4> source4,
        IObservable<T5> source5)
    {
        return core.Apply(frame => selector(
            ModuleScope.Bind(source1, frame),
            ModuleScope.Bind(source2, frame),
            ModuleScope.Bind(source3, frame),
            ModuleScope.Bind(source4, frame),
            ModuleScope.Bind(source5, frame)));
    }

    /// <summary>
    /// Applies the module to an observable sequence of tuples, where each tuple contains one
    /// value for each input of the module.
    /// </summary>
    /// <param name="source">The sequence of inputs to the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<Tuple<T1, T2, T3, T4, T5>> source)
    {
        return Observable.Create<TResult>(observer =>
        {
            var input1 = new Subject<T1>();
            var input2 = new Subject<T2>();
            var input3 = new Subject<T3>();
            var input4 = new Subject<T4>();
            var input5 = new Subject<T5>();
            var output = core.Apply(_ => selector(input1, input2, input3, input4, input5)).SubscribeSafe(observer);
            var inputs = source.SubscribeSafe(Observer.Create<Tuple<T1, T2, T3, T4, T5>>(
                value =>
                {
                    input5.OnNext(value.Item5);
                    input4.OnNext(value.Item4);
                    input3.OnNext(value.Item3);
                    input2.OnNext(value.Item2);
                    input1.OnNext(value.Item1);
                },
                error =>
                {
                    input5.OnError(error);
                    input4.OnError(error);
                    input3.OnError(error);
                    input2.OnError(error);
                    input1.OnError(error);
                },
                () =>
                {
                    input5.OnCompleted();
                    input4.OnCompleted();
                    input3.OnCompleted();
                    input2.OnCompleted();
                    input1.OnCompleted();
                }));
            return new CompositeDisposable(inputs, output);
        });
    }

    /// <inheritdoc/>
    protected override void _toEpilog(ScalarType? dtype, Device device, bool non_blocking)
    {
        base._toEpilog(dtype, device, non_blocking);
        lock (core) core.Moved(device, dtype);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            core.Dispose();
            input1.Dispose();
            input2.Dispose();
            input3.Dispose();
            input4.Dispose();
            input5.Dispose();
        }

        base.Dispose(disposing);
    }
}

/// <summary>
/// Represents a module with six inputs whose forward computation is specified by a workflow.
/// </summary>
/// <typeparam name="T1">The type of the first input of the module.</typeparam>
/// <typeparam name="T2">The type of the second input of the module.</typeparam>
/// <typeparam name="T3">The type of the third input of the module.</typeparam>
/// <typeparam name="T4">The type of the fourth input of the module.</typeparam>
/// <typeparam name="T5">The type of the fifth input of the module.</typeparam>
/// <typeparam name="T6">The type of the sixth input of the module.</typeparam>
/// <typeparam name="TResult">The type of the output of the module.</typeparam>
/// <remarks>
/// Calling the module pushes the inputs into the workflow from the last to the first, and returns
/// the last element the workflow emits in response. The first input is therefore the one which
/// should drive the computation when the workflow combines its inputs.
/// </remarks>
public class WorkflowModule<T1, T2, T3, T4, T5, T6, TResult> : nn.Module<T1, T2, T3, T4, T5, T6, TResult>
{
    readonly Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<T4>, IObservable<T5>, IObservable<T6>, IObservable<TResult>> selector;
    readonly Subject<T1> input1 = new();
    readonly Subject<T2> input2 = new();
    readonly Subject<T3> input3 = new();
    readonly Subject<T4> input4 = new();
    readonly Subject<T5> input5 = new();
    readonly Subject<T6> input6 = new();
    readonly WorkflowModuleCore<TResult> core;

    /// <summary>
    /// Initializes a new instance of the <see cref="WorkflowModule{T1, T2, T3, T4, T5, T6, TResult}"/> class.
    /// </summary>
    /// <param name="name">The name of the module.</param>
    /// <param name="selector">The function which builds the output sequence of the workflow from its input sequences.</param>
    public WorkflowModule(string name, Func<IObservable<T1>, IObservable<T2>, IObservable<T3>, IObservable<T4>, IObservable<T5>, IObservable<T6>, IObservable<TResult>> selector)
        : base(string.IsNullOrEmpty(name) ? nameof(WorkflowModule<T1, T2, T3, T4, T5, T6, TResult>) : name)
    {
        this.selector = selector ?? throw new ArgumentNullException(nameof(selector));
        core = new WorkflowModuleCore<TResult>(this, () => selector(input1, input2, input3, input4, input5, input6));
        core.Move();
    }

    /// <inheritdoc/>
    public override TResult forward(T1 input1, T2 input2, T3 input3, T4 input4, T5 input5, T6 input6)
    {
        lock (core)
        {
            core.Begin();
            this.input6.OnNext(input6);
            this.input5.OnNext(input5);
            this.input4.OnNext(input4);
            this.input3.OnNext(input3);
            this.input2.OnNext(input2);
            this.input1.OnNext(input1);
            return core.End();
        }
    }

    /// <summary>
    /// Applies the module to six observable sequences.
    /// </summary>
    /// <param name="source1">The sequence of values for the first input of the module.</param>
    /// <param name="source2">The sequence of values for the second input of the module.</param>
    /// <param name="source3">The sequence of values for the third input of the module.</param>
    /// <param name="source4">The sequence of values for the fourth input of the module.</param>
    /// <param name="source5">The sequence of values for the fifth input of the module.</param>
    /// <param name="source6">The sequence of values for the sixth input of the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(
        IObservable<T1> source1,
        IObservable<T2> source2,
        IObservable<T3> source3,
        IObservable<T4> source4,
        IObservable<T5> source5,
        IObservable<T6> source6)
    {
        return core.Apply(frame => selector(
            ModuleScope.Bind(source1, frame),
            ModuleScope.Bind(source2, frame),
            ModuleScope.Bind(source3, frame),
            ModuleScope.Bind(source4, frame),
            ModuleScope.Bind(source5, frame),
            ModuleScope.Bind(source6, frame)));
    }

    /// <summary>
    /// Applies the module to an observable sequence of tuples, where each tuple contains one
    /// value for each input of the module.
    /// </summary>
    /// <param name="source">The sequence of inputs to the module.</param>
    /// <returns>The sequence of outputs of the module.</returns>
    public IObservable<TResult> Process(IObservable<Tuple<T1, T2, T3, T4, T5, T6>> source)
    {
        return Observable.Create<TResult>(observer =>
        {
            var input1 = new Subject<T1>();
            var input2 = new Subject<T2>();
            var input3 = new Subject<T3>();
            var input4 = new Subject<T4>();
            var input5 = new Subject<T5>();
            var input6 = new Subject<T6>();
            var output = core.Apply(_ => selector(input1, input2, input3, input4, input5, input6)).SubscribeSafe(observer);
            var inputs = source.SubscribeSafe(Observer.Create<Tuple<T1, T2, T3, T4, T5, T6>>(
                value =>
                {
                    input6.OnNext(value.Item6);
                    input5.OnNext(value.Item5);
                    input4.OnNext(value.Item4);
                    input3.OnNext(value.Item3);
                    input2.OnNext(value.Item2);
                    input1.OnNext(value.Item1);
                },
                error =>
                {
                    input6.OnError(error);
                    input5.OnError(error);
                    input4.OnError(error);
                    input3.OnError(error);
                    input2.OnError(error);
                    input1.OnError(error);
                },
                () =>
                {
                    input6.OnCompleted();
                    input5.OnCompleted();
                    input4.OnCompleted();
                    input3.OnCompleted();
                    input2.OnCompleted();
                    input1.OnCompleted();
                }));
            return new CompositeDisposable(inputs, output);
        });
    }

    /// <inheritdoc/>
    protected override void _toEpilog(ScalarType? dtype, Device device, bool non_blocking)
    {
        base._toEpilog(dtype, device, non_blocking);
        lock (core) core.Moved(device, dtype);
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            core.Dispose();
            input1.Dispose();
            input2.Dispose();
            input3.Dispose();
            input4.Dispose();
            input5.Dispose();
            input6.Dispose();
        }

        base.Dispose(disposing);
    }
}
