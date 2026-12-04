using System;
using System.Collections.Generic;
using System.Reactive;
using System.Reactive.Linq;
using TorchSharp;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch;

/// <summary>
/// Opens a dispose scope around each notification entering a workflow and holds back the notifications leaving the workflow until the scope is closed.
/// </summary>
/// <remarks>
/// A dispose scope belongs to the thread which opens it, so only the part of the workflow which runs before the notification returns is inside the scope. A notification which leaves the workflow at any other time is passed on immediately.
/// </remarks>
internal sealed class DisposeScopeDispatcher
{
    [ThreadStatic]
    static Frame current;

    /// <summary>
    /// Wraps a sequence entering the workflow so that each of its notifications is sent inside a new dispose scope.
    /// </summary>
    internal IObservable<TSource> Enter<TSource>(IObservable<TSource> source)
    {
        return Observable.Create<TSource>(observer =>
        {
            var sourceObserver = Observer.Create<TSource>(
                value =>
                {
                    var frame = Open();
                    try { observer.OnNext(value); }
                    finally { frame?.Close(); }
                    frame?.Flush();
                },
                error =>
                {
                    var frame = Open();
                    try { observer.OnError(error); }
                    finally { frame?.Close(); }
                    frame?.Flush();
                },
                () =>
                {
                    var frame = Open();
                    try { observer.OnCompleted(); }
                    finally { frame?.Close(); }
                    frame?.Flush();
                });
            return source.SubscribeSafe(sourceObserver);
        });
    }

    /// <summary>
    /// Wraps the sequence leaving the workflow so that the tensors of each element are moved out of the dispose scope in which the element was produced, and the element is emitted after that scope is closed.
    /// </summary>
    internal IObservable<TResult> Exit<TResult>(IObservable<TResult> source)
    {
        return Observable.Create<TResult>(observer =>
        {
            var resultObserver = Observer.Create<TResult>(
                value =>
                {
                    var frame = Find();
                    if (frame is null)
                    {
                        observer.OnNext(value);
                        return;
                    }

                    frame.MoveToOuter(value);
                    frame.Defer(() => observer.OnNext(value));
                },
                error =>
                {
                    var frame = Find();
                    if (frame is null)
                        observer.OnError(error);
                    else
                        frame.Defer(() => observer.OnError(error));
                },
                () =>
                {
                    var frame = Find();
                    if (frame is null)
                        observer.OnCompleted();
                    else
                        frame.Defer(observer.OnCompleted);
                });
            return source.SubscribeSafe(resultObserver);
        });
    }

    // A notification which enters the workflow while another one is being sent shares its scope
    Frame Open()
    {
        if (Find() is not null)
            return null;

        return current = new Frame(this, current);
    }

    Frame Find()
    {
        var frame = current;
        while (frame is not null && frame.Owner != this)
        {
            frame = frame.Previous;
        }

        return frame;
    }

    sealed class Frame(DisposeScopeDispatcher owner, Frame previous)
    {
        readonly DisposeScope scope = torch.NewDisposeScope();
        Action<Tensor> moveToOuter;
        List<Action> pending;

        internal DisposeScopeDispatcher Owner { get; } = owner;

        internal Frame Previous { get; } = previous;

        // Only the tensors which belong to the scope are moved
        internal void MoveToOuter<TResult>(TResult value)
        {
            var visit = TensorVisitor<TResult>.Visit;
            if (visit is not null)
                visit(value, moveToOuter ??= tensor => scope.MoveToOuter(tensor));
        }

        internal void Defer(Action notification)
        {
            pending ??= [];
            pending.Add(notification);
        }

        internal void Close()
        {
            current = Previous;
            scope.Dispose();
        }

        internal void Flush()
        {
            if (pending is null)
                return;

            foreach (var notification in pending)
            {
                notification();
            }
        }
    }
}
