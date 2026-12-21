using System;
using System.Reactive.Disposables;
using System.Reactive.Linq;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Provides methods for operators which act on an object shared through a named subject.
/// </summary>
internal static class ModuleReference
{
    /// <summary>
    /// Projects each element of the source sequence together with the latest value of the shared
    /// object. Elements arriving before the shared object has a value are dropped.
    /// </summary>
    internal static IObservable<TResult> WithLatest<TSource, TTarget, TResult>(
        IObservable<TSource> source,
        IObservable<TTarget> target,
        Func<TSource, TTarget, TResult> selector)
    {
        return Observable.Create<TResult>(observer =>
        {
            var gate = new object();
            var hasValue = false;
            var latest = default(TTarget);
            var targetSubscription = target.Subscribe(
                value =>
                {
                    lock (gate)
                    {
                        latest = value;
                        hasValue = true;
                    }
                },
                observer.OnError);

            var sourceSubscription = source.Subscribe(
                value =>
                {
                    TTarget current;
                    lock (gate)
                    {
                        if (!hasValue) return;
                        current = latest;
                    }

                    TResult result;
                    try { result = selector(value, current); }
                    catch (Exception ex)
                    {
                        observer.OnError(ex);
                        return;
                    }

                    observer.OnNext(result);
                },
                observer.OnError,
                observer.OnCompleted);

            return new CompositeDisposable(sourceSubscription, targetSubscription);
        });
    }

    /// <summary>
    /// Applies the latest value of the shared object to the source sequence as a whole. The source
    /// sequence is subscribed to once for each value of the shared object, and the result ends
    /// when the sequence produced by the latest value ends.
    /// </summary>
    internal static IObservable<TResult> SwitchLatest<TSource, TTarget, TResult>(
        IObservable<TSource> source,
        IObservable<TTarget> target,
        Func<IObservable<TSource>, TTarget, IObservable<TResult>> selector)
    {
        return Observable.Create<TResult>(observer =>
        {
            var gate = new object();
            var latest = 0;
            var inner = new SerialDisposable();
            var targetSubscription = target.Subscribe(
                value =>
                {
                    int id;
                    var subscription = new SingleAssignmentDisposable();
                    lock (gate) { id = ++latest; }
                    inner.Disposable = subscription;

                    IObservable<TResult> sequence;
                    try { sequence = selector(source, value); }
                    catch (Exception ex)
                    {
                        lock (gate) { observer.OnError(ex); }
                        return;
                    }

                    subscription.Disposable = sequence.Subscribe(
                        result => { lock (gate) { if (id == latest) observer.OnNext(result); } },
                        ex => { lock (gate) { if (id == latest) observer.OnError(ex); } },
                        () => { lock (gate) { if (id == latest) observer.OnCompleted(); } });
                },
                ex => { lock (gate) { observer.OnError(ex); } });

            return new CompositeDisposable(targetSubscription, inner);
        });
    }

    /// <summary>
    /// Invokes an action on the latest value of the shared object for each element of the source
    /// sequence, without modifying the elements.
    /// </summary>
    internal static IObservable<TSource> DoWithLatest<TSource, TTarget>(
        IObservable<TSource> source,
        IObservable<TTarget> target,
        Action<TSource, TTarget> action)
    {
        return WithLatest(source, target, (value, current) =>
        {
            action(value, current);
            return value;
        });
    }
}
