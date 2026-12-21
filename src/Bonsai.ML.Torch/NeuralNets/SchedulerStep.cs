using System;
using System.Linq;
using System.Linq.Expressions;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Linq;
using System.Reactive.Subjects;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.optim.lr_scheduler;

namespace Bonsai.ML.Torch.NeuralNets;

/// <summary>
/// Represents an operator that performs a single step of a learning rate scheduler.
/// </summary>
/// <remarks>
/// When the name of a shared subject is set, the scheduler is the latest value of that subject and
/// the elements of the input sequence are passed through unchanged. An input which is a number or
/// a scalar tensor is used as the monitored metric by schedulers which require one. Otherwise, the
/// input sequence must contain the scheduler, or a pair of the scheduler and the metric.
/// </remarks>
[Description("Performs a single step of a learning rate scheduler.")]
[WorkflowElementCategory(ElementCategory.Sink)]
public class SchedulerStep : SubjectReferenceBuilder<LRScheduler>, INamedElement
{
    string INamedElement.Name => HasReference ? Name + ".Step" : "SchedulerStep";

    /// <inheritdoc/>
    public override Expression Build(IEnumerable<Expression> arguments)
    {
        var source = arguments.First();
        var sourceType = source.Type.GetGenericArguments()[0];
        if (HasReference)
        {
            var scheduler = BuildReference(out Type schedulerType);
            if (sourceType == typeof(double))
                return Expression.Call(typeof(SchedulerStep), nameof(ProcessMetric), [schedulerType], source, scheduler);
            if (typeof(Tensor).IsAssignableFrom(sourceType))
                return Expression.Call(typeof(SchedulerStep), nameof(ProcessTensorMetric), [sourceType, schedulerType], source, scheduler);
            return Expression.Call(typeof(SchedulerStep), nameof(ProcessReference), [sourceType, schedulerType], source, scheduler);
        }

        if (typeof(LRScheduler).IsAssignableFrom(sourceType))
            return Expression.Call(typeof(SchedulerStep), nameof(ProcessInput), [sourceType], source);
        if (sourceType == typeof(Tuple<LRScheduler, double>))
            return Expression.Call(typeof(SchedulerStep), nameof(ProcessInputMetric), null, source);
        if (sourceType == typeof(Tuple<LRScheduler, Tensor>))
            return Expression.Call(typeof(SchedulerStep), nameof(ProcessInputTensorMetric), null, source);

        throw new InvalidOperationException("The SchedulerStep operator requires either the name of a shared scheduler, a scheduler as input, or a pair of a scheduler and the monitored metric.");
    }

    static void Step(LRScheduler scheduler, double metric)
    {
        if (scheduler is impl.ReduceLROnPlateau) scheduler.step(metric);
        else scheduler.step();
    }

    static IObservable<TScheduler> ProcessInput<TScheduler>(IObservable<TScheduler> source) where TScheduler : LRScheduler
    {
        return source.Do(scheduler => scheduler.step());
    }

    static IObservable<Tuple<LRScheduler, double>> ProcessInputMetric(IObservable<Tuple<LRScheduler, double>> source)
    {
        return source.Do(input => input.Item1.step(input.Item2));
    }

    static IObservable<Tuple<LRScheduler, Tensor>> ProcessInputTensorMetric(IObservable<Tuple<LRScheduler, Tensor>> source)
    {
        return source.Do(input => input.Item1.step(input.Item2.ToDouble()));
    }

    static IObservable<TSource> ProcessReference<TSource, TScheduler>(IObservable<TSource> source, IObservable<TScheduler> scheduler) where TScheduler : LRScheduler
    {
        return ModuleReference.DoWithLatest(source, scheduler, (TSource _, TScheduler current) => current.step());
    }

    static IObservable<double> ProcessMetric<TScheduler>(IObservable<double> source, IObservable<TScheduler> scheduler) where TScheduler : LRScheduler
    {
        return ModuleReference.DoWithLatest(source, scheduler, (double metric, TScheduler current) => Step(current, metric));
    }

    static IObservable<TSource> ProcessTensorMetric<TSource, TScheduler>(IObservable<TSource> source, IObservable<TScheduler> scheduler)
        where TSource : Tensor
        where TScheduler : LRScheduler
    {
        return ModuleReference.DoWithLatest(source, scheduler, (TSource metric, TScheduler current) =>
        {
            if (current is impl.ReduceLROnPlateau) current.step(metric.ToDouble());
            else current.step();
        });
    }

    static IObservable<TSource> Process<TSource>(ISubject<TSource> subject)
    {
        return subject;
    }
}
